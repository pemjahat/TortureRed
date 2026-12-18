#include "TaskScheduler.h"

#include <cassert>
#include <cstdio>

#include "microprofile.h"

// =============================================================================
// TaskScheduler — implementation. See the header for the research scope.
// =============================================================================

TaskScheduler& TaskScheduler::Get()
{
    static TaskScheduler s_Instance;
    return s_Instance;
}

void TaskScheduler::Initialize()
{
    if (m_Running.load(std::memory_order_acquire))
        return;

    unsigned hw = std::thread::hardware_concurrency();
    // Minus one for the main thread; clamped so tiny and huge machines both
    // behave. 4 keeps the queue responsive on small CPUs, 12 caps context
    // pressure on big ones (a frame has at most a handful of chunks today).
    m_WorkerCount = (hw > 1u) ? (hw - 1u) : 1u;
    if (m_WorkerCount < 4u)  m_WorkerCount = 4u;
    if (m_WorkerCount > 12u) m_WorkerCount = 12u;

    m_Running.store(true, std::memory_order_release);
    m_ActiveTasks.store(0u, std::memory_order_release);

    m_Workers.reserve(m_WorkerCount);
    for (uint32_t i = 0; i < m_WorkerCount; ++i)
        m_Workers.emplace_back(&TaskScheduler::WorkerLoop, this, i);

    std::cout << "[TaskScheduler] " << m_WorkerCount << " workers (hardware_concurrency = "
              << hw << ")" << std::endl;
}

void TaskScheduler::Shutdown()
{
    if (!m_Running.load(std::memory_order_acquire))
        return;

    m_Running.store(false, std::memory_order_release);
    {
        // Wake every worker so each observes the stop flag and exits.
        std::lock_guard<std::mutex> lock(m_QueueMutex);
        m_QueueCV.notify_all();
    }
    for (std::thread& t : m_Workers)
    {
        if (t.joinable())
            t.join();
    }
    m_Workers.clear();
    m_Queue.clear();
}

void TaskScheduler::Submit(std::function<void()> fn)
{
    assert(m_Running.load(std::memory_order_acquire)); // Submit before Initialize
    {
        MICROPROFILE_SCOPEI("TaskScheduler", "Submit", MP_GREEN);
        std::lock_guard<std::mutex> lock(m_QueueMutex);
        m_ActiveTasks.fetch_add(1u, std::memory_order_release);
        m_Queue.emplace_back(std::move(fn));
    }
    m_QueueCV.notify_one();
}

void TaskScheduler::ParallelFor(int64_t begin, int64_t end,
                                const std::function<void(int64_t, int64_t)>& fn)
{
    assert(m_Running.load(std::memory_order_acquire));
    if (end <= begin)
        return;

    MICROPROFILE_SCOPEI("TaskScheduler", "ParallelFor", MP_LIMEGREEN);

    // One slice per worker PLUS one for the calling thread. Grain clamps the
    // slice count so a 1000-iteration range over 12 workers does not pay 13
    // queue round trips for nothing.
    const int64_t  total = end - begin;
    const int64_t  grain = 256;
    const int64_t  maxSlices = (int64_t)m_WorkerCount + 1;
    const int64_t  slices = std::min(maxSlices, std::max<int64_t>(1, total / grain));
    const int64_t  chunk  = (total + slices - 1) / slices;

    // The LAST slice runs on the calling thread — no queue hop for the thread
    // that will join anyway. The queued slices complete before it returns.
    std::atomic<int64_t> nextSlice{0};
    const int64_t queuedSlices = slices - 1; // the caller owns slice `slices-1`

    if (queuedSlices > 0)
    {
        Submit([&nextSlice, begin, chunk, queuedSlices, &fn, this]()
        {
            // One submitted task drains ALL queued slices: the workers
            // already exist, but a ParallelFor should not pay one queue push
            // per slice. The slices inside this task still interleave with
            // other submissions on the same worker — they are independent.
            MICROPROFILE_SCOPEI("TaskScheduler", "ParallelForSlices", MP_OLIVEDRAB);
            for (;;)
            {
                const int64_t s = nextSlice.fetch_add(1, std::memory_order_acquire);
                if (s >= queuedSlices)
                    break;
                const int64_t lo = begin + s * chunk;
                const int64_t hi = std::min(lo + chunk, begin + (int64_t)queuedSlices * chunk);
                if (lo < hi)
                    fn(lo, hi);
            }
        });
    }

    // The caller's slice — the ranges of the LAST slice cover the tail.
    {
        const int64_t lo = begin + queuedSlices * chunk;
        const int64_t hi = std::min(lo + chunk, end);
        if (lo < hi)
            fn(lo, hi);
    }

    // The submitted task returns when its slices are done, but the WORKER may
    // still be inside the loop's last fn() — wait for the full drain.
    WaitIdle();
}

void TaskScheduler::WaitIdle()
{
    MICROPROFILE_SCOPEI("TaskScheduler", "WaitIdle", MP_CYAN4);
    std::unique_lock<std::mutex> lock(m_QueueMutex);
    m_IdleCV.wait(lock, [this]()
    {
        return m_Queue.empty() && m_ActiveTasks.load(std::memory_order_acquire) == 0u;
    });
}

void TaskScheduler::WorkerLoop(uint32_t workerIndex)
{
    // One MicroProfile lane per worker — the timeline view IS the research
    // instrument, and an unnamed thread has no lane.
    char name[32];
    snprintf(name, sizeof(name), "RenderWorker%u", workerIndex);
    MicroProfileOnThreadCreate(name);

    while (m_Running.load(std::memory_order_acquire))
    {
        std::function<void()> task;
        {
            MICROPROFILE_SCOPEI("TaskScheduler", "WorkerWait", MP_CYAN4);
            std::unique_lock<std::mutex> lock(m_QueueMutex);
            m_QueueCV.wait(lock, [this]()
            {
                return !m_Queue.empty() || !m_Running.load(std::memory_order_acquire);
            });
            if (!m_Running.load(std::memory_order_acquire) && m_Queue.empty())
                break;
            if (m_Queue.empty())
                continue;
            task = std::move(m_Queue.front());
            m_Queue.erase(m_Queue.begin());
        }

        MICROPROFILE_SCOPEI("TaskScheduler", "WorkerRun", MP_CYAN3);
        task();

        {
            std::lock_guard<std::mutex> lock(m_QueueMutex);
            const uint32_t remaining = m_ActiveTasks.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
            if (remaining == 0u && m_Queue.empty())
                m_IdleCV.notify_all();
        }
    }

    MicroProfileOnThreadExit();
}
