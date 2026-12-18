#pragma once

// =============================================================================
// TaskScheduler — the minimal work scheduler for the multithreaded-rendering
// research branch (2026-11-10).
//
// RESEARCH SCOPE: this is deliberately the simplest correct thing — a mutex
// queue and N persistent workers — not a lock-free work-stealing scheduler.
// It exists to (a) let a worker thread record a command-list chunk in
// parallel with the main thread, and (b) offer ParallelFor for the later
// phases. Every entry point carries a MicroProfile scope so the worker lanes
// and the queue costs are visible in the timeline dump.
//
// LIFECYCLE: Initialize() in Application::Init, Shutdown() in
// Application::Shutdown. Submit/ParallelFor before Initialize is a hard error
// (assert) — the scheduler is a frame-loop service, not a lazy global.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class TaskScheduler
{
public:
    static TaskScheduler& Get();

    // Spawns (hardware_concurrency - 1) workers, clamped to [4, 12].
    void Initialize();
    void Shutdown();
    bool IsInitialized() const { return m_Running.load(std::memory_order_acquire); }
    uint32_t GetWorkerCount() const { return m_WorkerCount; }

    // Queues one closure. Returns immediately; pair with WaitIdle() or use
    // ParallelFor when the result must be complete.
    void Submit(std::function<void()> fn);

    // Splits [begin, end) across the workers and returns when every slice
    // finished. fn(begin, end) receives a HALF-OPEN slice; the CALLING thread
    // also executes one slice (the caller is a worker too — sitting idle while
    // workers run is wasted parallelism).
    void ParallelFor(int64_t begin, int64_t end, const std::function<void(int64_t, int64_t)>& fn);

    // Blocks until the queue is empty AND every submitted closure returned.
    void WaitIdle();

private:
    TaskScheduler() = default;
    void WorkerLoop(uint32_t workerIndex);

    std::vector<std::thread>          m_Workers;
    std::mutex                        m_QueueMutex;
    // Called on worker, worker sleeps while Queue empty and Running true
    std::condition_variable           m_QueueCV;
    // Called on Main, Main sleeps until all workerr finish (Queue.Empty, ActiveTask 0)
    std::condition_variable           m_IdleCV;
    std::vector<std::function<void()>> m_Queue;
    // Shutdown signal for worker thread app is closing, so even Queue is empty, all worker instead say asleep will exit as well
    std::atomic<bool>                 m_Running{false};
    std::atomic<uint32_t>             m_ActiveTasks{0}; // running + queued
    uint32_t                          m_WorkerCount = 0;
};
