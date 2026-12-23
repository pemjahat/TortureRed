#include "pch.h"

#include "EngineCommandQueue.h"

EngineResponse EngineCommandQueue::SubmitAndWait(const EngineJson::Request& request)
{
    Pending pending;
    pending.request = request;
    pending.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(request.timeoutMs);

    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        if (m_ShuttingDown)
        {
            EngineResponse r;
            r.id = request.id;
            r.ok = false;
            r.errorCode = "ENGINE_SHUTTING_DOWN";
            r.errorMessage = "engine is shutting down";
            r.traceId = request.traceId;
            return r;
        }
        m_Queue.push_back(&pending);
    }

    std::unique_lock<std::mutex> lock(m_Mutex);
    while (!pending.done)
    {
        if (m_Cv.wait_until(lock, pending.deadline) == std::cv_status::timeout)
        {
            if (!pending.started)
            {
                pending.cancelled = true;
                pending.done = true;
                pending.response.id = request.id;
                pending.response.ok = false;
                pending.response.errorCode = "TIMEOUT";
                pending.response.errorMessage = "command was not started before timeout_ms";
                pending.response.traceId = request.traceId;
            }
            else
            {
                // Started commands cannot be rolled back. Keep waiting for the
                // handler, then report TIMEOUT to the client.
                m_Cv.wait(lock, [&] { return pending.done || m_ShuttingDown; });
                if (!pending.done)
                {
                    pending.response.id = request.id;
                    pending.response.ok = false;
                    pending.response.errorCode = "ENGINE_SHUTTING_DOWN";
                    pending.response.errorMessage = "engine is shutting down";
                    pending.response.traceId = request.traceId;
                    pending.done = true;
                }
                else
                {
                    pending.response.ok = false;
                    pending.response.errorCode = "TIMEOUT";
                    pending.response.errorMessage = "command finished after timeout_ms";
                }
            }
            break;
        }
        if (m_ShuttingDown && !pending.done)
        {
            pending.cancelled = true;
            pending.done = true;
            pending.response.id = request.id;
            pending.response.ok = false;
            pending.response.errorCode = "ENGINE_SHUTTING_DOWN";
            pending.response.errorMessage = "engine is shutting down";
            pending.response.traceId = request.traceId;
        }
    }
    return pending.response;
}

uint32_t EngineCommandQueue::Drain(const Handler& handler, uint32_t maxCommands, uint32_t budgetMs)
{
    const auto start = std::chrono::steady_clock::now();
    uint32_t handled = 0;

    while (handled < maxCommands)
    {
        Pending* pending = nullptr;
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            while (!m_Queue.empty())
            {
                Pending* next = m_Queue.front();
                m_Queue.pop_front();
                if (next->cancelled || next->done)
                    continue;
                pending = next;
                pending->started = true;
                break;
            }
        }
        if (!pending)
            break;

        EngineResponse response = handler(pending->request);
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            pending->response = std::move(response);
            pending->done = true;
        }
        m_Cv.notify_all();
        ++handled;

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        if (elapsed >= (long long)budgetMs)
            break;
    }
    return handled;
}

void EngineCommandQueue::BeginShutdown()
{
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        m_ShuttingDown = true;
        for (Pending* pending : m_Queue)
        {
            if (!pending->done)
            {
                pending->cancelled = true;
                pending->done = true;
                pending->response.id = pending->request.id;
                pending->response.ok = false;
                pending->response.errorCode = "ENGINE_SHUTTING_DOWN";
                pending->response.errorMessage = "engine is shutting down";
                pending->response.traceId = pending->request.traceId;
            }
        }
        m_Queue.clear();
    }
    m_Cv.notify_all();
}
