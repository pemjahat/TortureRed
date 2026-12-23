#pragma once

#include "EngineJson.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>

struct EngineResponse
{
    std::string id;
    bool        ok = false;
    std::string resultJson;
    std::string errorCode;
    std::string errorMessage;
    std::string traceId;
};

class EngineCommandQueue
{
public:
    using Handler = std::function<EngineResponse(const EngineJson::Request&)>;

    // IO thread. Blocks until the main thread completes the command or the
    // deadline expires. A command that times out before it starts is cancelled.
    EngineResponse SubmitAndWait(const EngineJson::Request& request);

    // Main thread. Runs at most maxCommands handlers, and stops early once
    // budgetMs has elapsed. Returns the number of commands handled.
    uint32_t Drain(const Handler& handler, uint32_t maxCommands, uint32_t budgetMs);

    void BeginShutdown();

private:
    struct Pending
    {
        EngineJson::Request request;
        std::chrono::steady_clock::time_point deadline;
        bool cancelled = false;
        bool started = false;
        bool done = false;
        EngineResponse response;
    };

    std::mutex              m_Mutex;
    std::condition_variable m_Cv;
    std::deque<Pending*>    m_Queue;
    bool                    m_ShuttingDown = false;
};
