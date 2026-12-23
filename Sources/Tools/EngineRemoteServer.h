#pragma once

#include "EngineCommandQueue.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>

class EngineRemoteServer
{
public:
    EngineRemoteServer() = default;
    ~EngineRemoteServer();

    EngineRemoteServer(const EngineRemoteServer&) = delete;
    EngineRemoteServer& operator=(const EngineRemoteServer&) = delete;

    bool Start(uint16_t port, EngineCommandQueue* queue);
    void Stop();
    bool IsRunning() const { return m_Running.load(); }
    uint16_t Port() const { return m_Port; }

private:
    void ThreadMain();
    void ServeClient(uintptr_t client);
    std::string HandleLine(const std::string& line);
    void CloseSocketLocked(uintptr_t& handle);

    EngineCommandQueue* m_Queue = nullptr;
    uint16_t            m_Port = 0;
    uintptr_t           m_ListenSocket = ~uintptr_t(0);
    uintptr_t           m_ClientSocket = ~uintptr_t(0);
    std::mutex          m_SocketMutex;
    std::thread         m_Thread;
    std::atomic<bool>   m_Running{ false };
    std::atomic<bool>   m_Stop{ false };
};
