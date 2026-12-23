#include "pch.h"

#include "EngineRemoteServer.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#pragma comment(lib, "ws2_32.lib")

namespace
{
    constexpr uintptr_t kInvalid = ~uintptr_t(0);

    SOCKET AsSocket(uintptr_t s) { return (SOCKET)s; }
}

EngineRemoteServer::~EngineRemoteServer()
{
    Stop();
}

void EngineRemoteServer::CloseSocketLocked(uintptr_t& handle)
{
    if (handle == kInvalid)
        return;

    SOCKET sock = AsSocket(handle);
    shutdown(sock, SD_BOTH);
    closesocket(sock);
    handle = kInvalid;
}

bool EngineRemoteServer::Start(uint16_t port, EngineCommandQueue* queue)
{
    if (m_Running.load() || !queue)
        return false;

    WSADATA wsa = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    {
        std::cerr << "[MCP] WSAStartup failed" << std::endl;
        return false;
    }

    SOCKET listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listenSock == INVALID_SOCKET)
    {
        std::cerr << "[MCP] socket() failed" << std::endl;
        WSACleanup();
        return false;
    }

    BOOL exclusive = TRUE;
    setsockopt(listenSock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&exclusive, sizeof(exclusive));

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (bind(listenSock, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(listenSock, 4) != 0)
    {
        std::cerr << "[MCP] bind/listen failed on 127.0.0.1:" << port << std::endl;
        closesocket(listenSock);
        WSACleanup();
        return false;
    }

    m_Queue = queue;
    m_Port = port;
    m_ListenSocket = (uintptr_t)listenSock;
    m_ClientSocket = kInvalid;
    m_Stop.store(false);
    m_Running.store(true);
    m_Thread = std::thread(&EngineRemoteServer::ThreadMain, this);
    std::cout << "[MCP] listening on 127.0.0.1:" << port << std::endl;
    return true;
}

void EngineRemoteServer::Stop()
{
    if (!m_Running.load() && !m_Thread.joinable())
        return;

    m_Stop.store(true);
    {
        std::lock_guard<std::mutex> lock(m_SocketMutex);
        CloseSocketLocked(m_ListenSocket);
        CloseSocketLocked(m_ClientSocket);
    }
    if (m_Thread.joinable())
        m_Thread.join();
    m_Running.store(false);
    WSACleanup();
}

void EngineRemoteServer::ThreadMain()
{
    while (!m_Stop.load())
    {
        SOCKET listenSock = INVALID_SOCKET;
        {
            std::lock_guard<std::mutex> lock(m_SocketMutex);
            listenSock = AsSocket(m_ListenSocket);
        }
        if (listenSock == INVALID_SOCKET)
            break;

        fd_set readSet;
        FD_ZERO(&readSet);
        FD_SET(listenSock, &readSet);
        timeval tv = {};
        tv.tv_usec = 200000;
        const int ready = select(0, &readSet, nullptr, nullptr, &tv);
        if (ready <= 0)
            continue;

        SOCKET client = accept(listenSock, nullptr, nullptr);
        if (client == INVALID_SOCKET)
            continue;

        {
            std::lock_guard<std::mutex> lock(m_SocketMutex);
            m_ClientSocket = (uintptr_t)client;
        }
        ServeClient((uintptr_t)client);
        {
            std::lock_guard<std::mutex> lock(m_SocketMutex);
            if (m_ClientSocket == (uintptr_t)client)
                CloseSocketLocked(m_ClientSocket);
        }
    }
}

void EngineRemoteServer::ServeClient(uintptr_t clientHandle)
{
    SOCKET client = AsSocket(clientHandle);
    std::string buffer;
    char chunk[4096];
    while (!m_Stop.load())
    {
        fd_set readSet;
        FD_ZERO(&readSet);
        FD_SET(client, &readSet);
        timeval tv = {};
        tv.tv_usec = 200000;
        const int ready = select(0, &readSet, nullptr, nullptr, &tv);
        if (ready == 0)
            continue;
        if (ready < 0)
            break;

        const int n = recv(client, chunk, sizeof(chunk), 0);
        if (n <= 0)
            break;
        buffer.append(chunk, chunk + n);
        if (buffer.size() > 1024u * 1024u)
        {
            const std::string err = EngineJson::ErrorResponse("", "BAD_JSON", "request exceeds 1 MiB", "");
            send(client, err.c_str(), (int)err.size(), 0);
            send(client, "\n", 1, 0);
            break;
        }

        size_t nl = 0;
        while ((nl = buffer.find('\n')) != std::string::npos)
        {
            std::string line = buffer.substr(0, nl);
            buffer.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line.empty())
                continue;
            const std::string response = HandleLine(line);
            send(client, response.c_str(), (int)response.size(), 0);
            send(client, "\n", 1, 0);
        }
    }
}

std::string EngineRemoteServer::HandleLine(const std::string& line)
{
    EngineJson::Request request = EngineJson::ParseRequest(line);
    if (!request.ok)
        return EngineJson::ErrorResponse(request.id, "BAD_JSON", request.error.empty() ? "invalid request" : request.error, request.traceId);

    if (!request.traceId.empty())
        std::cout << "[MCP] " << request.cmd << " id=" << request.id << " trace=" << request.traceId << std::endl;
    else
        std::cout << "[MCP] " << request.cmd << " id=" << request.id << std::endl;

    const EngineResponse response = m_Queue->SubmitAndWait(request);
    if (response.ok)
        return EngineJson::OkResponse(response.id, response.resultJson, response.traceId);
    return EngineJson::ErrorResponse(response.id, response.errorCode, response.errorMessage, response.traceId);
}
