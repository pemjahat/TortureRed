#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Minimal JSON helpers for the engine NDJSON protocol. Parsing uses jsmn.
namespace EngineJson
{
    struct Request
    {
        std::string id;
        std::string cmd;
        std::string paramsJson;
        std::string traceId;
        uint32_t    timeoutMs = 5000;
        bool        ok = false;
        std::string error;
    };

    Request ParseRequest(const std::string& line);
    std::string Escape(const std::string& s);
    std::string OkResponse(const std::string& id, const std::string& resultJson, const std::string& traceId);
    std::string ErrorResponse(const std::string& id, const std::string& code, const std::string& message, const std::string& traceId);
    std::string FloatArray3(float x, float y, float z);
    bool FindNumberParam(const std::string& paramsJson, const char* key, double& out);
    bool HasParam(const std::string& paramsJson, const char* key);
    bool FindBoolParam(const std::string& paramsJson, const char* key, bool& out);
    bool FindIntArrayParam(const std::string& paramsJson, const char* key, std::vector<int64_t>& out);
    bool FindFloatArrayParam(const std::string& paramsJson, const char* key, std::vector<float>& out);
    bool FindFloat3ArrayParam(const std::string& paramsJson, const char* key, std::vector<float>& out);
}
