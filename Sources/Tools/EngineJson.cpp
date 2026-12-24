#include "pch.h"

#include "EngineJson.h"

#define JSMN_HEADER
#include <jsmn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace EngineJson
{
namespace
{
    bool TokenEquals(const std::string& json, const jsmntok_t& tok, const char* s)
    {
        if (tok.type != JSMN_STRING)
            return false;
        const int len = tok.end - tok.start;
        return (int)strlen(s) == len && json.compare((size_t)tok.start, (size_t)len, s) == 0;
    }

    std::string TokenString(const std::string& json, const jsmntok_t& tok)
    {
        if (tok.type != JSMN_STRING && tok.type != JSMN_PRIMITIVE)
            return {};
        return json.substr((size_t)tok.start, (size_t)(tok.end - tok.start));
    }

    int SkipToken(const std::vector<jsmntok_t>& tokens, int i)
    {
        const int end = tokens[i].end;
        const int type = tokens[i].type;
        ++i;
        if (type == JSMN_OBJECT || type == JSMN_ARRAY)
        {
            while (i < (int)tokens.size() && tokens[i].start < end)
                ++i;
        }
        return i;
    }
}

std::string Escape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s)
    {
        switch (c)
        {
        case '\"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            }
            else
            {
                out += (char)c;
            }
            break;
        }
    }
    return out;
}

Request ParseRequest(const std::string& line)
{
    Request req;
    if (line.size() > 1024u * 1024u)
    {
        req.error = "request exceeds 1 MiB";
        return req;
    }

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, line.c_str(), line.size(), nullptr, 0);
    if (needed <= 0)
    {
        req.error = "line is not valid JSON";
        return req;
    }

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, line.c_str(), line.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
    {
        req.error = "request must be a JSON object";
        return req;
    }

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
        {
            req.error = "malformed object";
            return req;
        }
        const jsmntok_t& key = tokens[i];
        const jsmntok_t& val = tokens[i + 1];
        if (TokenEquals(line, key, "id"))
            req.id = TokenString(line, val);
        else if (TokenEquals(line, key, "cmd"))
            req.cmd = TokenString(line, val);
        else if (TokenEquals(line, key, "trace_id"))
            req.traceId = TokenString(line, val);
        else if (TokenEquals(line, key, "timeout_ms"))
        {
            const std::string n = TokenString(line, val);
            const long v = std::strtol(n.c_str(), nullptr, 10);
            if (v > 0)
                req.timeoutMs = (uint32_t)v;
        }
        else if (TokenEquals(line, key, "params"))
        {
            if (val.type == JSMN_OBJECT || val.type == JSMN_ARRAY)
                req.paramsJson = line.substr((size_t)val.start, (size_t)(val.end - val.start));
        }
        i = SkipToken(tokens, i + 1);
    }

    if (req.cmd.empty())
    {
        req.error = "missing cmd";
        return req;
    }
    req.ok = true;
    return req;
}

std::string OkResponse(const std::string& id, const std::string& resultJson, const std::string& traceId)
{
    std::string out = "{\"id\":\"" + Escape(id) + "\",\"ok\":true,\"result\":" + resultJson;
    if (!traceId.empty())
        out += ",\"trace_id\":\"" + Escape(traceId) + "\"";
    out += "}";
    return out;
}

std::string ErrorResponse(const std::string& id, const std::string& code, const std::string& message, const std::string& traceId)
{
    std::string out = "{\"id\":";
    if (id.empty())
        out += "null";
    else
        out += "\"" + Escape(id) + "\"";
    out += ",\"ok\":false,\"error\":{\"code\":\"" + Escape(code) + "\",\"message\":\"" + Escape(message) + "\"}";
    if (!traceId.empty())
        out += ",\"trace_id\":\"" + Escape(traceId) + "\"";
    out += "}";
    return out;
}

std::string FloatArray3(float x, float y, float z)
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[%.6f,%.6f,%.6f]", x, y, z);
    return buf;
}

bool FindNumberParam(const std::string& paramsJson, const char* key, double& out)
{
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        const jsmntok_t& keyTok = tokens[i];
        const jsmntok_t& valTok = tokens[i + 1];
        if (TokenEquals(paramsJson, keyTok, key))
        {
            if (valTok.type != JSMN_PRIMITIVE)
                return false;
            const std::string n = TokenString(paramsJson, valTok);
            char* end = nullptr;
            const double v = std::strtod(n.c_str(), &end);
            if (end == n.c_str())
                return false;
            out = v;
            return true;
        }
        i = SkipToken(tokens, i + 1);
    }
    return false;
}

bool HasParam(const std::string& paramsJson, const char* key)
{
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        if (TokenEquals(paramsJson, tokens[i], key))
            return true;
        i = SkipToken(tokens, i + 1);
    }
    return false;
}

bool FindBoolParam(const std::string& paramsJson, const char* key, bool& out)
{
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        const jsmntok_t& keyTok = tokens[i];
        const jsmntok_t& valTok = tokens[i + 1];
        if (TokenEquals(paramsJson, keyTok, key))
        {
            if (valTok.type != JSMN_PRIMITIVE)
                return false;
            const std::string n = TokenString(paramsJson, valTok);
            if (n == "true")
            {
                out = true;
                return true;
            }
            if (n == "false")
            {
                out = false;
                return true;
            }
            return false;
        }
        i = SkipToken(tokens, i + 1);
    }
    return false;
}

bool FindIntArrayParam(const std::string& paramsJson, const char* key, std::vector<int64_t>& out)
{
    out.clear();
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        const jsmntok_t& keyTok = tokens[i];
        const jsmntok_t& valTok = tokens[i + 1];
        if (TokenEquals(paramsJson, keyTok, key))
        {
            if (valTok.type != JSMN_ARRAY)
                return false;
            int child = i + 2;
            for (int n = 0; n < valTok.size; ++n)
            {
                if (child >= count || tokens[child].type != JSMN_PRIMITIVE)
                    return false;
                const std::string tok = TokenString(paramsJson, tokens[child]);
                if (tok.empty() || tok.find_first_of(".eE") != std::string::npos)
                    return false;
                char* end = nullptr;
                const long long v = std::strtoll(tok.c_str(), &end, 10);
                if (end == tok.c_str() || *end != '\0')
                    return false;
                out.push_back((int64_t)v);
                child = SkipToken(tokens, child);
            }
            return true;
        }
        i = SkipToken(tokens, i + 1);
    }
    return false;
}

bool FindFloatArrayParam(const std::string& paramsJson, const char* key, std::vector<float>& out)
{
    out.clear();
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        const jsmntok_t& keyTok = tokens[i];
        const jsmntok_t& valTok = tokens[i + 1];
        if (TokenEquals(paramsJson, keyTok, key))
        {
            if (valTok.type != JSMN_ARRAY)
                return false;
            int child = i + 2;
            for (int n = 0; n < valTok.size; ++n)
            {
                if (child >= count || tokens[child].type != JSMN_PRIMITIVE)
                    return false;
                const std::string tok = TokenString(paramsJson, tokens[child]);
                char* end = nullptr;
                const float v = std::strtof(tok.c_str(), &end);
                if (end == tok.c_str() || *end != '\0')
                    return false;
                out.push_back(v);
                child = SkipToken(tokens, child);
            }
            return true;
        }
        i = SkipToken(tokens, i + 1);
    }
    return false;
}

bool FindFloat3ArrayParam(const std::string& paramsJson, const char* key, std::vector<float>& out)
{
    out.clear();
    if (paramsJson.empty() || key == nullptr)
        return false;

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), nullptr, 0);
    if (needed <= 0)
        return false;

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, paramsJson.c_str(), paramsJson.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
        return false;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
            return false;
        const jsmntok_t& keyTok = tokens[i];
        const jsmntok_t& valTok = tokens[i + 1];
        if (TokenEquals(paramsJson, keyTok, key))
        {
            if (valTok.type != JSMN_ARRAY)
                return false;
            int child = i + 2;
            for (int n = 0; n < valTok.size; ++n)
            {
                if (child >= count || tokens[child].type != JSMN_ARRAY || tokens[child].size != 3)
                    return false;
                int component = child + 1;
                for (int c = 0; c < 3; ++c)
                {
                    if (component >= count || tokens[component].type != JSMN_PRIMITIVE)
                        return false;
                    const std::string tok = TokenString(paramsJson, tokens[component]);
                    char* end = nullptr;
                    const float v = std::strtof(tok.c_str(), &end);
                    if (end == tok.c_str() || *end != '\0')
                        return false;
                    out.push_back(v);
                    component = SkipToken(tokens, component);
                }
                child = SkipToken(tokens, child);
            }
            return true;
        }
        i = SkipToken(tokens, i + 1);
    }
    return false;
}
}
