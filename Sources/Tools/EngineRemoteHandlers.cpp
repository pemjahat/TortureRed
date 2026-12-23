#include "pch.h"

#include "EngineRemoteHandlers.h"
#include "Core/Application.h"

#include <cmath>
#include <cstdio>

namespace
{
    constexpr float kRadToDeg = 57.29577951308232f;

    EngineResponse Fail(const EngineJson::Request& request, const char* code, const char* message)
    {
        EngineResponse r;
        r.id = request.id;
        r.ok = false;
        r.errorCode = code;
        r.errorMessage = message;
        r.traceId = request.traceId;
        return r;
    }

    EngineResponse Ok(const EngineJson::Request& request, const std::string& resultJson)
    {
        EngineResponse r;
        r.id = request.id;
        r.ok = true;
        r.resultJson = resultJson;
        r.traceId = request.traceId;
        return r;
    }
}

EngineResponse HandleEngineCommand(Application& app, const EngineJson::Request& request)
{
    if (request.cmd == "ping")
        return Ok(request, "{\"pong\":true}");

    if (request.cmd == "get_camera")
    {
        const Camera& camera = app.GetCamera();
        const DirectX::XMFLOAT3 pos = camera.GetPosition();
        const DirectX::XMFLOAT3 look = camera.GetLookDirection();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "{\"position\":%s,\"yaw_deg\":%.4f,\"pitch_deg\":%.4f,"
                      "\"look_direction\":%s,\"fov_y_deg\":%.4f}",
                      EngineJson::FloatArray3(pos.x, pos.y, pos.z).c_str(),
                      camera.GetYaw() * kRadToDeg,
                      camera.GetPitch() * kRadToDeg,
                      EngineJson::FloatArray3(look.x, look.y, look.z).c_str(),
                      camera.GetFovY() * kRadToDeg);
        return Ok(request, buf);
    }

    return Fail(request, "UNKNOWN_CMD", "command is not registered");
}
