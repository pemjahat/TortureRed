#include "pch.h"

#include "EngineRemoteHandlers.h"
#include "Core/Application.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <vector>

namespace
{
    constexpr float kRadToDeg = 57.29577951308232f;
    constexpr uint32_t kDefaultNearbyCount = 32u;
    constexpr uint32_t kMaxNearbyCount = 256u;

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

    if (request.cmd == "get_gi_probe_grid")
    {
        const BakedGI& gi = app.GetRenderer().GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        const DirectX::XMFLOAT3 gridMin = gi.GetGridMin();
        const float spacing = gi.GetSpacing();
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "{\"spacing\":%.6f,\"dim\":[%u,%u,%u],\"grid_min\":%s,"
                      "\"probe_count\":%u,\"offset_limit_ratio\":%.4f,\"offset_limit_m\":%.6f,"
                      "\"nonzero_offset_count\":%u,\"unsaved_offsets\":%s}",
                      spacing,
                      gi.GetDimX(), gi.GetDimY(), gi.GetDimZ(),
                      EngineJson::FloatArray3(gridMin.x, gridMin.y, gridMin.z).c_str(),
                      gi.GetProbeCount(),
                      BakedGI::kProbeOffsetLimit,
                      BakedGI::kProbeOffsetLimit * spacing,
                      gi.CountNonZeroProbeOffsets(),
                      gi.HasUnsavedProbeOffsets() ? "true" : "false");
        return Ok(request, buf);
    }

    if (request.cmd == "get_gi_probes_near_camera")
    {
        const BakedGI& gi = app.GetRenderer().GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        float radius = app.GetBakedGIActiveRadius();
        uint32_t maxCount = kDefaultNearbyCount;

        double number = 0.0;
        if (EngineJson::FindNumberParam(request.paramsJson, "radius_m", number))
        {
            if (!std::isfinite(number) || number <= 0.0)
                return Fail(request, "INVALID_PARAMS", "radius_m must be a finite number greater than 0");
            radius = (float)number;
        }
        if (EngineJson::FindNumberParam(request.paramsJson, "max_count", number))
        {
            if (!std::isfinite(number) || number < 1.0 || number > (double)kMaxNearbyCount)
                return Fail(request, "INVALID_PARAMS", "max_count must be an integer from 1 to 256");
            maxCount = (uint32_t)number;
        }

        const DirectX::XMFLOAT3 camPos = app.GetCamera().GetPosition();
        std::vector<BakedGI::NearbyProbe> probes;
        gi.QueryProbesNearPoint(camPos, radius, maxCount, probes);

        std::ostringstream out;
        out << "{\"camera_position\":" << EngineJson::FloatArray3(camPos.x, camPos.y, camPos.z)
            << ",\"radius_m\":" << radius
            << ",\"max_count\":" << maxCount
            << ",\"count\":" << probes.size()
            << ",\"probes\":[";
        for (size_t i = 0; i < probes.size(); ++i)
        {
            const BakedGI::NearbyProbe& p = probes[i];
            if (i != 0)
                out << ",";
            char row[512];
            std::snprintf(row, sizeof(row),
                          "{\"index\":%u,\"offset\":%s,\"world_position\":%s,"
                          "\"cell\":[%u,%u,%u],\"distance_m\":%.6f,\"valid\":%s}",
                          p.index,
                          EngineJson::FloatArray3(p.offset.x, p.offset.y, p.offset.z).c_str(),
                          EngineJson::FloatArray3(p.world.x, p.world.y, p.world.z).c_str(),
                          p.cellX, p.cellY, p.cellZ,
                          p.distance,
                          p.valid ? "true" : "false");
            out << row;
        }
        out << "]}";
        return Ok(request, out.str());
    }

    return Fail(request, "UNKNOWN_CMD", "command is not registered");
}
