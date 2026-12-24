#include "pch.h"

#include "EngineRemoteHandlers.h"
#include "Core/Application.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <unordered_set>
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
        bool useFrustum = false;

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
        if (EngineJson::HasParam(request.paramsJson, "use_frustum") &&
            !EngineJson::FindBoolParam(request.paramsJson, "use_frustum", useFrustum))
            return Fail(request, "INVALID_PARAMS", "use_frustum must be a boolean");

        const BakedGI::ProbeRegionQuery query = app.MakeCameraProbeRegionQuery(radius, useFrustum);
        std::vector<BakedGI::NearbyProbe> probes;
        gi.QueryProbesNearPoint(query, maxCount, probes);

        const DirectX::XMFLOAT3 camPos = query.center;
        std::ostringstream out;
        out << "{\"camera_position\":" << EngineJson::FloatArray3(camPos.x, camPos.y, camPos.z)
            << ",\"radius_m\":" << radius
            << ",\"max_count\":" << maxCount
            << ",\"use_frustum\":" << (useFrustum ? "true" : "false")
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

    if (request.cmd == "get_gi_probe_irradiance")
    {
        Renderer& renderer = app.GetRenderer();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        std::vector<BakedGI::NearbyProbe> identity;
        bool usedNamed = false;
        float radius = app.GetBakedGIActiveRadius();
        uint32_t maxCount = kDefaultNearbyCount;
        bool useFrustum = false;

        if (EngineJson::HasParam(request.paramsJson, "probe_indices"))
        {
            usedNamed = true;
            std::vector<int64_t> raw;
            if (!EngineJson::FindIntArrayParam(request.paramsJson, "probe_indices", raw))
                return Fail(request, "INVALID_PARAMS", "probe_indices must be an array of integers");
            if (raw.empty() || raw.size() > kMaxNearbyCount)
                return Fail(request, "INVALID_PARAMS", "probe_indices must contain 1 to 256 entries");

            std::unordered_set<uint32_t> seen;
            identity.reserve(raw.size());
            for (int64_t value : raw)
            {
                if (value < 0 || value >= (int64_t)gi.GetProbeCount())
                    return Fail(request, "INVALID_PARAMS", "probe_indices contains an out-of-range index");
                const uint32_t index = (uint32_t)value;
                if (!seen.insert(index).second)
                    return Fail(request, "INVALID_PARAMS", "probe_indices contains a duplicate index");
                BakedGI::NearbyProbe row;
                if (!gi.DescribeProbe(index, row))
                    return Fail(request, "INVALID_PARAMS", "probe_indices contains an out-of-range index");
                identity.push_back(row);
            }
        }
        else
        {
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
            if (EngineJson::HasParam(request.paramsJson, "use_frustum") &&
                !EngineJson::FindBoolParam(request.paramsJson, "use_frustum", useFrustum))
                return Fail(request, "INVALID_PARAMS", "use_frustum must be a boolean");

            const BakedGI::ProbeRegionQuery query = app.MakeCameraProbeRegionQuery(radius, useFrustum);
            gi.QueryProbesNearPoint(query, maxCount, identity);
        }

        std::vector<uint32_t> indices;
        indices.reserve(identity.size());
        for (const BakedGI::NearbyProbe& row : identity)
            indices.push_back(row.index);

        std::vector<BakedGI::ProbeIrradianceSample> samples;
        if (!indices.empty() &&
            !renderer.ReadBakedGIProbeIrradiance(indices.data(), (uint32_t)indices.size(), samples))
            return Fail(request, "ENGINE_ERROR", "GI probe irradiance readback failed");
        if (samples.size() != identity.size())
            return Fail(request, "ENGINE_ERROR", "GI probe irradiance readback size mismatch");

        const bool hasSkyAmbient = gi.HasSkyVisBins() &&
            renderer.GetSkyMatrixSRVIndex() != Sky::kMatrixNoSRV;

        std::ostringstream out;
        out << "{\"count\":" << identity.size()
            << ",\"has_sky_ambient\":" << (hasSkyAmbient ? "true" : "false");
        if (!usedNamed)
        {
            out << ",\"radius_m\":" << radius
                << ",\"max_count\":" << maxCount
                << ",\"use_frustum\":" << (useFrustum ? "true" : "false");
        }
        out << ",\"probes\":[";
        for (size_t i = 0; i < identity.size(); ++i)
        {
            const BakedGI::NearbyProbe& p = identity[i];
            const BakedGI::ProbeIrradianceSample& s = samples[i];
            if (i != 0)
                out << ",";
            char row[1024];
            std::snprintf(row, sizeof(row),
                          "{\"index\":%u,\"offset\":%s,\"world_position\":%s,"
                          "\"cell\":[%u,%u,%u],\"valid\":%s,"
                          "\"lit_total_dc\":%s,\"lit_sky_dc\":%s,\"lit_sun_dc\":%s,"
                          "\"sky_ambient_dc\":%s,\"irradiance_lum\":%.6f,\"sky_vis_open_mean\":%.6f}",
                          p.index,
                          EngineJson::FloatArray3(p.offset.x, p.offset.y, p.offset.z).c_str(),
                          EngineJson::FloatArray3(p.world.x, p.world.y, p.world.z).c_str(),
                          p.cellX, p.cellY, p.cellZ,
                          p.valid ? "true" : "false",
                          EngineJson::FloatArray3(s.litTotalDC[0], s.litTotalDC[1], s.litTotalDC[2]).c_str(),
                          EngineJson::FloatArray3(s.litSkyDC[0], s.litSkyDC[1], s.litSkyDC[2]).c_str(),
                          EngineJson::FloatArray3(s.litSunDC[0], s.litSunDC[1], s.litSunDC[2]).c_str(),
                          EngineJson::FloatArray3(s.skyAmbientDC[0], s.skyAmbientDC[1], s.skyAmbientDC[2]).c_str(),
                          s.irradianceLum,
                          s.skyVisOpenMean);
            out << row;
        }
        out << "]}";
        return Ok(request, out.str());
    }

    if (request.cmd == "get_gi_receiver")
    {
        Renderer& renderer = app.GetRenderer();
        if (!renderer.HasPickedSurface())
            return Fail(request, "NOT_FOUND", "no surface picked; Shift+left-click a surface first");

        const PickedSurface& pick = renderer.GetPickedSurface();
        const FrameConstants& frame = app.GetFrameConstants();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        BakedGI::ReceiverSample sample;
        if (!renderer.ReadBakedGIReceiver(frame, pick.worldPosition, pick.worldNormal,
                                          pick.viewDirection, sample))
            return Fail(request, "ENGINE_ERROR", "GI receiver readback failed");

        const float invPi = 1.0f / PI;
        const float indirect[3] = {
            pick.albedo[0] * invPi * sample.irradiance[0],
            pick.albedo[1] * invPi * sample.irradiance[1],
            pick.albedo[2] * invPi * sample.irradiance[2]
        };
        const char* tierName = (sample.tier == 2u) ? "chebyshev"
            : ((sample.tier == 1u) ? "backface" : "trilinear");

        std::ostringstream out;
        out << "{\"world_position\":"
            << EngineJson::FloatArray3(pick.worldPosition[0], pick.worldPosition[1], pick.worldPosition[2])
            << ",\"world_normal\":"
            << EngineJson::FloatArray3(pick.worldNormal[0], pick.worldNormal[1], pick.worldNormal[2])
            << ",\"view_direction\":"
            << EngineJson::FloatArray3(pick.viewDirection[0], pick.viewDirection[1], pick.viewDirection[2])
            << ",\"albedo\":"
            << EngineJson::FloatArray3(pick.albedo[0], pick.albedo[1], pick.albedo[2])
            << ",\"roughness\":" << pick.roughness
            << ",\"metallic\":" << pick.metallic
            << ",\"pixel\":[" << pick.pixelX << "," << pick.pixelY << "]";

        char giBuf[1024];
        std::snprintf(giBuf, sizeof(giBuf),
                      ",\"biased_position\":%s,\"cell\":[%u,%u,%u],"
                      "\"probe_indices\":[%u,%u,%u,%u,%u,%u,%u,%u],"
                      "\"tier\":%u,\"tier_name\":\"%s\","
                      "\"irradiance\":%s,\"indirect_diffuse\":%s,\"irradiance_lum\":%.6f}",
                      EngineJson::FloatArray3(sample.biasedPosition[0], sample.biasedPosition[1],
                                              sample.biasedPosition[2]).c_str(),
                      sample.cell[0], sample.cell[1], sample.cell[2],
                      sample.probeIndex[0], sample.probeIndex[1], sample.probeIndex[2],
                      sample.probeIndex[3], sample.probeIndex[4], sample.probeIndex[5],
                      sample.probeIndex[6], sample.probeIndex[7],
                      sample.tier, tierName,
                      EngineJson::FloatArray3(sample.irradiance[0], sample.irradiance[1],
                                              sample.irradiance[2]).c_str(),
                      EngineJson::FloatArray3(indirect[0], indirect[1], indirect[2]).c_str(),
                      sample.irradianceLum);
        out << giBuf;
        return Ok(request, out.str());
    }

    if (request.cmd == "get_gi_receiver_weights")
    {
        Renderer& renderer = app.GetRenderer();
        if (!renderer.HasPickedSurface())
            return Fail(request, "NOT_FOUND", "no surface picked; Shift+left-click a surface first");

        const PickedSurface& pick = renderer.GetPickedSurface();
        const FrameConstants& frame = app.GetFrameConstants();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        BakedGI::ReceiverWeightsSample sample;
        if (!renderer.ReadBakedGIReceiverWeights(frame, pick.worldPosition, pick.worldNormal,
                                                 pick.viewDirection, sample))
            return Fail(request, "ENGINE_ERROR", "GI receiver weights readback failed");

        const float invPi = 1.0f / PI;
        const float indirect[3] = {
            pick.albedo[0] * invPi * sample.irradiance[0],
            pick.albedo[1] * invPi * sample.irradiance[1],
            pick.albedo[2] * invPi * sample.irradiance[2]
        };
        const char* tierName = (sample.tier == 2u) ? "chebyshev"
            : ((sample.tier == 1u) ? "backface" : "trilinear");

        std::ostringstream out;
        out << "{\"world_position\":"
            << EngineJson::FloatArray3(pick.worldPosition[0], pick.worldPosition[1], pick.worldPosition[2])
            << ",\"world_normal\":"
            << EngineJson::FloatArray3(pick.worldNormal[0], pick.worldNormal[1], pick.worldNormal[2])
            << ",\"view_direction\":"
            << EngineJson::FloatArray3(pick.viewDirection[0], pick.viewDirection[1], pick.viewDirection[2])
            << ",\"biased_position\":"
            << EngineJson::FloatArray3(sample.biasedPosition[0], sample.biasedPosition[1],
                                       sample.biasedPosition[2])
            << ",\"cell\":[" << sample.cell[0] << "," << sample.cell[1] << "," << sample.cell[2] << "]"
            << ",\"vis_check\":" << (sample.visCheck != 0u ? "true" : "false")
            << ",\"tier\":" << sample.tier
            << ",\"tier_name\":\"" << tierName << "\""
            << ",\"sum_tri\":" << sample.sumTri
            << ",\"sum_bf\":" << sample.sumBF
            << ",\"sum_full\":" << sample.sumFull
            << ",\"wsum\":" << sample.wsum
            << ",\"irradiance\":"
            << EngineJson::FloatArray3(sample.irradiance[0], sample.irradiance[1], sample.irradiance[2])
            << ",\"irradiance_unclamped\":"
            << EngineJson::FloatArray3(sample.irradianceUnclamped[0], sample.irradianceUnclamped[1],
                                       sample.irradianceUnclamped[2])
            << ",\"indirect_diffuse\":"
            << EngineJson::FloatArray3(indirect[0], indirect[1], indirect[2])
            << ",\"irradiance_lum\":" << sample.irradianceLum
            << ",\"rows\":[";

        for (uint32_t k = 0; k < 8u; ++k)
        {
            const BakedGI::ReceiverWeightRow& row = sample.rows[k];
            const char* reason = "rejected";
            if (!row.valid)
                reason = "invalid";
            else if (row.selectedWeight > 0.0f)
                reason = "accepted";
            else if (sample.visCheck == 0u)
                reason = "zero_trilinear";
            else if (row.dist >= 1e-4f && row.backface <= 0.0f)
                reason = "backface";
            else if (row.wBF > 0.0f && row.wFull <= 0.0f)
                reason = "chebyshev";

            if (k != 0)
                out << ",";
            char buf[1536];
            std::snprintf(buf, sizeof(buf),
                          "{\"corner\":%u,\"index\":%u,\"cell\":[%u,%u,%u],\"valid\":%s,"
                          "\"offset\":%s,\"world_position\":%s,\"distance_m\":%.6f,"
                          "\"trilinear\":%.6f,\"w_tri\":%.6f,\"backface\":%.6f,\"w_bf\":%.6f,"
                          "\"sampled_moments\":%s,\"moment_mean\":%.6f,\"moment_mean_sq\":%.6f,"
                          "\"variance\":%.6f,\"chebyshev\":%.6f,\"w_full\":%.6f,"
                          "\"selected_weight\":%.6f,\"normalized_weight\":%.6f,"
                          "\"signed_irradiance\":%s,\"reject_reason\":\"%s\"}",
                          k, row.probeIndex, row.cell[0], row.cell[1], row.cell[2],
                          row.valid ? "true" : "false",
                          EngineJson::FloatArray3(row.offset[0], row.offset[1], row.offset[2]).c_str(),
                          EngineJson::FloatArray3(row.worldPosition[0], row.worldPosition[1],
                                                  row.worldPosition[2]).c_str(),
                          row.dist, row.trilinear, row.wTri, row.backface, row.wBF,
                          row.sampledMoments ? "true" : "false",
                          row.momentMean, row.momentMeanSq, row.variance, row.chebyshev, row.wFull,
                          row.selectedWeight, row.normalizedWeight,
                          EngineJson::FloatArray3(row.signedIrradiance[0], row.signedIrradiance[1],
                                                  row.signedIrradiance[2]).c_str(),
                          reason);
            out << buf;
        }
        out << "]}";
        return Ok(request, out.str());
    }

    return Fail(request, "UNKNOWN_CMD", "command is not registered");
}
