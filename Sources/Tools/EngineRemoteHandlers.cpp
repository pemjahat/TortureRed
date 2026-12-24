#include "pch.h"

#include "EngineRemoteHandlers.h"
#include "Core/Application.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{
    constexpr float kRadToDeg = 57.29577951308232f;
    constexpr uint32_t kDefaultNearbyCount = 32u;
    constexpr uint32_t kMaxNearbyCount = 256u;
    constexpr uint32_t kSkyVisBinCount = 16u;

    void SkyVisBinDirection(uint32_t i, float out[3])
    {
        const float y = ((float)i + 0.5f) / (float)kSkyVisBinCount;
        const float phi = (float)i * 2.39996323f;
        const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float x = r * std::cos(phi);
        const float z = r * std::sin(phi);
        const float len = std::sqrt(x * x + y * y + z * z);
        const float inv = (len > 1e-8f) ? (1.0f / len) : 0.0f;
        out[0] = x * inv;
        out[1] = y * inv;
        out[2] = z * inv;
    }

    bool NormalizeNormal(float n[3])
    {
        const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!std::isfinite(len) || len < 1e-6f)
            return false;
        n[0] /= len;
        n[1] /= len;
        n[2] /= len;
        return true;
    }

    void AppendOffsetEvalSample(std::ostringstream& out, const BakedGI::ProbeOffsetEvalSample& s,
                                bool includeReceiver)
    {
        const char* axisName[6] = { "pos_x", "neg_x", "pos_y", "neg_y", "pos_z", "neg_z" };
        char row[1536];
        std::snprintf(row, sizeof(row),
                      "{\"offset\":%s,\"world_position\":%s,\"offset_length_m\":%.6f,"
                      "\"distance_moved_m\":%.6f,\"replay_valid\":%s,"
                      "\"backface_count\":%u,\"frontface_count\":%u,\"miss_count\":%u,"
                      "\"min_clearance_m\":%.6f,\"min_clearance_open\":%s,\"clearance\":{",
                      EngineJson::FloatArray3(s.offset[0], s.offset[1], s.offset[2]).c_str(),
                      EngineJson::FloatArray3(s.worldPosition[0], s.worldPosition[1],
                                              s.worldPosition[2]).c_str(),
                      s.offsetLength, s.distanceMoved,
                      s.replayValid ? "true" : "false",
                      s.backfaceCount, s.frontfaceCount, s.missCount,
                      s.minClearance,
                      s.minClearanceOpen ? "true" : "false");
        out << row;
        for (uint32_t a = 0; a < 6u; ++a)
        {
            if (a != 0)
                out << ",";
            const bool open = (s.clearanceOpenMask & (1u << a)) != 0u;
            char axis[128];
            if (open)
                std::snprintf(axis, sizeof(axis), "\"%s\":{\"open\":true}", axisName[a]);
            else
                std::snprintf(axis, sizeof(axis),
                              "\"%s\":{\"open\":false,\"distance_m\":%.6f}",
                              axisName[a], s.clearance[a]);
            out << axis;
        }
        out << "},\"segment_hit\":" << (s.segmentHit ? "true" : "false");
        if (s.segmentHit)
        {
            char hit[256];
            std::snprintf(hit, sizeof(hit),
                          ",\"segment_hit_t\":%.6f,\"segment_hit_backface\":%s,"
                          "\"segment_hit_normal\":%s",
                          s.segmentHitT,
                          s.segmentHitBackface ? "true" : "false",
                          EngineJson::FloatArray3(s.segmentHitNormal[0], s.segmentHitNormal[1],
                                                  s.segmentHitNormal[2]).c_str());
            out << hit;
        }
        char sky[192];
        std::snprintf(sky, sizeof(sky),
                      ",\"sky_sample_count\":%u,\"sky_open_count\":%u,\"sky_open_fraction\":%.6f",
                      s.skySampleCount, s.skyOpenCount, s.skyOpenFraction);
        out << sky;
        if (includeReceiver)
        {
            char rec[192];
            std::snprintf(rec, sizeof(rec),
                          ",\"receiver_distance_m\":%.6f,\"receiver_facing\":%.6f,"
                          "\"receiver_visible\":%s",
                          s.receiverDistance, s.receiverFacing,
                          s.receiverVisible ? "true" : "false");
            out << rec;
        }
        out << "}";
    }

    bool ParseProbeIndex(const EngineJson::Request& request, uint32_t probeCount, uint32_t& probeIndex)
    {
        double probeNumber = 0.0;
        if (!EngineJson::FindNumberParam(request.paramsJson, "probe_index", probeNumber) ||
            !std::isfinite(probeNumber) || probeNumber < 0.0 ||
            probeNumber != std::floor(probeNumber) ||
            probeNumber >= (double)probeCount)
            return false;
        probeIndex = (uint32_t)probeNumber;
        return true;
    }

    void AppendProbeOffsetRow(std::ostringstream& out, const BakedGI::NearbyProbe& probe,
                              const DirectX::XMFLOAT3& previousOffset)
    {
        char row[768];
        std::snprintf(row, sizeof(row),
                      "{\"probe_index\":%u,\"previous_offset\":%s,\"applied_offset\":%s,"
                      "\"world_position\":%s,\"cell\":[%u,%u,%u],\"valid\":%s}",
                      probe.index,
                      EngineJson::FloatArray3(previousOffset.x, previousOffset.y, previousOffset.z).c_str(),
                      EngineJson::FloatArray3(probe.offset.x, probe.offset.y, probe.offset.z).c_str(),
                      EngineJson::FloatArray3(probe.world.x, probe.world.y, probe.world.z).c_str(),
                      probe.cellX, probe.cellY, probe.cellZ,
                      probe.valid ? "true" : "false");
        out << row;
    }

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

    if (request.cmd == "get_gi_probe_directional_irradiance")
    {
        Renderer& renderer = app.GetRenderer();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        float normal[3] = {};
        const char* normalSource = "pick";
        if (EngineJson::HasParam(request.paramsJson, "normal"))
        {
            std::vector<float> rawNormal;
            if (!EngineJson::FindFloatArrayParam(request.paramsJson, "normal", rawNormal) ||
                rawNormal.size() != 3)
                return Fail(request, "INVALID_PARAMS", "normal must be an array of 3 numbers");
            for (int i = 0; i < 3; ++i)
            {
                if (!std::isfinite(rawNormal[(size_t)i]))
                    return Fail(request, "INVALID_PARAMS", "normal must contain finite numbers");
                normal[i] = rawNormal[(size_t)i];
            }
            normalSource = "param";
        }
        else if (renderer.HasPickedSurface())
        {
            const PickedSurface& pick = renderer.GetPickedSurface();
            normal[0] = pick.worldNormal[0];
            normal[1] = pick.worldNormal[1];
            normal[2] = pick.worldNormal[2];
        }
        else
        {
            return Fail(request, "INVALID_PARAMS",
                        "normal is required when no surface is picked; Shift+left-click a surface or pass normal");
        }
        if (!NormalizeNormal(normal))
            return Fail(request, "INVALID_PARAMS", "normal must be a non-zero finite vector");

        bool includeSkyBins = true;
        if (EngineJson::HasParam(request.paramsJson, "include_sky_bins") &&
            !EngineJson::FindBoolParam(request.paramsJson, "include_sky_bins", includeSkyBins))
            return Fail(request, "INVALID_PARAMS", "include_sky_bins must be a boolean");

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

        std::vector<BakedGI::ProbeDirectionalSample> samples;
        if (!indices.empty() &&
            !renderer.ReadBakedGIProbeDirectionalIrradiance(indices.data(), (uint32_t)indices.size(),
                                                            normal, samples))
            return Fail(request, "ENGINE_ERROR", "GI probe directional irradiance readback failed");
        if (samples.size() != identity.size())
            return Fail(request, "ENGINE_ERROR", "GI probe directional irradiance readback size mismatch");

        const bool hasSkyAmbient = gi.HasSkyVisBins() &&
            renderer.GetSkyMatrixSRVIndex() != Sky::kMatrixNoSRV;

        std::ostringstream out;
        out << "{\"count\":" << identity.size()
            << ",\"has_sky_ambient\":" << (hasSkyAmbient ? "true" : "false")
            << ",\"normal\":" << EngineJson::FloatArray3(normal[0], normal[1], normal[2])
            << ",\"normal_source\":\"" << normalSource << "\""
            << ",\"include_sky_bins\":" << (includeSkyBins ? "true" : "false");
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
            const BakedGI::ProbeDirectionalSample& s = samples[i];
            if (i != 0)
                out << ",";
            char row[1536];
            std::snprintf(row, sizeof(row),
                          "{\"index\":%u,\"offset\":%s,\"world_position\":%s,"
                          "\"cell\":[%u,%u,%u],\"valid\":%s,"
                          "\"sky_bounce\":%s,\"sky_bounce_lum\":%.6f,"
                          "\"sun_bounce\":%s,\"sun_bounce_lum\":%.6f,"
                          "\"sky_ambient\":%s,\"sky_ambient_lum\":%.6f,"
                          "\"total\":%s,\"total_lum\":%.6f,"
                          "\"total_clamped\":%s,\"total_clamped_lum\":%.6f,"
                          "\"sky_vis_open_mean\":%.6f}",
                          p.index,
                          EngineJson::FloatArray3(p.offset.x, p.offset.y, p.offset.z).c_str(),
                          EngineJson::FloatArray3(p.world.x, p.world.y, p.world.z).c_str(),
                          p.cellX, p.cellY, p.cellZ,
                          p.valid ? "true" : "false",
                          EngineJson::FloatArray3(s.skyBounce[0], s.skyBounce[1], s.skyBounce[2]).c_str(),
                          s.skyBounceLum,
                          EngineJson::FloatArray3(s.sunBounce[0], s.sunBounce[1], s.sunBounce[2]).c_str(),
                          s.sunBounceLum,
                          EngineJson::FloatArray3(s.skyAmbient[0], s.skyAmbient[1], s.skyAmbient[2]).c_str(),
                          s.skyAmbientLum,
                          EngineJson::FloatArray3(s.total[0], s.total[1], s.total[2]).c_str(),
                          s.totalLum,
                          EngineJson::FloatArray3(s.totalClamped[0], s.totalClamped[1], s.totalClamped[2]).c_str(),
                          s.totalClampedLum,
                          s.skyVisOpenMean);
            // The closing brace is rewritten when sky bins are attached.
            std::string probeJson = row;
            if (includeSkyBins && hasSkyAmbient && !probeJson.empty() && probeJson.back() == '}')
            {
                probeJson.pop_back();
                std::ostringstream bins;
                bins << ",\"sky_vis_bins\":[";
                for (uint32_t b = 0; b < kSkyVisBinCount; ++b)
                {
                    if (b != 0)
                        bins << ",";
                    bins << s.skyVis[b];
                }
                bins << "],\"sky_ambient_bins\":[";
                for (uint32_t b = 0; b < kSkyVisBinCount; ++b)
                {
                    float dir[3] = {};
                    SkyVisBinDirection(b, dir);
                    const float lum = 0.2126f * s.skyAmbientBin[b][0] +
                                      0.7152f * s.skyAmbientBin[b][1] +
                                      0.0722f * s.skyAmbientBin[b][2];
                    if (b != 0)
                        bins << ",";
                    char binRow[384];
                    std::snprintf(binRow, sizeof(binRow),
                                  "{\"bin\":%u,\"direction\":%s,\"sky_vis\":%.6f,"
                                  "\"irradiance\":%s,\"irradiance_lum\":%.6f}",
                                  b,
                                  EngineJson::FloatArray3(dir[0], dir[1], dir[2]).c_str(),
                                  s.skyVis[b],
                                  EngineJson::FloatArray3(s.skyAmbientBin[b][0], s.skyAmbientBin[b][1],
                                                          s.skyAmbientBin[b][2]).c_str(),
                                  lum);
                    bins << binRow;
                }
                bins << "]}";
                probeJson += bins.str();
            }
            out << probeJson;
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

    if (request.cmd == "get_gi_probe_geometry")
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
        bool includeRays = false;

        if (EngineJson::HasParam(request.paramsJson, "include_rays") &&
            !EngineJson::FindBoolParam(request.paramsJson, "include_rays", includeRays))
            return Fail(request, "INVALID_PARAMS", "include_rays must be a boolean");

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

        if (includeRays && identity.size() > BakedGI::kMaxProbeGeometryRayReads)
            return Fail(request, "INVALID_PARAMS", "include_rays requires at most 8 probes");

        std::vector<uint32_t> indices;
        indices.reserve(identity.size());
        for (const BakedGI::NearbyProbe& row : identity)
            indices.push_back(row.index);

        std::vector<BakedGI::ProbeGeometrySample> samples;
        if (!indices.empty() &&
            !renderer.ReadBakedGIProbeGeometry(&app.GetModel(), app.GetFrameConstants(),
                                               indices.data(), (uint32_t)indices.size(),
                                               includeRays, samples))
            return Fail(request, "ENGINE_ERROR", "GI probe geometry readback failed");
        if (samples.size() != identity.size())
            return Fail(request, "ENGINE_ERROR", "GI probe geometry readback size mismatch");

        const float offsetLimit = BakedGI::kProbeOffsetLimit * gi.GetSpacing();
        const char* axisName[6] = { "pos_x", "neg_x", "pos_y", "neg_y", "pos_z", "neg_z" };
        const char* statusName[3] = { "miss", "frontface", "backface" };

        std::ostringstream out;
        out << "{\"count\":" << identity.size()
            << ",\"include_rays\":" << (includeRays ? "true" : "false")
            << ",\"dead_backface_threshold\":" << (BakedGI::kClassifyRayInstances / 4u)
            << ",\"offset_limit_m\":" << offsetLimit;
        if (!usedNamed)
        {
            out << ",\"radius_m\":" << radius
                << ",\"max_count\":" << maxCount
                << ",\"use_frustum\":" << (useFrustum ? "true" : "false");
        }
        out << ",\"probes\":[";
        for (size_t i = 0; i < identity.size(); ++i)
        {
            const BakedGI::ProbeGeometrySample& s = samples[i];
            if (i != 0)
                out << ",";
            char row[2048];
            std::snprintf(row, sizeof(row),
                          "{\"index\":%u,\"cell\":[%u,%u,%u],"
                          "\"lattice_position\":%s,\"offset\":%s,\"world_position\":%s,"
                          "\"offset_length_m\":%.6f,\"offset_limit_m\":%.6f,"
                          "\"stored_valid\":%s,\"stored_dead_backface\":%s,"
                          "\"backface_count\":%u,\"frontface_count\":%u,\"miss_count\":%u,"
                          "\"replay_valid\":%s,\"validity_match\":%s,"
                          "\"min_clearance_m\":%.6f,\"min_clearance_open\":%s,\"clearance\":{",
                          s.index, s.cell[0], s.cell[1], s.cell[2],
                          EngineJson::FloatArray3(s.latticePosition[0], s.latticePosition[1],
                                                  s.latticePosition[2]).c_str(),
                          EngineJson::FloatArray3(s.offset[0], s.offset[1], s.offset[2]).c_str(),
                          EngineJson::FloatArray3(s.worldPosition[0], s.worldPosition[1],
                                                  s.worldPosition[2]).c_str(),
                          s.offsetLength, offsetLimit,
                          s.storedValid ? "true" : "false",
                          s.storedDeadBackface ? "true" : "false",
                          s.backfaceCount, s.frontfaceCount, s.missCount,
                          s.replayValid ? "true" : "false",
                          s.validityMatch ? "true" : "false",
                          s.minClearance,
                          s.minClearanceOpen ? "true" : "false");
            out << row;
            for (uint32_t a = 0; a < 6u; ++a)
            {
                if (a != 0)
                    out << ",";
                const bool open = (s.clearanceOpenMask & (1u << a)) != 0u;
                char axis[128];
                if (open)
                    std::snprintf(axis, sizeof(axis), "\"%s\":{\"open\":true}", axisName[a]);
                else
                    std::snprintf(axis, sizeof(axis),
                                  "\"%s\":{\"open\":false,\"distance_m\":%.6f}",
                                  axisName[a], s.clearance[a]);
                out << axis;
            }
            out << "}";
            if (includeRays)
            {
                out << ",\"rays\":[";
                for (uint32_t r = 0; r < BakedGI::kClassifyRayInstances; ++r)
                {
                    const BakedGI::ProbeGeometryRay& ray = s.rays[r];
                    const char* status = (ray.status < 3u) ? statusName[ray.status] : "miss";
                    if (r != 0)
                        out << ",";
                    char rayBuf[384];
                    if (ray.status == 0u)
                    {
                        std::snprintf(rayBuf, sizeof(rayBuf),
                                      "{\"direction\":%s,\"status\":\"%s\"}",
                                      EngineJson::FloatArray3(ray.dir[0], ray.dir[1], ray.dir[2]).c_str(),
                                      status);
                    }
                    else
                    {
                        std::snprintf(rayBuf, sizeof(rayBuf),
                                      "{\"direction\":%s,\"status\":\"%s\",\"hit_t\":%.6f,"
                                      "\"instance\":%u,\"primitive\":%u}",
                                      EngineJson::FloatArray3(ray.dir[0], ray.dir[1], ray.dir[2]).c_str(),
                                      status, ray.hitT, ray.instance, ray.primitive);
                    }
                    out << rayBuf;
                }
                out << "]";
            }
            out << "}";
        }
        out << "]}";
        return Ok(request, out.str());
    }

    if (request.cmd == "evaluate_gi_probe_offsets")
    {
        Renderer& renderer = app.GetRenderer();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        double probeNumber = 0.0;
        if (!EngineJson::FindNumberParam(request.paramsJson, "probe_index", probeNumber) ||
            !std::isfinite(probeNumber) || probeNumber < 0.0 ||
            probeNumber != std::floor(probeNumber) ||
            probeNumber >= (double)gi.GetProbeCount())
            return Fail(request, "INVALID_PARAMS", "probe_index must be an integer in range");
        const uint32_t probeIndex = (uint32_t)probeNumber;

        std::vector<float> rawOffsets;
        if (!EngineJson::FindFloat3ArrayParam(request.paramsJson, "candidate_offsets", rawOffsets))
            return Fail(request, "INVALID_PARAMS", "candidate_offsets must be an array of [x, y, z] vectors");
        if (rawOffsets.empty() || (rawOffsets.size() / 3u) > BakedGI::kMaxProbeOffsetCandidates)
            return Fail(request, "INVALID_PARAMS", "candidate_offsets must contain 1 to 64 vectors");

        const float offsetLimit = BakedGI::kProbeOffsetLimit * gi.GetSpacing();
        const uint32_t candidateCount = (uint32_t)(rawOffsets.size() / 3u);
        for (uint32_t i = 0; i < candidateCount; ++i)
        {
            const float x = rawOffsets[i * 3u + 0u];
            const float y = rawOffsets[i * 3u + 1u];
            const float z = rawOffsets[i * 3u + 2u];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                return Fail(request, "INVALID_PARAMS", "candidate_offsets must contain finite numbers");
            const float len = std::sqrt(x * x + y * y + z * z);
            if (len > offsetLimit + 1e-5f)
                return Fail(request, "INVALID_PARAMS", "candidate_offsets exceed the 0.45 spacing sphere");
        }

        BakedGI::NearbyProbe identity;
        if (!gi.DescribeProbe(probeIndex, identity))
            return Fail(request, "INVALID_PARAMS", "probe_index is out of range");

        std::vector<float> evalOffsets;
        evalOffsets.reserve((candidateCount + 1u) * 3u);
        evalOffsets.push_back(identity.offset.x);
        evalOffsets.push_back(identity.offset.y);
        evalOffsets.push_back(identity.offset.z);
        evalOffsets.insert(evalOffsets.end(), rawOffsets.begin(), rawOffsets.end());

        const bool hasReceiver = renderer.HasPickedSurface();
        const PickedSurface* pick = hasReceiver ? &renderer.GetPickedSurface() : nullptr;
        std::vector<BakedGI::ProbeOffsetEvalSample> samples;
        if (!renderer.ReadBakedGIProbeOffsetEval(
                &app.GetModel(), app.GetFrameConstants(), probeIndex,
                evalOffsets.data(), candidateCount + 1u,
                hasReceiver ? pick->worldPosition : nullptr,
                hasReceiver ? pick->worldNormal : nullptr,
                samples))
            return Fail(request, "ENGINE_ERROR", "GI probe offset evaluation failed");
        if (samples.size() != candidateCount + 1u)
            return Fail(request, "ENGINE_ERROR", "GI probe offset evaluation size mismatch");

        const float lattice[3] = {
            identity.world.x - identity.offset.x,
            identity.world.y - identity.offset.y,
            identity.world.z - identity.offset.z
        };

        std::ostringstream out;
        out << "{\"probe_index\":" << probeIndex
            << ",\"lattice_position\":"
            << EngineJson::FloatArray3(lattice[0], lattice[1], lattice[2])
            << ",\"offset_limit_m\":" << offsetLimit
            << ",\"dead_backface_threshold\":" << (BakedGI::kClassifyRayInstances / 4u)
            << ",\"sky_sample_count\":" << BakedGI::kProbeOffsetSkySamples
            << ",\"has_receiver\":" << (hasReceiver ? "true" : "false");
        if (hasReceiver)
        {
            out << ",\"receiver_world_position\":"
                << EngineJson::FloatArray3(pick->worldPosition[0], pick->worldPosition[1],
                                           pick->worldPosition[2])
                << ",\"receiver_world_normal\":"
                << EngineJson::FloatArray3(pick->worldNormal[0], pick->worldNormal[1],
                                           pick->worldNormal[2]);
        }
        out << ",\"baseline\":";
        AppendOffsetEvalSample(out, samples[0], hasReceiver);
        out << ",\"candidates\":[";
        for (uint32_t i = 0; i < candidateCount; ++i)
        {
            if (i != 0)
                out << ",";
            AppendOffsetEvalSample(out, samples[i + 1u], hasReceiver);
        }
        out << "]}";
        return Ok(request, out.str());
    }

    if (request.cmd == "set_gi_probe_offset")
    {
        Renderer& renderer = app.GetRenderer();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        uint32_t probeIndex = 0;
        if (!ParseProbeIndex(request, gi.GetProbeCount(), probeIndex))
            return Fail(request, "INVALID_PARAMS", "probe_index must be an integer in range");

        std::vector<float> rawOffset;
        if (!EngineJson::FindFloatArrayParam(request.paramsJson, "offset", rawOffset) || rawOffset.size() != 3u)
            return Fail(request, "INVALID_PARAMS", "offset must be [x, y, z]");
        if (!std::isfinite(rawOffset[0]) || !std::isfinite(rawOffset[1]) || !std::isfinite(rawOffset[2]))
            return Fail(request, "INVALID_PARAMS", "offset must contain finite numbers");

        const float offsetLimit = BakedGI::kProbeOffsetLimit * gi.GetSpacing();
        const float len = std::sqrt(rawOffset[0] * rawOffset[0] + rawOffset[1] * rawOffset[1] +
                                    rawOffset[2] * rawOffset[2]);
        if (len > offsetLimit + 1e-5f)
            return Fail(request, "INVALID_PARAMS", "offset exceeds the 0.45 spacing sphere");

        const DirectX::XMFLOAT3 previous = gi.GetProbeOffset(probeIndex);
        const DirectX::XMFLOAT3 requested = { rawOffset[0], rawOffset[1], rawOffset[2] };
        const bool unchanged = previous.x == requested.x && previous.y == requested.y && previous.z == requested.z;
        const bool hadRestore = gi.HasProbeOffsetRestore(probeIndex);
        if (!unchanged)
        {
            gi.RememberProbeOffsetForRestore(probeIndex);
            DirectX::XMFLOAT3 applied = {};
            if (!gi.SetProbeOffset(probeIndex, requested, &applied, nullptr))
            {
                if (!hadRestore)
                    gi.ForgetProbeOffsetRestore(probeIndex);
                return Fail(request, "ENGINE_ERROR", "failed to store probe offset");
            }
            if (!renderer.RebakeSingleGIProbe(&app.GetModel(), probeIndex))
            {
                gi.SetProbeOffset(probeIndex, previous, nullptr, nullptr);
                renderer.RebakeSingleGIProbe(&app.GetModel(), probeIndex);
                if (!hadRestore)
                    gi.ForgetProbeOffsetRestore(probeIndex);
                return Fail(request, "ENGINE_ERROR", "GI probe rebake failed");
            }
            app.RequestBakedGIProbeFold(probeIndex);
        }

        BakedGI::NearbyProbe identity;
        if (!gi.DescribeProbe(probeIndex, identity))
            return Fail(request, "ENGINE_ERROR", "failed to describe probe after offset");

        std::ostringstream out;
        out << "{\"probe_index\":" << probeIndex
            << ",\"previous_offset\":"
            << EngineJson::FloatArray3(previous.x, previous.y, previous.z)
            << ",\"applied_offset\":"
            << EngineJson::FloatArray3(identity.offset.x, identity.offset.y, identity.offset.z)
            << ",\"world_position\":"
            << EngineJson::FloatArray3(identity.world.x, identity.world.y, identity.world.z)
            << ",\"cell\":[" << identity.cellX << "," << identity.cellY << "," << identity.cellZ << "]"
            << ",\"valid\":" << (identity.valid ? "true" : "false")
            << ",\"rebaked\":" << (unchanged ? "false" : "true")
            << ",\"offset_limit_m\":" << offsetLimit
            << ",\"nonzero_offset_count\":" << gi.CountNonZeroProbeOffsets()
            << ",\"unsaved_offsets\":" << (gi.HasUnsavedProbeOffsets() ? "true" : "false")
            << "}";
        return Ok(request, out.str());
    }

    if (request.cmd == "restore_gi_probe_offsets")
    {
        Renderer& renderer = app.GetRenderer();
        BakedGI& gi = renderer.GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        std::vector<uint32_t> probes;
        if (EngineJson::HasParam(request.paramsJson, "probe_indices"))
        {
            std::vector<int64_t> rawIndices;
            if (!EngineJson::FindIntArrayParam(request.paramsJson, "probe_indices", rawIndices))
                return Fail(request, "INVALID_PARAMS", "probe_indices must be an integer array");
            if (rawIndices.empty() || rawIndices.size() > 64u)
                return Fail(request, "INVALID_PARAMS", "probe_indices must contain 1 to 64 indexes");
            std::unordered_set<uint32_t> seen;
            for (int64_t raw : rawIndices)
            {
                if (raw < 0 || raw >= (int64_t)gi.GetProbeCount())
                    return Fail(request, "INVALID_PARAMS", "probe_indices contains an out-of-range index");
                const uint32_t probe = (uint32_t)raw;
                if (!seen.insert(probe).second)
                    continue;
                if (!gi.HasProbeOffsetRestore(probe))
                    return Fail(request, "INVALID_PARAMS", "probe_indices contains a probe with no MCP offset to restore");
                probes.push_back(probe);
            }
        }
        else
        {
            gi.CollectProbeOffsetRestores(probes);
        }

        std::ostringstream out;
        out << "{\"count\":" << probes.size() << ",\"probes\":[";
        uint32_t restored = 0;
        for (uint32_t probeIndex : probes)
        {
            DirectX::XMFLOAT3 baseline = {};
            if (!gi.GetProbeOffsetRestore(probeIndex, baseline))
                return Fail(request, "ENGINE_ERROR", "missing restore baseline");

            const DirectX::XMFLOAT3 previous = gi.GetProbeOffset(probeIndex);
            const bool unchanged = previous.x == baseline.x && previous.y == baseline.y && previous.z == baseline.z;
            if (!unchanged)
            {
                if (!gi.SetProbeOffset(probeIndex, baseline, nullptr, nullptr))
                    return Fail(request, "ENGINE_ERROR", "failed to restore probe offset");
                if (!renderer.RebakeSingleGIProbe(&app.GetModel(), probeIndex))
                {
                    gi.SetProbeOffset(probeIndex, previous, nullptr, nullptr);
                    renderer.RebakeSingleGIProbe(&app.GetModel(), probeIndex);
                    return Fail(request, "ENGINE_ERROR", "GI probe rebake failed");
                }
            }
            gi.ForgetProbeOffsetRestore(probeIndex);

            BakedGI::NearbyProbe identity;
            if (!gi.DescribeProbe(probeIndex, identity))
                return Fail(request, "ENGINE_ERROR", "failed to describe restored probe");
            if (restored != 0)
                out << ",";
            AppendProbeOffsetRow(out, identity, previous);
            ++restored;
        }
        out << "],\"nonzero_offset_count\":" << gi.CountNonZeroProbeOffsets()
            << ",\"unsaved_offsets\":" << (gi.HasUnsavedProbeOffsets() ? "true" : "false")
            << "}";

        if (restored == 1u)
            app.RequestBakedGIProbeFold(probes[0]);
        else if (restored > 1u)
            app.RequestBakedGIProbeFold(BakedGI::kSingleProbeNone);
        return Ok(request, out.str());
    }

    if (request.cmd == "save_gi_probe_offsets")
    {
        BakedGI& gi = app.GetRenderer().GetBakedGI();
        if (!gi.IsValid())
            return Fail(request, "NOT_FOUND", "GI probe grid is not baked");

        bool confirm = false;
        if (!EngineJson::FindBoolParam(request.paramsJson, "confirm", confirm) || !confirm)
            return Fail(request, "INVALID_PARAMS", "confirm must be true");

        if (!gi.SaveProbeLayout(app.GetModel().GetSourcePath()))
            return Fail(request, "ENGINE_ERROR", "failed to save probe offsets");

        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"saved\":true,\"nonzero_offset_count\":%u,\"unsaved_offsets\":false}",
                      gi.CountNonZeroProbeOffsets());
        return Ok(request, buf);
    }

    return Fail(request, "UNKNOWN_CMD", "command is not registered");
}
