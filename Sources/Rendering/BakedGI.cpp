#include "pch.h"

#include "BakedGI.h"
#include "Core/Model.h"
#include "Graphics/GraphicsHelper.h"

#include <DirectXCollision.h>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <utility>
#include <vector>
#include <cstddef>
#include <cassert>
#include <sstream>

#define JSMN_HEADER
#include <jsmn.h>

// =============================================================================
// Root-constant offset guards (C++ side only).
//
// SharedTypes.h is compiled by BOTH C++ and HLSL, so the guard cannot live
// there: offsetof and sizeof do not exist in HLSL. It lives here instead, against
// values measured from `dxc -Fc` on the BakedGI shaders. A mismatch makes a shader
// read one member as another with no build error, which is the class of defect
// that costs a day to find.
//
// Measured 2026-10-29, after the dead-slot cleanup.
//   BakedGIUpdateParams  (BakedGI_Update.hlsl): 0, 12, 16, 32, 60, 64
//     and, after the sky-pass matrix move: singleProbeIndex 68, Size 72.
//   BakedGIVisParams     (BakedGI_Visibility.hlsl): skyVisBinsUAVIdx 40,
//                            probeOffsetSRVIdx 44, singleProbeIndex 48, Size 52
//   BakedGIBakeParams    (BakedGI_Bake.hlsl):   seedDir 68, sunState 72,
//                            batchIndex 76, probeOffsetSRVIdx 80,
//                            singleProbeIndex 84, Size 88
//   BakedGIRayDebugParams (BakedGI_RayDebug.hlsl): seedDir 56, sunState 60,
//                            source 64, probeOffsetSRVIdx 68, Size 72
// Every field in these blocks is a 4-byte scalar, so these are plain cumulative
// sums; the guards exist to catch a field inserted in the middle.
// =============================================================================
static_assert(offsetof(BakedGIUpdateParams, sunIrradianceX)    == 0,  "update params: sun irradiance moved");
static_assert(offsetof(BakedGIUpdateParams, hour)              == 12, "update params: hour moved");
static_assert(offsetof(BakedGIUpdateParams, responseSRVIdx)    == 16, "update params: response SRV moved");
static_assert(offsetof(BakedGIUpdateParams, litSunUAVIdx)      == 32, "update params: lit sun UAV moved");
static_assert(offsetof(BakedGIUpdateParams, dimZ)              == 60, "update params: dimZ moved");
static_assert(offsetof(BakedGIUpdateParams, sunResponseSRVIdx) == 64, "update params: sun response SRV moved");
// The sky pass owns the ambient matrix. The fold only names the probe.
static_assert(offsetof(BakedGIUpdateParams, singleProbeIndex)  == 68, "update params: single probe index moved");
static_assert(sizeof(BakedGIUpdateParams)                      == 72, "update params: size changed");
static_assert(sizeof(BakedGIUpdateParams) <= sizeof(DDGIParams), "update params exceed root slot 12");

// BakedGIVisParams: offsets measured with `dxc -Fc` too. skyVisBinsUAVIdx 40,
// sizeof 44. The shared root slot 12 is sized by the 30-dword DDGIParams, so
// 11 dwords leave room.
static_assert(offsetof(BakedGIVisParams, metaUAVIdx)           == 36, "vis params: meta UAV moved");
static_assert(offsetof(BakedGIVisParams, skyVisBinsUAVIdx)     == 40, "vis params: sky-vis bins UAV moved");
static_assert(offsetof(BakedGIVisParams, probeOffsetSRVIdx)    == 44, "vis params: probe offset SRV moved");
static_assert(offsetof(BakedGIVisParams, singleProbeIndex)     == 48, "vis params: single probe index moved");
static_assert(sizeof(BakedGIVisParams)                         == 52, "vis params: size changed");

static_assert(offsetof(BakedGIBakeParams, seedDir)             == 68, "bake params: seedDir moved");
static_assert(offsetof(BakedGIBakeParams, sunState)            == 72, "bake params: sunState moved");
static_assert(offsetof(BakedGIBakeParams, batchIndex)          == 76, "bake params: batchIndex moved");
static_assert(offsetof(BakedGIBakeParams, probeOffsetSRVIdx)   == 80, "bake params: probe offset SRV moved");
static_assert(offsetof(BakedGIBakeParams, singleProbeIndex)    == 84, "bake params: single probe index moved");
static_assert(sizeof(BakedGIBakeParams)                        == 88, "bake params: size changed");
static_assert(sizeof(BakedGIBakeParams) <= sizeof(DDGIParams), "bake params exceed root slot 12");
// Partial bake starts in the converged buffer and must land there again.
static_assert((BakedGI::kBakeIterations % 2u) == 1u, "partial bake needs an odd iteration count");

static_assert(offsetof(BakedGIRayDebugParams, seedDir)         == 56, "ray-debug params: seedDir moved");
static_assert(offsetof(BakedGIRayDebugParams, sunState)        == 60, "ray-debug params: sunState moved");
static_assert(offsetof(BakedGIRayDebugParams, source)          == 64, "ray-debug params: source moved");
static_assert(offsetof(BakedGIRayDebugParams, probeOffsetSRVIdx) == 68, "ray-debug params: probe offset SRV moved");
static_assert(sizeof(BakedGIRayDebugParams)                    == 72, "ray-debug params: size changed");
static_assert(sizeof(BakedGIProbeIndexLabelParams)             == 32, "probe-index label params: size changed");
static_assert(sizeof(BakedGIProbeIndexLabelParams) <= sizeof(DDGIParams), "probe-index label params exceed root slot 12");
static_assert(sizeof(BakedGIProbeIrradianceParams)             == 36, "probe-irradiance params: size changed");
static_assert(sizeof(BakedGIProbeIrradianceParams) <= sizeof(DDGIParams), "probe-irradiance params exceed root slot 12");
static_assert(sizeof(BakedGIProbeIrradianceRecord)             == 96, "probe-irradiance record: size changed");
static_assert(sizeof(BakedGIReceiverParams)                    == 40, "receiver params: size changed");
static_assert(sizeof(BakedGIReceiverParams) <= sizeof(DDGIParams), "receiver params exceed root slot 12");
static_assert(sizeof(BakedGIReceiverRecord)                    == 80, "receiver record: size changed");
static_assert(sizeof(BakedGIReceiverWeightRow)                 == 128, "receiver weight row: size changed");
static_assert(sizeof(BakedGIReceiverWeightsRecord)             == 1120, "receiver weights record: size changed");
static_assert(sizeof(BakedGIProbeGeometryParams)               == 60, "probe-geometry params: size changed");
static_assert(sizeof(BakedGIProbeGeometryParams) <= sizeof(DDGIParams), "probe-geometry params exceed root slot 12");
static_assert(sizeof(BakedGIProbeGeometryRay)                  == 32, "probe-geometry ray: size changed");
static_assert(sizeof(BakedGIProbeGeometryRecord)               == 144, "probe-geometry record: size changed");
static_assert(sizeof(BakedGIProbeDirectionalParams)            == 48, "probe-directional params: size changed");
static_assert(sizeof(BakedGIProbeDirectionalParams) <= sizeof(DDGIParams), "probe-directional params exceed root slot 12");
static_assert(sizeof(BakedGIProbeDirectionalRecord)            == 432, "probe-directional record: size changed");
static_assert(sizeof(BakedGIProbeOffsetEvalParams)             == 80, "probe-offset eval params: size changed");
static_assert(sizeof(BakedGIProbeOffsetEvalParams) <= sizeof(DDGIParams), "probe-offset eval params exceed root slot 12");
static_assert(sizeof(BakedGIProbeOffsetEvalRecord)             == 144, "probe-offset eval record: size changed");

static_assert(offsetof(FrameConstants, bakedGIUseFilled)       == 1168, "bakedGIUseFilled offset moved");
// The two ray-debug source fields are appended after the last 4-byte scalar,
// so no pad is needed on either side. Measured with dxc as well: 1172, 1176,
// and the struct size 1180. Re-measure both sides when a field before these
// changes size or count.
static_assert(offsetof(FrameConstants, bakedGIRayDebugSource)  == 1172, "ray-debug source field moved");
static_assert(offsetof(FrameConstants, bakedGIRayDebugSkyDir)  == 1176, "ray-debug sky bin field moved");
// The photon-map fields are appended after the sky-bin field, all 4-byte
// scalars, so no pad is needed on either side. Measured with dxc as well:
// 1180, 1184, 1188, 1192, 1196, and the struct size 1200.
static_assert(offsetof(FrameConstants, bakedGIPhotonSRVIndex)  == 1180, "photon SRV field moved");
static_assert(offsetof(FrameConstants, bakedGIPhotonCount)     == 1184, "photon count field moved");
static_assert(offsetof(FrameConstants, bakedGIPhotonSunState)  == 1188, "photon state field moved");
static_assert(offsetof(FrameConstants, bakedGIPhotonFluxScale) == 1192, "photon flux scale moved");
static_assert(offsetof(FrameConstants, bakedGIPhotonIdxSRVIndex) == 1196, "photon index list field moved");
// Fetch-side sky ambient (option A): three scalars appended after the photon
// index list field. Measured with dxc on BakedGI_Debug.hlsl too. The flag at
// 1208 is RETIRED and INERT: the ambient is unconditional now (2026-11-06),
// and the field stays only because FrameConstants is append-only.
static_assert(offsetof(FrameConstants, bakedGIVisBinsSRVIndex)      == 1200, "ambient bins SRV moved");
static_assert(offsetof(FrameConstants, bakedGIAmbientMatrixSRVIndex) == 1204, "ambient matrix SRV moved");
static_assert(offsetof(FrameConstants, bakedGIAmbientSky)            == 1208, "ambient flag moved");
// Chebyshev Visibility debug view (view 11) colour channel. Measured with
// dxc on BakedGI_Debug.hlsl too.
static_assert(offsetof(FrameConstants, bakedGIMomentsChannel)        == 1212, "moments-channel field moved");
// Probe-debug overlay composite. Measured with dxc on BakedGI_Debug.hlsl too.
static_assert(offsetof(FrameConstants, bakedGIDebugOverlaySRVIndex) == 1216, "debug overlay SRV moved");
static_assert(offsetof(FrameConstants, bakedGIProbeOffsetSRVIndex) == 1220, "probe offset SRV moved");
static_assert(offsetof(FrameConstants, bakedGIActiveProbeSRVIndex) == 1224, "active probe SRV moved");
static_assert(offsetof(FrameConstants, bakedGIActiveProbeCount)    == 1228, "active probe count moved");
static_assert(offsetof(FrameConstants, skyMatrixUAVIdx)            == 1232, "sky matrix UAV moved");
static_assert(offsetof(FrameConstants, bakedGIIrradianceGapRatio)  == 1236, "irradiance-gap ratio moved");
static_assert(offsetof(FrameConstants, bakedGIPickPad0)            == 1240, "pick pad 0 moved");
static_assert(offsetof(FrameConstants, bakedGIPickPad1)            == 1244, "pick pad 1 moved");
static_assert(offsetof(FrameConstants, bakedGIPickPosition)        == 1248, "pick position moved");
static_assert(offsetof(FrameConstants, bakedGIPickNormal)          == 1264, "pick normal moved");
static_assert(offsetof(FrameConstants, bakedGIPickView)            == 1280, "pick view moved");
static_assert(sizeof(FrameConstants)                           == 1296, "FrameConstants size changed");
// The retired SH9 sky-visibility SRV index. The FIELD is permanently inert
// (the V views that read it are gone; FrameConstants is append-only), and the
// assert keeps the offset stable for the fields after it. Measured with dxc:
// 732. Nothing downstream moved, so the pads further on still hold.
static_assert(offsetof(FrameConstants, bakedGISkyVisSRVIndex)  == 732, "sky-vis SRV index moved");

// -----------------------------------------------------------------------------
// Ray-debug RECORD layout. The stride comes from BAKED_GI_RAY_RECORD_F4
// (SharedTypes.h), which both shader files also read, so this block guards the
// CPU arithmetic that the shader compiler cannot see: the field float4 indices
// used by the readback, and the two buffer sizes the dispatch and the copy use.
// Every number below is also printed in the layout comment of SharedTypes.h.
// -----------------------------------------------------------------------------
static_assert(BakedGI::kRayRecordF4 == 8u,        "ray record: stride changed");
static_assert(BakedGI::kRayRecordBytes == 128u,   "ray record: a record is not 128 B");
// The first six float4 keep their original offsets and meanings. A change here
// moves every reader at once, so the guard is explicit about all six.
static_assert(BakedGI::kRayRecF4GatherDir  == 0u, "ray record: rec0 moved");
static_assert(BakedGI::kRayRecF4Albedo     == 1u, "ray record: rec1 moved");
static_assert(BakedGI::kRayRecF4L          == 2u, "ray record: rec2 moved");
static_assert(BakedGI::kRayRecF4Efb        == 3u, "ray record: rec3 moved");
static_assert(BakedGI::kRayRecF4HitNormal  == 4u, "ray record: rec4 moved");
static_assert(BakedGI::kRayRecF4HitPos     == 5u, "ray record: rec5 moved");
static_assert(BakedGI::kRayRecF4Shadow     == 6u, "ray record: rec6 moved");
static_assert(BakedGI::kRayRecF4ShadowInfo == 7u, "ray record: rec7 moved");
// 16 directions x 64 records x 8 float4 = 8,192, then 16 x 9 for the table.
static_assert(BakedGI::kRayDebugTableBase == 8192u, "ray debug: table base moved");
static_assert(BakedGI::kRayDebugBufF4s    == 8336u, "ray debug: buffer float4 count moved");
static_assert(BakedGI::kRayDebugBufBytes  == 133376u, "ray debug: buffer size moved");
static_assert(BakedGI::kRayDebugReadbackBytes == 135680u, "ray debug: readback size moved");
// The response record shrank from 10 float4 to 9 when the cone visibility left
// slot 9. The stride is read by the bake, the term fold, the ray
// debug and the CPU readback, so a regression must fail somewhere that names it.
static_assert(BakedGI::kResponseFloat4s == 9u, "response record: stride changed");
static_assert(BakedGI::kResponseFloats  == 9u, "mono response record: stride changed");
static_assert(BakedGI::kRayDebugTableBytes == 2304u, "ray debug: stored table size moved");
// The three secondary status values are read by the shader writer, the shader
// viewer and this readback, so a renumber has to fail somewhere that names it.
static_assert(BAKED_GI_RAY_SHADOW_NONE    == 0u, "ray record: shadow status NONE moved");
static_assert(BAKED_GI_RAY_SHADOW_OPEN    == 1u, "ray record: shadow status OPEN moved");
static_assert(BAKED_GI_RAY_SHADOW_BLOCKED == 2u, "ray record: shadow status BLOCKED moved");
// The channel number is written in three files and read by the renderer's
// instance-count branch, so it is checked against the mirror it must agree with.
static_assert(BakedGI::kRayFanChannelDeltaDirs == 7u, "ray fan: DeltaDirections channel moved");
static_assert(BakedGI::kRayFanChannelVHitRay   == 8u, "ray fan: VHit Ray channel moved");
static_assert(BakedGI::kClassifyRayInstances == 32u, "classify rays: instance count moved");
// The photon deposit stride and capacity are read by the emit dispatch's
// buffer sizing, the shader's slot clamp and the debug view's record walk, so
// a change must fail somewhere that names it. The shader's mirrors are
// BAKED_GI_PHOTON_CAP / BAKED_GI_PHOTON_F4 (BakedGI.hlsli).
static_assert(BakedGI::kPhotonCap == BAKED_GI_PHOTON_CAP, "photon map: capacity mirror changed");
static_assert(BakedGI::kPhotonF4  == BAKED_GI_PHOTON_F4,  "photon map: record stride mirror changed");
static_assert(BakedGI::kPhotonNoSRV == 0xFFFFFFFFu, "photon map: sentinel changed");
// The ray-debug replay reproduces the FINAL transport iteration's gather and
// assumes it is GUIDED (BakedGI_RayDebug.hlsl builds a guide unconditionally).
// Iterations > 0 are guided (BakedGI_Bake.hlsl), so this holds while at least
// two iterations run. One iteration would leave the replay tracing a uniform
// stream against a stored table it can no longer match.
static_assert(BakedGI::kBakeIterations >= 2, "guided gather: the replay needs the final iteration guided");

// =============================================================================
// Authored probe offsets — sparse JSON beside the executable.
// =============================================================================
namespace
{

constexpr uint32_t kProbeLayoutVersion = 1;

std::filesystem::path ProbeLayoutPath(const std::string& modelPath, float spacing)
{
    const std::filesystem::path dir = GraphicsHelper::GetCacheDir(L"Probes");
    if (dir.empty() || modelPath.empty())
        return {};
    char sp[32];
    snprintf(sp, sizeof(sp), "%.2f", static_cast<double>(spacing));
    return dir / (std::filesystem::path(modelPath).stem().string() + "_s" + sp + ".probes.json");
}

bool JsonTokenEquals(const std::string& json, const jsmntok_t& tok, const char* s)
{
    if (tok.type != JSMN_STRING)
        return false;
    const int len = tok.end - tok.start;
    return (int)strlen(s) == len && json.compare((size_t)tok.start, (size_t)len, s) == 0;
}

std::string JsonTokenString(const std::string& json, const jsmntok_t& tok)
{
    if (tok.type != JSMN_STRING && tok.type != JSMN_PRIMITIVE)
        return {};
    return json.substr((size_t)tok.start, (size_t)(tok.end - tok.start));
}

int JsonSkipToken(const std::vector<jsmntok_t>& tokens, int i)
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

bool JsonParseFloat(const std::string& json, const jsmntok_t& tok, float& out)
{
    const std::string text = JsonTokenString(json, tok);
    if (text.empty())
        return false;
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (end == text.c_str() || !std::isfinite(value))
        return false;
    out = value;
    return true;
}

bool JsonParseUint(const std::string& json, const jsmntok_t& tok, uint32_t& out)
{
    const std::string text = JsonTokenString(json, tok);
    if (text.empty())
        return false;
    char* end = nullptr;
    const unsigned long value = std::strtoul(text.c_str(), &end, 10);
    if (end == text.c_str())
        return false;
    out = (uint32_t)value;
    return true;
}

bool JsonParseFloat3(const std::string& json, const std::vector<jsmntok_t>& tokens, int arrayIndex,
                     DirectX::XMFLOAT3& out)
{
    if (arrayIndex < 0 || arrayIndex >= (int)tokens.size() || tokens[arrayIndex].type != JSMN_ARRAY
        || tokens[arrayIndex].size != 3)
        return false;
    int i = arrayIndex + 1;
    float xyz[3] = {};
    for (int c = 0; c < 3; ++c)
    {
        if (i >= (int)tokens.size() || !JsonParseFloat(json, tokens[i], xyz[c]))
            return false;
        i = JsonSkipToken(tokens, i);
    }
    out = { xyz[0], xyz[1], xyz[2] };
    return true;
}

bool JsonParseUint3(const std::string& json, const std::vector<jsmntok_t>& tokens, int arrayIndex,
                    uint32_t out[3])
{
    if (arrayIndex < 0 || arrayIndex >= (int)tokens.size() || tokens[arrayIndex].type != JSMN_ARRAY
        || tokens[arrayIndex].size != 3)
        return false;
    int i = arrayIndex + 1;
    for (int c = 0; c < 3; ++c)
    {
        if (i >= (int)tokens.size() || !JsonParseUint(json, tokens[i], out[c]))
            return false;
        i = JsonSkipToken(tokens, i);
    }
    return true;
}

std::string JsonEscape(const std::string& s)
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
            out += (char)c;
            break;
        }
    }
    return out;
}

} // namespace

void BakedGI::CreatePipelines(ID3D12Device* device, ID3D12RootSignature* rootSignature)
{
    // --- Bake (compute, uses inline ray queries via CommonTracing) ---
    {
        std::cout << "[BakedGI] compiling bake shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_Bake.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] bake shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_BakePSO));
        }
    }

    // --- Step-3 visibility bake: octahedral depth moments (compute, ray queries) ---
    {
        std::cout << "[BakedGI] compiling visibility bake shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_Visibility.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] visibility bake shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_VisBakePSO));
        }
    }

    // --- Per-frame lit-probe update (compute) ---
    {
        std::cout << "[BakedGI] compiling update shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_Update.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] update shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_UpdatePSO));
        }
    }

    // --- Fullscreen backface-contamination leak map (post-composite, alpha-blended) ---
    {
        std::cout << "[BakedGI] compiling leak-map shaders..." << std::endl;
        auto vs = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "LeakVS", "vs_6_6");
        auto ps = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "LeakPS", "ps_6_6");
        std::cout << "[BakedGI] leak-map shaders: " << (vs.empty() || ps.empty() ? "FAILED" : "ok") << std::endl;
        if (!vs.empty() && !ps.empty())
        {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature         = rootSignature;
            desc.VS                      = { vs.data(), vs.size() };
            desc.PS                      = { ps.data(), ps.size() };
            desc.BlendState              = CD3DX12_BLEND_DESC(D3D12_DEFAULT);
            desc.SampleMask              = UINT_MAX;
            desc.RasterizerState         = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT); // FillMode=SOLID etc.
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;                  // fullscreen triangle
            desc.PrimitiveTopologyType   = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets        = 1;
            desc.SampleDesc.Count        = 1;
            desc.RTVFormats[0]           = DXGI_FORMAT_R8G8B8A8_UNORM; // backbuffer (post-composite)
            desc.DepthStencilState.DepthEnable = FALSE;
            // Alpha blend: sky pixels write a=0 so the tonemapped scene shows
            // through; geometry pixels (a=1) replace.
            desc.BlendState.RenderTarget[0].BlendEnable    = TRUE;
            desc.BlendState.RenderTarget[0].SrcBlend       = D3D12_BLEND_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].DestBlend      = D3D12_BLEND_INV_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].BlendOp        = D3D12_BLEND_OP_ADD;
            desc.BlendState.RenderTarget[0].SrcBlendAlpha  = D3D12_BLEND_ONE;
            desc.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
            desc.BlendState.RenderTarget[0].BlendOpAlpha   = D3D12_BLEND_OP_ADD;
            HRESULT hr = device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&m_LeakDebugPSO));
            if (FAILED(hr))
                std::cerr << "[BakedGI] leak-map PSO creation failed (hr = 0x"
                          << std::hex << hr << std::dec << ")" << std::endl;
        }
    }

    // --- Probe placement debug cubes (depth-tested, internal-res overlay) ---
    {
        std::cout << "[BakedGI] compiling debug shaders..." << std::endl;
        auto vs = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "VSMain", "vs_6_6");
        auto ps = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "PSMain", "ps_6_6");
        std::cout << "[BakedGI] debug shaders: " << (vs.empty() || ps.empty() ? "FAILED" : "ok") << std::endl;
        if (!vs.empty() && !ps.empty())
        {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature         = rootSignature;
            desc.VS                      = { vs.data(), vs.size() };
            desc.PS                      = { ps.data(), ps.size() };
            desc.BlendState              = CD3DX12_BLEND_DESC(D3D12_DEFAULT);
            desc.SampleMask              = UINT_MAX;
            desc.RasterizerState         = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT);
            // Engine convention (GBuffer/DeferredLighting/Shadow/Transparency/
            // Meshlet all set this): geometry is CCW-from-outside.
            desc.RasterizerState.FrontCounterClockwise = TRUE;
            desc.PrimitiveTopologyType   = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets        = 1;
            desc.SampleDesc.Count        = 1;
            // The overlay target (Renderer::m_ProbeDebugOverlayTex), internal
            // resolution, LDR.
            desc.RTVFormats[0]           = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.DSVFormat               = DXGI_FORMAT_D32_FLOAT;
            // Adria-style occlusion: the DSV holds a COPY of the GBuffer depth
            // (the copy is the TAAU answer — a DSV must match its render
            // target, so the overlay is internal-res like the depth). Reverse-Z
            // means NEARER = LARGER, so GreaterEqual passes a probe at the same
            // depth or in front, and DepthWriteMask ALL makes the balls occlude
            // EACH OTHER in draw order — the one thing the old manual compare
            // could never do.
            desc.DepthStencilState.DepthEnable    = TRUE;
            desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            desc.DepthStencilState.DepthFunc      = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
            device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&m_DebugPSO));

            // X-RAY variant for the cage trace: same shaders, depth disabled,
            // so the whole trace chain stays visible through walls.
            desc.DepthStencilState.DepthEnable = FALSE;
            device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&m_DebugXrayPSO));
        }
    }

    // --- Overlay composite (overlay RT -> backbuffer, alpha-blended) ---
    {
        auto vs = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "CompVS", "vs_6_6");
        auto ps = GraphicsHelper::CompileShader("Shaders/BakedGI_Debug.hlsl", "CompPS", "ps_6_6");
        std::cout << "[BakedGI] debug composite shaders: " << (vs.empty() || ps.empty() ? "FAILED" : "ok") << std::endl;
        if (!vs.empty() && !ps.empty())
        {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature         = rootSignature;
            desc.VS                      = { vs.data(), vs.size() };
            desc.PS                      = { ps.data(), ps.size() };
            desc.BlendState              = CD3DX12_BLEND_DESC(D3D12_DEFAULT);
            desc.SampleMask              = UINT_MAX;
            desc.RasterizerState         = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT);
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE; // fullscreen triangle
            desc.PrimitiveTopologyType   = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets        = 1;
            desc.SampleDesc.Count        = 1;
            desc.RTVFormats[0]           = DXGI_FORMAT_R8G8B8A8_UNORM; // backbuffer
            desc.DepthStencilState.DepthEnable = FALSE;
            // The overlay clears to alpha 0 and geometry writes alpha 1, so
            // the blend shows the tonemapped scene through empty regions and
            // replaces it under drawn probes — the leak map's blend, with the
            // same reasoning.
            desc.BlendState.RenderTarget[0].BlendEnable    = TRUE;
            desc.BlendState.RenderTarget[0].SrcBlend       = D3D12_BLEND_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].DestBlend      = D3D12_BLEND_INV_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].BlendOp        = D3D12_BLEND_OP_ADD;
            desc.BlendState.RenderTarget[0].SrcBlendAlpha  = D3D12_BLEND_ONE;
            desc.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
            desc.BlendState.RenderTarget[0].BlendOpAlpha   = D3D12_BLEND_OP_ADD;
            device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&m_DebugCompositePSO));
        }
    }

    // --- Ray-debug re-trace (compute, on demand — debug only) ---
    {
        std::cout << "[BakedGI] compiling ray-debug shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_RayDebug.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] ray-debug shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_RayDebugPSO));
        }
    }

    // --- Per-term response-ball fold (compute, debug view 8) ---
    // Rides the bake list, so it is compiled here with the bake: a shader error
    // then shows up in this log line rather than only in a missing view.
    {
        std::cout << "[BakedGI] compiling iteration-fold shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_IterFold.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] iteration-fold shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_IterFoldPSO));
        }
    }

    // --- First-bounce photon-map emit (compute, on demand, debug-first) ---
    {
        std::cout << "[BakedGI] compiling photon emit shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_PhotonEmit.hlsl", "main", "cs_6_6");
        std::cout << "[BakedGI] photon emit shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_PhotonEmitPSO));
        }
    }

    // --- Placement nearby probe-index labels (compute, debug text producer) ---
    {
        std::cout << "[BakedGI] compiling probe-index label shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ProbeIndexLabels.hlsl",
                                                "ProbeIndexLabelsCS", "cs_6_6");
        std::cout << "[BakedGI] probe-index label shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ProbeIndexLabelPSO));
        }
    }

    // --- MCP irradiance readback (compute, on demand, no ray query) ---
    {
        std::cout << "[BakedGI] compiling probe-irradiance readback shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ProbeReadback.hlsl",
                                                "ProbeIrradianceCS", "cs_6_6");
        std::cout << "[BakedGI] probe-irradiance readback shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ProbeIrradiancePSO));
        }
    }

    // --- MCP receiver readback (compute, on demand, production fetch) ---
    {
        std::cout << "[BakedGI] compiling receiver readback shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ReceiverReadback.hlsl",
                                                "ReceiverCS", "cs_6_6");
        std::cout << "[BakedGI] receiver readback shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ReceiverPSO));
        }
    }

    // --- MCP receiver cage-weight dump (compute, on demand, production fetch) ---
    {
        std::cout << "[BakedGI] compiling receiver weights shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ReceiverReadback.hlsl",
                                                "ReceiverWeightsCS", "cs_6_6");
        std::cout << "[BakedGI] receiver weights shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ReceiverWeightsPSO));
        }
    }

    // --- MCP probe-geometry readback (compute, on demand, classification replay) ---
    {
        std::cout << "[BakedGI] compiling probe-geometry readback shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ProbeGeometry.hlsl",
                                                "ProbeGeometryCS", "cs_6_6");
        std::cout << "[BakedGI] probe-geometry readback shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            const HRESULT geomHr = device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ProbeGeometryPSO));
            if (FAILED(geomHr))
                std::cerr << "[BakedGI] probe-geometry CreateComputePipelineState failed" << std::endl;
        }
    }

    // --- MCP directional irradiance readback (compute, on demand, SH9 at N) ---
    {
        std::cout << "[BakedGI] compiling probe-directional readback shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ProbeDirectional.hlsl",
                                                "ProbeDirectionalCS", "cs_6_6");
        std::cout << "[BakedGI] probe-directional readback shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            const HRESULT dirHr = device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ProbeDirectionalPSO));
            if (FAILED(dirHr))
                std::cerr << "[BakedGI] probe-directional CreateComputePipelineState failed" << std::endl;
        }
    }

    // --- MCP probe-offset evaluation (compute, on demand, hypothetical positions) ---
    {
        std::cout << "[BakedGI] compiling probe-offset eval shader..." << std::endl;
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = rootSignature;
        auto cs = GraphicsHelper::CompileShader("Shaders/BakedGI_ProbeOffsetEval.hlsl",
                                                "ProbeOffsetEvalCS", "cs_6_6");
        std::cout << "[BakedGI] probe-offset eval shader: " << (cs.empty() ? "FAILED" : "ok") << std::endl;
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            const HRESULT evalHr = device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_ProbeOffsetEvalPSO));
            if (FAILED(evalHr))
                std::cerr << "[BakedGI] probe-offset eval CreateComputePipelineState failed" << std::endl;
        }
    }

}

bool BakedGI::RecordBake(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                         ID3D12RootSignature* rootSignature, Model* model,
                         D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                         D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                         D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                         D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                         D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                         D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                         float spacing, ProbeOffsetBakeMode offsetMode)
{
    if (!device || !cmdList || !rootSignature || !model || !m_BakePSO)
        return false;

    // The sun table belongs to the previous bake's sun and grid. Clear the flag
    // first, so an early return cannot leave a stale sun table readable.
    m_SunResponseValid = false;
    // The per-term capture is produced by the dispatch path below. Cleared here
    // so the cache-load early return cannot leave a previous bake's balls
    // standing as if they described this grid.
    m_EfbBallsValid   = false;
    // The photon map keys on the PREVIOUS bake's grid. Void it here, before
    // any early return, so no view can read deposits against a grid that no
    // longer exists. Both flags, so the validity pair never disagrees. A new
    // map is one button press.
    m_PhotonValid     = false;
    m_PhotonIdxValid  = false;

    // --- Grid from the scene bounds (auto-grow spacing to fit the caps) ---
    const DirectX::BoundingBox bounds = model->GetSceneWorldBounds();
    DirectX::XMFLOAT3 mn, mx;
    {
        DirectX::XMFLOAT3 c = bounds.Center, e = bounds.Extents;
        DirectX::XMFLOAT3 sceneMin = { c.x - e.x, c.y - e.y, c.z - e.z };
        DirectX::XMFLOAT3 sceneMax = { c.x + e.x, c.y + e.y, c.z + e.z };
        std::cout << "[BakedGI] Scene bounds: min=(" << sceneMin.x << ", " << sceneMin.y << ", " << sceneMin.z
                  << ") max=(" << sceneMax.x << ", " << sceneMax.y << ", " << sceneMax.z << ") "
                  << "size=(" << sceneMax.x - sceneMin.x << ", " << sceneMax.y - sceneMin.y << ", "
                  << sceneMax.z - sceneMin.z << " m)" << std::endl;
        mn = { sceneMin.x - spacing, sceneMin.y - spacing, sceneMin.z - spacing };
        mx = { sceneMax.x + spacing, sceneMax.y + spacing, sceneMax.z + spacing };
    }

    const uint32_t prevDimX = m_DimX, prevDimY = m_DimY, prevDimZ = m_DimZ;
    const uint32_t prevCount = m_ProbeCount;
    const float prevSpacing = m_Spacing;
    const DirectX::XMFLOAT3 prevMin = m_GridMin;
    const bool prevOffsets = (m_ProbeOffsetsCPU.size() == prevCount) && (prevCount != 0u);

    m_Spacing = spacing;
    for (uint32_t guard = 0; guard < 32; ++guard)
    {
        m_DimX = std::max(2u, (uint32_t)std::ceil((mx.x - mn.x) / m_Spacing) + 1u);
        m_DimY = std::max(2u, (uint32_t)std::ceil((mx.y - mn.y) / m_Spacing) + 1u);
        m_DimZ = std::max(2u, (uint32_t)std::ceil((mx.z - mn.z) / m_Spacing) + 1u);
        uint64_t count = (uint64_t)m_DimX * m_DimY * m_DimZ;
        if (m_DimX <= kMaxDim && m_DimY <= kMaxDim && m_DimZ <= kMaxDim && count <= kMaxProbeCount)
            break;
        m_Spacing *= 1.25f;
    }
    m_ProbeCount = m_DimX * m_DimY * m_DimZ;
    m_GridMin = mn;
    m_Valid = false; // set at the end; the buffers below are the source of truth

    const bool sameOffsetGrid = prevOffsets
        && m_DimX == prevDimX && m_DimY == prevDimY && m_DimZ == prevDimZ
        && m_ProbeCount == prevCount
        && std::fabs(m_Spacing - prevSpacing) <= 1e-6f
        && std::fabs(m_GridMin.x - prevMin.x) <= 1e-4f
        && std::fabs(m_GridMin.y - prevMin.y) <= 1e-4f
        && std::fabs(m_GridMin.z - prevMin.z) <= 1e-4f;
    if (offsetMode != ProbeOffsetBakeMode::PreserveInMemory || !sameOffsetGrid)
    {
        m_ProbeOffsetsCPU.assign(m_ProbeCount, DirectX::XMFLOAT4{ 0.0f, 0.0f, 0.0f, 0.0f });
        ClearProbeOffsetRestore();
    }
    m_ProbeOffsetsDirty = true;

    if (m_Spacing != spacing)
        std::cout << "[BakedGI] Spacing auto-grew " << spacing << "m -> " << m_Spacing
                  << "m to fit the probe cap (" << kMaxProbeCount << " probes / "
                  << kMaxDim << " per axis)" << std::endl;

    std::cout << "[BakedGI] Baking probe grid: " << m_DimX << "x" << m_DimY << "x" << m_DimZ
              << " : " << m_Spacing << "m (" << m_ProbeCount << " probes, "
              << kBakeIterations << " series iterations, "
              << kBakeGatherBatches << " batches x " << kBakeGatherRays
              << " rotated fibonacci rays (" << (kBakeGatherBatches * kBakeGatherRays)
              << " total) for each of " << kDirections << " directions"
              << " + " << kSunStates << " sun hour-state passes)"
              << " — world " << (mx.x - mn.x) << "x" << (mx.y - mn.y) << "x" << (mx.z - mn.z) << "m" << std::endl;

    if (!CreateProbeBuffers())
        return false;
    if (offsetMode == ProbeOffsetBakeMode::LoadFromDisk)
        LoadProbeLayout(model->GetSourcePath());
    RecordProbeOffsetUpload(cmdList);
    // The per-bin sky-visibility payload, reported once for each bake. 64 B for
    // each probe: the fetch-side sky ambient reads it through the cage weights.
    std::cout << "[BakedGI] sky-visibility bins buffer: " << GetSkyVisBinsBytes() << " B ("
              << kSkyVisBinsPerProbe * sizeof(float) << " B for each probe, "
              << m_ProbeCount << " probes)" << std::endl;

    // Debug-only capture buffers (term snapshots + folded balls). A failure here
    // does not void the bake: the capture is a debug aid, so record without it
    // and let the "Efb Contribution" view report that it has nothing to read.
    const bool iterCapture = CreateIterationBuffers();
    if (!iterCapture)
        std::cerr << "[BakedGI] iteration capture unavailable — the Efb Contribution view will be empty" << std::endl;

    // --- Record the series-expansion iterations (ping-pong) ---
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);

    // --- Step-3 visibility bake FIRST: the transport iterations' feedback
    // reads are visibility-weighted (BakedGI_Bake.hlsl EvalResponseIndirect
    // gates each feedback cage probe with backface + Chebyshev weights read
    // from these moment maps), so the moments must exist before iteration 1.
    // Rides the same list and root bindings (CBV b0 + material/draw-node/
    // TLAS/index/vertex SRVs) as the transport dispatches; only the b2
    // root-constants block and PSO change. One 16x16-thread group per probe;
    // probes tile across (x = kVisDispatchX, y) to respect the 65535-per-axis
    // dispatch cap (kMaxProbeCount is 131072).
    if (m_VisBakePSO)
    {
        BakedGIVisParams vp = {};
        vp.gridMinX = m_GridMin.x; vp.gridMinY = m_GridMin.y; vp.gridMinZ = m_GridMin.z;
        vp.spacing  = m_Spacing;
        vp.dimX = m_DimX; vp.dimY = m_DimY; vp.dimZ = m_DimZ;
        vp.probeCount = m_ProbeCount;
        vp.visUAVIdx  = (uint32_t)m_Visibility.uavIndex;
        vp.metaUAVIdx = (uint32_t)m_Meta.uavIndex;
        vp.skyVisBinsUAVIdx = (uint32_t)m_SkyVisBins.uavIndex;
        vp.probeOffsetSRVIdx = GetProbeOffsetSRVIndex();
        vp.singleProbeIndex  = kSingleProbeNone; // whole grid

        cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIVisParams) / 4, &vp, 0);
        cmdList->SetPipelineState(m_VisBakePSO.Get());
        cmdList->Dispatch(kVisDispatchX, (m_ProbeCount + kVisDispatchX - 1) / kVisDispatchX, 1);

        // Barrier ALL THREE outputs: the transport iterations read the meta bits
        // the classification lane wrote (the visibility barrier alone would
        // leave that write-read unordered). The bin buffer is read by the
        // runtime FETCH from the pixel stage on later frames, so it gets
        // its pixel-read transition at the end of the bake, not here.
        D3D12_RESOURCE_BARRIER visBarriers[3] = {
            CD3DX12_RESOURCE_BARRIER::UAV(m_Visibility.resource.Get()),
            CD3DX12_RESOURCE_BARRIER::UAV(m_Meta.resource.Get()),
            CD3DX12_RESOURCE_BARRIER::UAV(m_SkyVisBins.resource.Get()),
        };
        cmdList->ResourceBarrier(3, visBarriers);
        m_SkyVisBinsValid = true;
    }
    else
    {
        std::cerr << "[BakedGI] Visibility bake PSO missing — Chebyshev weights skipped" << std::endl;
        // No dispatch wrote the bins, so their bytes are undefined. Mark them
        // unavailable: the fetch-side ambient then declines to read them,
        // instead of reading garbage.
        m_SkyVisBinsValid = false;
    }

    uint32_t cur = 0;
    for (uint32_t it = 0; it < kBakeIterations; ++it)
    {
        BakedGIBakeParams p = {};
        p.gridMinX = m_GridMin.x; p.gridMinY = m_GridMin.y; p.gridMinZ = m_GridMin.z;
        p.spacing  = m_Spacing;
        p.dimX = m_DimX; p.dimY = m_DimY; p.dimZ = m_DimZ;
        p.probeCount = m_ProbeCount;
        p.responseUAVIdx    = (uint32_t)m_Response[cur].uavIndex;
        p.responsePrevSRVIdx = (uint32_t)m_Response[1 - cur].srvIndex;
        p.metaUAVIdx         = (uint32_t)m_Meta.uavIndex;
        p.iteration          = it;
        p.visSRVIdx          = (uint32_t)m_Visibility.srvIndex;
        p.isSunPass          = 0u; // 16-direction sky transport
        // The binned table must not move, ever. It is the Probe method's data and
        // the reference the sun table is compared against, so this pass keeps the
        // shipped seed even when the caller pairs the sun with a bin.
        p.seedDir            = kSunSeedOwnDir;
        p.probeOffsetSRVIdx  = GetProbeOffsetSRVIndex();
        p.singleProbeIndex   = kSingleProbeNone; // whole grid

        // Each batch overwrites or updates the running mean in the same output
        // record. The other ping-pong buffer remains the feedback source.
        for (uint32_t batch = 0; batch < kBakeGatherBatches; ++batch)
        {
            p.batchIndex = batch;
            cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIBakeParams) / 4, &p, 0);
            cmdList->SetPipelineState(m_BakePSO.Get());
            cmdList->Dispatch((m_ProbeCount + 7) / 8, kDirections / 8, 1);

            D3D12_RESOURCE_BARRIER barrier = CD3DX12_RESOURCE_BARRIER::UAV(m_Response[cur].resource.Get());
            cmdList->ResourceBarrier(1, &barrier);

            // ---- Sun: one response for EACH hour state, toward that state's direction.
            // isSunPass redirects the delta direction, table and record stride.
            // The feedback operator and the batch sequence stay unchanged.
            //
            // seedDir = st, NOT the own-direction default: each state gets an
            // independent batch sequence. The hour fold then averages independent
            // errors instead of inheriting one correlated draw.
            if (m_SunResponse[0].resource)
            {
                for (uint32_t st = 0; st < kSunStates; ++st)
                {
                    BakedGIBakeParams sp = p;
                    sp.isSunPass          = 1u;
                    sp.sunState           = st;
                    const DirectX::XMFLOAT3 d = SunDirectionAtHourCPU(st);
                    sp.sunDirX            = d.x;
                    sp.sunDirY            = d.y;
                    sp.sunDirZ            = d.z;
                    sp.responseUAVIdx     = (uint32_t)m_SunResponse[cur].uavIndex;
                    sp.responsePrevSRVIdx = (uint32_t)m_SunResponse[1 - cur].srvIndex;
                    sp.seedDir            = st;

                    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIBakeParams) / 4, &sp, 0);
                    cmdList->SetPipelineState(m_BakePSO.Get());
                    cmdList->Dispatch((m_ProbeCount + 7) / 8, 1, 1);
                }

                // Order this batch before the next running-mean read or feedback read.
                D3D12_RESOURCE_BARRIER sunBarrier =
                    CD3DX12_RESOURCE_BARRIER::UAV(m_SunResponse[cur].resource.Get());
                cmdList->ResourceBarrier(1, &sunBarrier);
            }
        }

        // Snapshot this term's table for the debug view. The LAST term needs no
        // copy: it is m_Response[m_FinalResponse] once the loop ends, so
        // snapshot[kBakeIterations - 1] is deliberately absent.
        if (iterCapture && it + 1u < kBakeIterations)
            SnapshotResponseTable(cmdList, cur, it);

        m_FinalResponse = cur;
        cur = 1 - cur;
    }

    m_Valid = true;

    // The sun table ping-pongs on the same schedule as the binned one, so the
    // final sun record sits in the same index the final response does.
    m_SunResponseValid = (m_SunResponse[0].resource != nullptr);
    m_FinalSunResponse = m_FinalResponse;

    // --- Per-term response balls (debug view 8: the Efb contribution) ---
    // One fold for each term. The view differences ball[k] and ball[0]; by the
    // bake's own identity R^k = R^0 + G(Efb_k) that difference IS the series-
    // feedback contribution of term k. Uses the bindings already on this list
    // (descriptor heap, root signature, b0, b2) — only the PSO and the b2 block
    // change, the same way the visibility bake rides the transport dispatches.
    if (iterCapture && m_IterFoldPSO)
    {
        // The snapshots were written by CopyBufferRegion, so they are COPY_DEST;
        // the fold reads them as an SRV. The final table needs no transition here
        // because the transport iterations already read their tables the same
        // way (a UAV barrier, no state change).
        for (uint32_t s = 0; s < kIterSnapshotCount; ++s)
            m_ResponseIter[s].Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        for (uint32_t t = 0; t < kBakeIterations; ++t)
        {
            BakedGIIterFoldParams fp = {};
            fp.probeCount  = m_ProbeCount;
            fp.tableSRVIdx = (t + 1u < kBakeIterations)
                           ? (uint32_t)m_ResponseIter[t].srvIndex
                           : (uint32_t)m_Response[m_FinalResponse].srvIndex;
            fp.ballUAVIdx  = (uint32_t)m_EfbBall[t].uavIndex;

            cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIIterFoldParams) / 4, &fp, 0);
            cmdList->SetPipelineState(m_IterFoldPSO.Get());
            cmdList->Dispatch((m_ProbeCount + 63u) / 64u, 1, 1);
        }

        // One barrier for all three outputs: the debug view transitions them for
        // read anyway, but the bake must not end with unordered writes.
        D3D12_RESOURCE_BARRIER ballBarriers[kBakeIterations];
        for (uint32_t t = 0; t < kBakeIterations; ++t)
            ballBarriers[t] = CD3DX12_RESOURCE_BARRIER::UAV(m_EfbBall[t].resource.Get());
        cmdList->ResourceBarrier(kBakeIterations, ballBarriers);

        m_EfbBallsValid = true;
    }

    // Dilation was removed (2026-11-06): dead probes' cells rarely enter a
    // receiver's trilinear cage, so donor-filled data was never fetched.

    // ---- Per-bin sky visibility: leave the read state ONCE, on the bake list ----
    //
    // The visibility dispatch wrote the bins as a UAV and its barrier is
    // recorded above, so this transition is ordered after that write and after
    // every later UAV barrier of the bake. The runtime FETCH reads the bins
    // from the PIXEL stage, so they need the combined read state — both flags,
    // because a pixel-stage SRV read and any future compute reader are covered
    // by one transition.
    //
    // A re-bake calls CreateProbeBuffers, which replaces the resource and sets
    // its tracked state to UNORDERED_ACCESS again, so no stale state survives
    // a bake. The buffer is transitioned only when a dispatch actually filled
    // it: without the visibility PSO the bytes are undefined and nothing
    // reads them.
    if (m_SkyVisBinsValid)
        m_SkyVisBins.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                          | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    std::cout << "[BakedGI] Bake recorded (" << m_ProbeCount << " probes, "
              << "visibility: 16x16 depth moments x" << kVisStride << " texels/probe, "
              << (m_EfbBallsValid ? "per-term response balls captured"
                                  : "no per-term capture")
              << ")" << std::endl;
    return true;
}

bool BakedGI::RecordPartialRebake(ID3D12GraphicsCommandList* cmdList,
                                  ID3D12RootSignature* rootSignature,
                                  D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                                  D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                                  uint32_t probeIndex)
{
    if (!cmdList || !rootSignature || !m_Valid || !m_BakePSO || !m_VisBakePSO)
        return false;
    if (!m_SkyVisBinsValid || !m_SkyVisBins.resource || !m_Visibility.resource || !m_Meta.resource)
        return false;
    if (probeIndex >= m_ProbeCount)
        return false;

    // Offsets must be in shader-read state before the first dispatch.
    // The upload no-ops when nothing changed.
    RecordProbeOffsetUpload(cmdList);

    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);

    // The bins were left in a pixel-read state by the full bake. This dispatch
    // writes the named probe only, then returns the buffer to that state.
    m_SkyVisBins.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    BakedGIVisParams vp = {};
    vp.gridMinX = m_GridMin.x; vp.gridMinY = m_GridMin.y; vp.gridMinZ = m_GridMin.z;
    vp.spacing  = m_Spacing;
    vp.dimX = m_DimX; vp.dimY = m_DimY; vp.dimZ = m_DimZ;
    vp.probeCount = m_ProbeCount;
    vp.visUAVIdx  = (uint32_t)m_Visibility.uavIndex;
    vp.metaUAVIdx = (uint32_t)m_Meta.uavIndex;
    vp.skyVisBinsUAVIdx = (uint32_t)m_SkyVisBins.uavIndex;
    vp.probeOffsetSRVIdx = GetProbeOffsetSRVIndex();
    vp.singleProbeIndex  = probeIndex;

    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIVisParams) / 4, &vp, 0);
    cmdList->SetPipelineState(m_VisBakePSO.Get());
    cmdList->Dispatch(1, 1, 1);

    D3D12_RESOURCE_BARRIER visBarriers[3] = {
        CD3DX12_RESOURCE_BARRIER::UAV(m_Visibility.resource.Get()),
        CD3DX12_RESOURCE_BARRIER::UAV(m_Meta.resource.Get()),
        CD3DX12_RESOURCE_BARRIER::UAV(m_SkyVisBins.resource.Get()),
    };
    cmdList->ResourceBarrier(3, visBarriers);
    m_SkyVisBins.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                      | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    // Start in the buffer the runtime is reading. An odd iteration count puts
    // the converged term back into that same buffer. Every other probe is not
    // written, so its converged records stay valid feedback.
    uint32_t cur = m_FinalResponse;
    for (uint32_t it = 0; it < kBakeIterations; ++it)
    {
        BakedGIBakeParams p = {};
        p.gridMinX = m_GridMin.x; p.gridMinY = m_GridMin.y; p.gridMinZ = m_GridMin.z;
        p.spacing  = m_Spacing;
        p.dimX = m_DimX; p.dimY = m_DimY; p.dimZ = m_DimZ;
        p.probeCount = m_ProbeCount;
        p.responseUAVIdx     = (uint32_t)m_Response[cur].uavIndex;
        p.responsePrevSRVIdx = (uint32_t)m_Response[1 - cur].srvIndex;
        p.metaUAVIdx         = (uint32_t)m_Meta.uavIndex;
        p.iteration          = it;
        p.visSRVIdx          = (uint32_t)m_Visibility.srvIndex;
        p.isSunPass          = 0u;
        p.seedDir            = kSunSeedOwnDir;
        p.probeOffsetSRVIdx  = GetProbeOffsetSRVIndex();
        p.singleProbeIndex   = probeIndex;

        for (uint32_t batch = 0; batch < kBakeGatherBatches; ++batch)
        {
            p.batchIndex = batch;
            cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIBakeParams) / 4, &p, 0);
            cmdList->SetPipelineState(m_BakePSO.Get());
            cmdList->Dispatch(1, kDirections / 8, 1);

            D3D12_RESOURCE_BARRIER barrier = CD3DX12_RESOURCE_BARRIER::UAV(m_Response[cur].resource.Get());
            cmdList->ResourceBarrier(1, &barrier);

            if (m_SunResponse[0].resource)
            {
                for (uint32_t st = 0; st < kSunStates; ++st)
                {
                    BakedGIBakeParams sp = p;
                    sp.isSunPass          = 1u;
                    sp.sunState           = st;
                    const DirectX::XMFLOAT3 d = SunDirectionAtHourCPU(st);
                    sp.sunDirX            = d.x;
                    sp.sunDirY            = d.y;
                    sp.sunDirZ            = d.z;
                    sp.responseUAVIdx     = (uint32_t)m_SunResponse[cur].uavIndex;
                    sp.responsePrevSRVIdx = (uint32_t)m_SunResponse[1 - cur].srvIndex;
                    sp.seedDir            = st;

                    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIBakeParams) / 4, &sp, 0);
                    cmdList->SetPipelineState(m_BakePSO.Get());
                    cmdList->Dispatch(1, 1, 1);
                }

                D3D12_RESOURCE_BARRIER sunBarrier =
                    CD3DX12_RESOURCE_BARRIER::UAV(m_SunResponse[cur].resource.Get());
                cmdList->ResourceBarrier(1, &sunBarrier);
            }
        }

        m_FinalResponse = cur;
        cur = 1u - cur;
    }

    m_FinalSunResponse = m_FinalResponse;
    std::cout << "[BakedGI] Partial bake recorded (probe " << probeIndex
              << ", " << kBakeIterations
              << " iterations, other probes frozen)" << std::endl;
    return true;
}

bool BakedGI::RecordMetaReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList)
{
    if (!m_Valid || !device || !cmdList || !m_Meta.resource)
        return false;

    const UINT64 byteSize = (uint64_t)m_ProbeCount * sizeof(uint32_t);
    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(byteSize);
    if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&m_MetaReadback))))
    {
        std::cerr << "[BakedGI] Failed to create the meta readback buffer" << std::endl;
        return false;
    }
    GraphicsHelper::SetObjectName(m_MetaReadback.Get(), "RB_BakedGIMeta");

    // Appended to the bake list: meta (UAV after the dispatches) -> readback.
    // Round-trips back to UAV so the runtime update pass — which reads the
    // meta SRV without transitions — is unaffected.
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_MetaReadback.Get(), 0, m_Meta.resource.Get(), 0, byteSize);
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

void BakedGI::LogBakeStats() const
{
    if (!m_Valid || !m_MetaReadback)
        return;

    uint32_t* meta = nullptr;
    if (FAILED(m_MetaReadback->Map(0, nullptr, reinterpret_cast<void**>(&meta))))
    {
        std::cerr << "[BakedGI] Failed to map the meta readback buffer" << std::endl;
        return;
    }

    uint32_t validCount = 0, deadBackface = 0;
    for (uint32_t i = 0; i < m_ProbeCount; ++i)
    {
        const uint32_t m = meta[i];
        const bool v = (m & 0x1u) != 0; // BAKED_GI_META_VALID
        validCount   += v ? 1u : 0u;
        deadBackface += (m & 0x4u) ? 1u : 0u; // BAKED_GI_META_DEAD_BACKFACE
    }
    m_MetaReadback->Unmap(0, nullptr);

    const float pct = 100.0f * (float)validCount / (float)m_ProbeCount;
    std::cout << "[BakedGI] Probe coverage: " << validCount << "/" << m_ProbeCount
              << " valid (" << pct << "%) — " << deadBackface
              << " dead by >= 25% backfaces" << std::endl;
}

// -----------------------------------------------------------------------------
// Photon map — first-bounce sun deposits. Debug only, on demand. The transport
// bake never reads these buffers; the "Photon Map" view and LogPhotonStats do.
// -----------------------------------------------------------------------------

bool BakedGI::RecordPhotonEmit(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                               ID3D12RootSignature* rootSignature, Model* model,
                               D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                               D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                               D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                               D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                               D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                               D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                               uint32_t sunState, uint32_t raysPerAxis)
{
    if (!device || !cmdList || !rootSignature || !model || !m_PhotonEmitPSO)
    {
        std::cerr << "[BakedGI] Photon emit rejected: device, list, signature, model or PSO missing"
                  << std::endl;
        return false; // nothing was touched: the resident map, if any, stands
    }
    // The deposit grid keys on the probe grid, so a resident bake is a
    // prerequisite: without one there is no grid to hash into.
    if (!m_Valid)
    {
        std::cerr << "[BakedGI] Photon emit needs a valid probe bake first" << std::endl;
        return false; // nothing was touched: the resident map, if any, stands
    }
    if (sunState >= kSunStates)
    {
        std::cerr << "[BakedGI] Photon emit rejected: sun state " << sunState
                  << " out of range" << std::endl;
        return false; // nothing was touched: the resident map, if any, stands
    }
    const uint32_t rays = std::clamp(raysPerAxis, 16u, 4096u);
    const uint64_t rayTotal = (uint64_t)rays * rays;

    // --- VOID FIRST, PUBLISH LAST (defect 2) ---
    //
    // The buffers below are recreated on EVERY press. A failure after this
    // point leaves a recreated — therefore EMPTY — deposit buffer under the
    // previous generation's numbers, which is exactly the captured defect
    // (67,197 published instances over an all-zero buffer). Void the
    // published state before the first creation, and re-publish only on the
    // success path at the end. A failed press means NO map: the view declines
    // to draw, the panel reports none. The returns above this block are
    // different: they touch nothing, so the resident map stands.
    m_PhotonValid    = false;
    m_PhotonIdxValid = false;
    m_PhotonTotal    = 0;
    m_PhotonDropped  = 0;
    m_PhotonCells    = 0;

    // --- Buffers: deposits + append counters. The caller synced the GPU, and
    // CreateStructuredBuffer reuses the existing descriptor slots (the
    // ray-debug dump's property, so repeated emits leak nothing). ---
    const uint64_t photonElems = (uint64_t)m_ProbeCount * kPhotonCap * kPhotonF4;
    if (!CreateStructuredBuffer(m_Photons, sizeof(float) * 4, photonElems,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIPhotons") ||
        !CreateStructuredBuffer(m_PhotonCounts, sizeof(uint32_t), (uint64_t)m_ProbeCount + 1u,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIPhotonCounts"))
    {
        std::cerr << "[BakedGI] Failed to create the photon buffers" << std::endl;
        return false;
    }

    // The counter clear below needs a UAV descriptor in the CPU-ONLY heap.
    // CreateStructuredBuffer allocates only the shader-visible one: its
    // cpuUavIndex path lives in CreateBuffer's createUAV branch, which no
    // structured buffer takes, so m_PhotonCounts.cpuUavIndex is otherwise -1
    // and ClearUnorderedAccessViewUint would dereference a wild CPU handle
    // (access violation, found at runtime). Create the descriptor here,
    // mirroring the shader-visible view exactly.
    if (m_PhotonCounts.cpuUavIndex < 0)
        m_PhotonCounts.cpuUavIndex = (int)GraphicsHelper::AllocateCpuUAV();
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC cpuUavDesc = {};
        cpuUavDesc.Format = DXGI_FORMAT_UNKNOWN;
        cpuUavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        cpuUavDesc.Buffer.FirstElement = 0;
        cpuUavDesc.Buffer.NumElements = m_ProbeCount + 1u;
        cpuUavDesc.Buffer.StructureByteStride = sizeof(uint32_t);
        device->CreateUnorderedAccessView(
            m_PhotonCounts.resource.Get(), nullptr, &cpuUavDesc,
            GraphicsHelper::GetCpuUAVHandle((UINT)m_PhotonCounts.cpuUavIndex));
    }

    // --- Emission quad: the scene's projection perpendicular to the sun,
    // placed outside the scene on the sun side. The CPU builds it, so the
    // shader only interpolates (the CPU-is-the-authority rule). The AABB
    // support function gives the projected half-extents without a corner
    // loop: the box spans ±(sum |e_i * axis_i|) along each quad axis. ---
    using namespace DirectX;
    const XMFLOAT3 sunDir = SunDirectionAtHourCPU(sunState);
    const XMFLOAT3 bc = model->GetSceneWorldBounds().Center;
    const XMFLOAT3 be = model->GetSceneWorldBounds().Extents;

    const XMVECTOR s = XMLoadFloat3(&sunDir);
    XMVECTOR right = XMVector3Cross(XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f), s);
    if (XMVectorGetX(XMVector3LengthSq(right)) < 1e-6f)
        right = XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f); // vertical sun: any perpendicular axis
    right = XMVector3Normalize(right);
    const XMVECTOR up = XMVector3Normalize(XMVector3Cross(s, right));

    XMFLOAT3 r3, u3;
    XMStoreFloat3(&r3, right);
    XMStoreFloat3(&u3, up);
    const float halfR = std::abs(be.x * r3.x) + std::abs(be.y * r3.y) + std::abs(be.z * r3.z);
    const float halfU = std::abs(be.x * u3.x) + std::abs(be.y * u3.y) + std::abs(be.z * u3.z);
    const float radius = std::sqrt(be.x * be.x + be.y * be.y + be.z * be.z);
    const float dist = radius + 1.0f; // quad clearance on the sun side

    const float quadW = 2.0f * halfR;
    const float quadH = 2.0f * halfU;
    const float quadArea = quadW * quadH;
    XMFLOAT3 qo, qr, qu;
    XMStoreFloat3(&qo, XMLoadFloat3(&bc) + s * dist - right * halfR - up * halfU);
    XMStoreFloat3(&qr, right * quadW);
    XMStoreFloat3(&qu, up * quadH);

    BakedGIPhotonEmitParams p = {};
    p.gridMinX = m_GridMin.x; p.gridMinY = m_GridMin.y; p.gridMinZ = m_GridMin.z;
    p.spacing  = m_Spacing;
    p.dimX = m_DimX; p.dimY = m_DimY; p.dimZ = m_DimZ;
    p.probeCount = m_ProbeCount;
    p.sunDirX = sunDir.x; p.sunDirY = sunDir.y; p.sunDirZ = sunDir.z;
    p.sunState = sunState;
    p.quadOriginX = qo.x; p.quadOriginY = qo.y; p.quadOriginZ = qo.z;
    p.quadRightX = qr.x;  p.quadRightY = qr.y;  p.quadRightZ = qr.z;
    p.quadUpX = qu.x;     p.quadUpY = qu.y;     p.quadUpZ = qu.z;
    p.raysX = rays; p.raysY = rays;
    p.photonUAVIdx = (uint32_t)m_Photons.uavIndex;
    p.countUAVIdx = (uint32_t)m_PhotonCounts.uavIndex;
    p.photonCap = kPhotonCap;
    // From the quad, through the whole scene, with slack: dist + 2*radius is
    // the geometric worst case and this is comfortably above it.
    p.rayTMax = 2.0f * (radius + dist);

    // Root bindings: the bake list's own set (CBV b0 + material/draw-node/
    // TLAS/index/vertex SRVs), so the shader's CommonTracing includes resolve.
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);

    // Counters to zero before the dispatch, including the out-of-grid slot
    // (the GPUCulling counter-clear pattern).
    const UINT zeroes[4] = { 0, 0, 0, 0 };
    cmdList->ClearUnorderedAccessViewUint(
        GraphicsHelper::GetSRVGPUHandle((UINT)m_PhotonCounts.uavIndex),
        GraphicsHelper::GetCpuUAVHandle((UINT)m_PhotonCounts.cpuUavIndex),
        m_PhotonCounts.resource.Get(), zeroes, 0, nullptr);

    cmdList->SetComputeRoot32BitConstants(12, sizeof(p) / 4, &p, 0);
    cmdList->SetPipelineState(m_PhotonEmitPSO.Get());
    cmdList->Dispatch((uint32_t)((rayTotal + 63) / 64), 1, 1);

    D3D12_RESOURCE_BARRIER photonBarriers[2] = {
        CD3DX12_RESOURCE_BARRIER::UAV(m_Photons.resource.Get()),
        CD3DX12_RESOURCE_BARRIER::UAV(m_PhotonCounts.resource.Get()),
    };
    cmdList->ResourceBarrier(2, photonBarriers);

    // Count readback rides the same list (the meta-readback pattern), so
    // LogPhotonStats can map it right after the caller's wait.
    const UINT64 countBytes = ((uint64_t)m_ProbeCount + 1u) * sizeof(uint32_t);
    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = CD3DX12_RESOURCE_DESC::Buffer(countBytes);
    if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &rd,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&m_PhotonCountReadback))))
    {
        std::cerr << "[BakedGI] Failed to create the photon count readback" << std::endl;
        return false;
    }
    GraphicsHelper::SetObjectName(m_PhotonCountReadback.Get(), "RB_BakedGIPhotonCounts");
    m_PhotonCounts.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_PhotonCountReadback.Get(), 0, m_PhotonCounts.resource.Get(), 0, countBytes);
    m_PhotonCounts.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // PUBLISH (the second half of void-first/publish-last). The getters'
    // numbers describe the RESIDENT map. Total stays 0 until LogPhotonStats
    // maps the readback, so the view draws nothing before that — correct,
    // because the counts are not known yet. The index list is voided for the
    // same reason: the new deposits have no list until the readout builds
    // one, and a stale list would index the new buffer with the old
    // generation's slots.
    m_PhotonValid = true;
    m_PhotonSunState = sunState;
    m_PhotonFluxScale = (float)rayTotal / quadArea;
    m_PhotonTotal = 0;
    m_PhotonDropped = 0;
    m_PhotonCells = 0;
    m_PhotonIdxValid = false;

    const float hour = kSunStateHour0 + kSunStateStepHours * (float)sunState;
    std::cout << "[BakedGI] Photon emit recorded: state " << sunState << " (hour "
              << hour << ", to-sun " << sunDir.x << ", " << sunDir.y << ", " << sunDir.z
              << "), " << rays << "x" << rays << " = " << rayTotal << " rays, quad "
              << quadW << "x" << quadH << " m, cap " << kPhotonCap << "/cell, deposits "
              << (photonElems * 16ull / (1024ull * 1024ull)) << " MB" << std::endl;
    return true;
}

void BakedGI::LogPhotonStats(ID3D12Device* device)
{
    m_PhotonTotal = 0;
    m_PhotonDropped = 0;
    m_PhotonCells = 0;
    m_PhotonIdxValid = false;
    if (!m_PhotonValid || !m_PhotonCountReadback)
    {
        // No valid map: the normal post-re-bake state, nothing to report. A
        // valid map with no readback cannot be counted, and a silent zero
        // would read as "the map is empty" — say so instead. Unreachable in
        // the current flow (the emit that published the map made the
        // readback), kept for the invariant, not for expectation.
        if (m_PhotonValid)
            std::cerr << "[BakedGI] Photon stats skipped: no count readback for the resident map"
                      << std::endl;
        return;
    }

    uint32_t* counts = nullptr;
    if (FAILED(m_PhotonCountReadback->Map(0, nullptr, reinterpret_cast<void**>(&counts))))
    {
        // The map EXISTS (m_PhotonValid stays true) but its count is unknown,
        // so the published totals stay 0 and the index list stays void: the
        // view stays dark rather than drawing a wrong generation. A re-press
        // of "Bake Photon Map" is the recovery.
        std::cerr << "[BakedGI] Failed to map the photon count readback — totals stay 0"
                     " and the view stays dark until a new bake" << std::endl;
        return;
    }

    uint32_t saturated = 0;
    for (uint32_t i = 0; i < m_ProbeCount; ++i)
    {
        const uint32_t c = counts[i];
        const uint32_t stored = std::min(c, kPhotonCap);
        m_PhotonTotal  += stored;
        m_PhotonDropped += c - stored;
        m_PhotonCells  += (c > 0u) ? 1u : 0u;
        saturated      += (c >= kPhotonCap) ? 1u : 0u;
    }
    const uint32_t outOfGrid = counts[m_ProbeCount];
    m_PhotonDropped += outOfGrid;

    // --- The view's index list: instance -> STORED deposit record ---
    //
    // The deposits are SPARSE (record slot = cell * cap + slot), so a dense
    // instance * kPhotonF4 walk reads only the first cells of the grid: a draw
    // of `total` instances covers cells 0 to total/cap - 1, and no cell past
    // them can draw (capture-proven: 67,197 instances, cells 0..1,049 of
    // 11,616). The list below enumerates every stored deposit in cell order —
    // one entry for each, so the list length IS m_PhotonTotal — and the view
    // reads record idx[instance]. Built HERE because the counts are mapped
    // here; the entries come from the same readout the stats above came from,
    // so the list can never disagree with the totals.
    //
    // UPLOAD heap with a persistent Map (the SB_RtxdiNeighborOffsets pattern,
    // PathTracing.cpp): written ONCE per bake on a synced GPU — the caller
    // executed and waited before this call — and read by every later frame's
    // view, so a copy queue or a default-heap staging hop buys nothing.
    // GENERIC_READ is already a valid shader-read state, so the list needs no
    // transition in TransitionPhotonForRead. Worst case at the probe cap:
    // 131072 * 64 * 4 B = 33.5 MB, debug-only. Sponza scale is about 270 KB.
    std::vector<uint32_t> indices;
    if (m_PhotonTotal > 0u)
    {
        indices.reserve(m_PhotonTotal);
        for (uint32_t i = 0; i < m_ProbeCount; ++i)
        {
            const uint32_t stored = std::min(counts[i], kPhotonCap);
            const uint32_t cellBase = i * kPhotonCap;
            for (uint32_t slot = 0; slot < stored; ++slot)
                indices.push_back(cellBase + slot);
        }
    }
    m_PhotonCountReadback->Unmap(0, nullptr);

    if (!indices.empty())
    {
        if (!device ||
            !CreateStructuredBuffer(m_PhotonIndices, sizeof(uint32_t), indices.size(),
                                    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
                                    "SB_BakedGIPhotonIndices"))
        {
            std::cerr << "[BakedGI] Failed to create the photon index list" << std::endl;
            return; // m_PhotonIdxValid stays false: the view declines to draw
        }
        // CreateStructuredBuffer keeps the upload heap persistently mapped
        // (CreateBuffer maps on HEAP_TYPE_UPLOAD), so one memcpy publishes the
        // list to every later frame.
        memcpy(m_PhotonIndices.cpuPtr, indices.data(), indices.size() * sizeof(uint32_t));
        m_PhotonIdxValid = true;
    }
    // A zero-deposit bake leaves no buffer at all: m_PhotonTotal is 0, so the
    // view draws no instance and never reads the (sentinel) index.

    const float hour = kSunStateHour0 + kSunStateStepHours * (float)m_PhotonSunState;
    const float cellPct = 100.0f * (float)m_PhotonCells / (float)m_ProbeCount;
    std::cout << "[BakedGI] Photon map (state " << m_PhotonSunState << ", hour " << hour
              << "): " << m_PhotonTotal << " deposits in " << m_PhotonCells << "/"
              << m_ProbeCount << " cells (" << cellPct << "%), " << saturated
              << " cells at cap, " << m_PhotonDropped << " dropped ("
              << outOfGrid << " outside the grid)" << std::endl;
}

void BakedGI::TransitionPhotonForRead(ID3D12GraphicsCommandList* cmdList)
{
    // The index list is NOT transitioned: it lives on an UPLOAD heap in
    // GENERIC_READ, which is already a shader-read state, so no barrier ever
    // applies to it. Only the default-heap deposit buffer needs the move.
    if (m_Photons.resource)
        m_Photons.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

// -----------------------------------------------------------------------------
// Ray-debug tool — debug only, on demand
// -----------------------------------------------------------------------------

namespace
{

// The shader's luminance weights (CommonTracing.hlsl Luminance). Kept local so
// this debug path shares no symbol with the renderer.
inline float RayDebugLuminance(float r, float g, float b)
{
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// One float4 of the response table for a direction and an SH term.
// The stride is BakedGI::kResponseFloat4s (9). It is NOT a literal: the record
// lost its tenth float4 when the cone visibility left slot 9, and a stale 10
// here would read every direction one float4 past where it belongs.
inline const float* RayDebugTable(const uint8_t* base, uint32_t dir, uint32_t lm)
{
    return reinterpret_cast<const float*>(base)
         + ((size_t)dir * BakedGI::kResponseFloat4s + lm) * 4u;
}

// The float offset of one record field. A record is indexed in float4s
// (BakedGI::kRayRecF4*, which mirrors the shader layout) and this readback walks
// floats, so this is the ONE place that converts.
inline const float* RayDebugField(const float* rec, uint32_t f4)
{
    return rec + (size_t)f4 * 4u;
}

// The record `r` of record group `dir`, inside the mapped readback. ONE place
// multiplies by the stride, so a stride change reaches one line.
inline const float* RayDebugRecord(const uint8_t* mapped, uint32_t dir, uint32_t r)
{
    return reinterpret_cast<const float*>(mapped)
         + ((size_t)dir * BakedGI::kDebugGatherRays + r) * BakedGI::kRayRecordF4 * 4u;
}

// rec3.w packs TWO values into one float: status + 4 * sourceRayIndex.
// BakedGI_RayDebug.hlsl owns the encode. Status has three values (0 = sky miss,
// 1 = backface reject, 2 = shaded), so a reader decodes instead of comparing.
//
// Exactness: fp32 represents every integer up to 2^24, and the largest packed
// value is 2 + 4 * 255 = 1022, so std::fmod is exact and the round trip loses
// nothing. Read rec3.w directly and you get the packed value, not the status.
inline float RayDebugStatus(const float* rec)
{
    return std::fmod(RayDebugField(rec, BakedGI::kRayRecF4Efb)[3], 4.0f);
}

inline uint32_t RayDebugSourceRay(const float* rec)
{
    return static_cast<uint32_t>(
        std::lround((RayDebugField(rec, BakedGI::kRayRecF4Efb)[3] - RayDebugStatus(rec)) * 0.25f));
}

} // namespace

bool BakedGI::RecordRayDebug(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                             ID3D12RootSignature* rootSignature,
                             D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                             uint32_t probeIndex,
                             RayDebugSource source,
                             uint32_t skyDirection,
                             uint32_t sunState)
{
    if (!device || !cmdList || !rootSignature || !m_RayDebugPSO)
        return false;
    if (!m_Valid || m_ProbeCount == 0)
        return false;

    // The mirror check runs here, on the one path that prints a direction. It is
    // two sin/cos calls for each dump, and it turns a formula drift into a failed
    // dump instead of a direction in the log that the shader never traced.
    const bool mirrorOk = VerifyDeltaDirectionMirror();
    assert(mirrorOk);
    (void)mirrorOk;

    // Clamp into the grid: a stale UI value must not read outside the table.
    if (probeIndex >= m_ProbeCount)
        probeIndex = m_ProbeCount - 1u;
    m_RayDebugProbe = probeIndex;
    // Clamp the bin. A stale value must not select a bin that does not exist, and
    // it is the DISPLAYED bin after the dump, so it also clamps what the panel may
    // show next.
    if (skyDirection >= kDirections)
        skyDirection = kDirections - 1u;
    // Record what THIS dump replays, before any early return below, so the labels
    // name the source the buffer will hold. A dump never changes the caller's
    // selection: the source is an argument, so it can only be echoed here.
    //
    // For a SKY dump the bin is the DISPLAYED bin, not the set of bins traced: the
    // dispatch below records all kDirections of them, so the request only decides
    // which one is on screen when the dump finishes.
    m_RayDebugSource       = source;
    m_RayDebugSkyDirection = (source == RayDebugSource::Sky) ? skyDirection : kRayDebugNoDir;
    // Clear the verdict for this dump. A skipped assignment then yields no
    // verdict, whatever the index value is. The pairing check alone cannot catch
    // a re-bake that flips the verdict at the SAME index.
    m_RayDebugValidProbe = UINT32_MAX;

    // The dump's feedback-ray pool describes the OLD records. Clear it here, not in the
    // readout: a dump whose readout never runs — no readback, or a failed Map —
    // must leave an EMPTY pool, so a later readout cannot offer a ray index that belongs
    // to a buffer that is not resident.
    for (auto& list : m_RayCandidates)
        list.clear();
    m_RayCandidateDirs = 0u;

    // The caller synced the GPU before recording, so releasing the previous
    // readback here is safe (the meta-readback pattern). m_RayDebugBuf is NOT
    // cleared: CreateStructuredBuffer reuses the existing srvIndex/uavIndex, so
    // a repeated dump does not leak descriptor slots (the heap has no free).
    m_RayDebugReadback.Reset();

    // --- GPU output: records, then the re-accumulated table (one UAV). ---
    // CreateStructuredBuffer allocates the SRV and UAV role descriptors, so the
    // shader reads the UAV through ResourceDescriptorHeap[m_RayDebugBuf.uavIndex].
    if (!CreateStructuredBuffer(m_RayDebugBuf, 16u, kRayDebugBufF4s,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                "SB_BakedGIRayDebug"))
    {
        std::cerr << "[BakedGI] Failed to create the ray-debug buffer" << std::endl;
        return false;
    }

    // --- CPU readback: debug buffer | stored table. ---
    {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(kRayDebugReadbackBytes);
        if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&m_RayDebugReadback))))
        {
            std::cerr << "[BakedGI] Failed to create the ray-debug readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(m_RayDebugReadback.Get(), "RB_BakedGIRayDebug");
    }

    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);

    BakedGIRayDebugParams p = {};
    p.gridMinX = m_GridMin.x; p.gridMinY = m_GridMin.y; p.gridMinZ = m_GridMin.z;
    p.spacing  = m_Spacing;
    p.dimX = m_DimX; p.dimY = m_DimY; p.dimZ = m_DimZ;
    p.probeIndex         = m_RayDebugProbe;
    p.rayRecUAVIdx       = (uint32_t)m_RayDebugBuf.uavIndex;
    // The final iteration (kBakeIterations - 1 = 2) reads the previous
    // iteration's table for its feedback term. With the 3-iteration odd
    // ping-pong, that buffer is 1 - m_FinalResponse. This is the SKY feedback
    // source, and the sky replay keeps it: the sky transport ping-pongs on the same
    // schedule as the sun series.
    p.responsePrevSRVIdx = (uint32_t)m_Response[1 - m_FinalResponse].srvIndex;
    p.visSRVIdx          = (uint32_t)m_Visibility.srvIndex;

    // The one field that selects the table, the stride, the record index, the delta
    // direction and the seed TOGETHER. The shader reads anything that is not 1 as
    // SUN, so the zero-initialised struct would already mean SUN; the assignment is
    // explicit so a reader sees the source travel. There is no sky-bin field: a SKY
    // dispatch takes the bin from each group's own index, which is what lets ONE
    // dispatch fill all 16 groups.
    p.source       = (uint32_t)m_RayDebugSource;
    p.probeOffsetSRVIdx = GetProbeOffsetSRVIndex();

    // SUN: replay ONE sun hour state. Its feedback AND its stored record both come
    // from the sun table (stride kSunStates, indexed by sunState), which is what the
    // bake's sun pass wrote. Everything below is the shipped path, unchanged.
    if (sunState >= kSunStates)
        sunState = kSunStates - 1u;
    m_RayDebugSunState = sunState;
    p.sunState = m_RayDebugSunState;

    if (m_RayDebugSource == RayDebugSource::Sky)
    {
        // SKY: the bake's sky transport, for EVERY fibonacci bin in one dispatch.
        // Each group d traces bin d, so the seed must be d as well — the bake seeds
        // bin j from j. The own-direction sentinel is exactly that request, and it
        // is the only value that can be shared by 16 groups: a fixed bin here would
        // seed all of them from one index and 15 would report MISMATCH.
        // The feedback table stays the sky table set above (stride kDirections,
        // indexed by the group index in the shader). sunDir stays zero: the SKY
        // branch of the shader never reads it.
        p.seedDir = kSunSeedOwnDir;
    }
    else
    {
        // The seed, resolved exactly as the bake resolves it. The bake seeds each
        // hour state from its own index, so the replay must carry that same state
        // index. Under the binned fallback it is fixed to kSunSeedOwnDir, because
        // that is what the binned bake always uses — passing a bin here would
        // compare this replay against a table baked from `dir`.
        p.seedDir = m_SunResponseValid ? m_RayDebugSunState : kSunSeedOwnDir;
        if (m_SunResponseValid)
        {
            // The state's own direction, from the one formula. Derived, never
            // passed in: a caller-supplied direction could describe another hour
            // and the self-check would then report a MISMATCH with no visible
            // cause.
            const DirectX::XMFLOAT3 d = SunDirectionAtHourCPU(m_RayDebugSunState);
            p.sunDirX = d.x;
            p.sunDirY = d.y;
            p.sunDirZ = d.z;
            p.responsePrevSRVIdx = (uint32_t)m_SunResponse[1 - m_FinalSunResponse].srvIndex;
        }
    }

    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIRayDebugParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_RayDebugPSO.Get());
    // kDirections groups, always. A SUN dump works in group 0 and returns at once
    // from the other 15. A SKY dump works in every group, because group d traces
    // bin d — so ONE click fills all 16 record groups and the whole re-accumulated
    // table, and the bin browser then needs no second dump.
    //
    // COST. A SKY dump therefore replays kDirections x kBakeGatherRays ray
    // traversals instead of one direction's worth, which is about 16x the GPU work
    // of the single-bin dump. It is a synchronous debug click, it never runs in a
    // normal frame, and the extra time is the price of browsing all 16 bins without
    // a wait. It is NOT a cost per frame.
    cmdList->Dispatch(1, kDirections, 1);

    {
        D3D12_RESOURCE_BARRIER barrier = CD3DX12_RESOURCE_BARRIER::UAV(m_RayDebugBuf.resource.Get());
        cmdList->ResourceBarrier(1, &barrier);
    }

    // Debug buffer -> readback.
    {
        D3D12_RESOURCE_BARRIER b = CD3DX12_RESOURCE_BARRIER::Transition(
            m_RayDebugBuf.resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmdList->ResourceBarrier(1, &b);
        cmdList->CopyBufferRegion(m_RayDebugReadback.Get(), 0, m_RayDebugBuf.resource.Get(), 0, kRayDebugBufBytes);
        D3D12_RESOURCE_BARRIER b2 = CD3DX12_RESOURCE_BARRIER::Transition(
            m_RayDebugBuf.resource.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmdList->ResourceBarrier(1, &b2);
    }

    // The probe's slice of the stored table -> readback, for the self-check.
    {
        // WHICH TABLE, and which slice of it. The source decides, and nothing else
        // does: the two tables have different strides, so the wrong branch copies
        // bytes that belong to another probe or another record.
        //
        //   SUN  ONE record: the probe's record for the replayed hour state. The
        //        full 16-direction slice would read past the sun row.
        //   SKY  the probe's whole 16-record sky slice, so the readout can rank all
        //        sixteen bins by stored DC luminance AND check every one of them
        //        against its own re-accumulated record.
        const bool sunSource  = (m_RayDebugSource != RayDebugSource::Sky);
        const bool sunTable   = sunSource && m_SunResponseValid;
        ID3D12Resource* stored = sunTable
            ? m_SunResponse[m_FinalSunResponse].resource.Get()
            : m_Response[m_FinalResponse].resource.Get();
        // The sky table's copy is the MONOCHROME scalar slice (9 floats per
        // record); the sun copy stays one RGB float4 record.
        const UINT64 srcOffset = sunTable
            ? (UINT64)(m_RayDebugProbe * kSunStates + m_RayDebugSunState) * kResponseFloat4s * 16u
            : (UINT64)m_RayDebugProbe * kDirections * kResponseFloats * 4u;
        const UINT64 tableBytes = sunTable
            ? (UINT64)kResponseFloat4s * 16u : kRayDebugSkyTableBytes;
        D3D12_RESOURCE_BARRIER b = CD3DX12_RESOURCE_BARRIER::Transition(
            stored, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmdList->ResourceBarrier(1, &b);
        cmdList->CopyBufferRegion(m_RayDebugReadback.Get(), kRayDebugStoredOff, stored,
                                  srcOffset, tableBytes);
        D3D12_RESOURCE_BARRIER b2 = CD3DX12_RESOURCE_BARRIER::Transition(
            stored, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmdList->ResourceBarrier(1, &b2);
    }

    return true;
}

void BakedGI::TransitionRayDebugForRead(ID3D12GraphicsCommandList* cmdList)
{
    if (!cmdList || !m_RayDebugBuf.resource)
        return;
    // PLACEMENT. The transition lives at the read site, not inside
    // RecordRayDebug. Two reasons:
    //   1. CreateStructuredBuffer calls CreateCommittedResource on every dump,
    //      so each dump builds a NEW resource with state = UNORDERED_ACCESS.
    //      The tracker therefore cannot go stale between dumps, and the next
    //      dispatch needs no repair.
    //   2. The read site owns its own read barrier, the way
    //      Renderer::DrawBakedGIProbeDebug transitions the GBuffer depth.
    // GPUResource::Transition guards on a state change, so drawing the fan on
    // two frames in a row emits one barrier, not two.
    m_RayDebugBuf.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

bool BakedGI::SetRayDebugSkyDirection(uint32_t dir)
{
    // CPU STATE ONLY. This function deliberately contains no dispatch, no copy, no
    // Map and no wait, because a sky dump records every bin: another bin is already
    // in the buffer. Moving the display therefore costs nothing and cannot stall
    // the frame. If a future change ever needs a dispatch here, the browser becomes
    // a dump and the UI promise ("no dump, no wait") becomes false.
    if (m_RayDebugSource != RayDebugSource::Sky)
        return false; // a SUN dump holds one group; there is no sky bin to show
    if (!m_RayDebugBuf.resource)
        return false; // no records at all
    if (dir >= kDirections)
        return false; // out of range: keep the displayed bin, never clamp silently

    m_RayDebugSkyDirection = dir;
    return true;
}

BakedGI::ProbeMetaStatus BakedGI::ReadProbeMeta(uint32_t probe, uint32_t& metaWord) const
{
    // The meta readback is created by RecordMetaReadback on both the cold-bake
    // and the cache-load path, and it persists for the life of the bake. Map it
    // again here: the buffer is CPU-readable and nothing writes it after the
    // bake, so a second Map is safe (LogBakeStats uses the same buffer).
    if (!m_MetaReadback)
        return ProbeMetaStatus::NoReadback;
    if (probe >= m_ProbeCount)
        return ProbeMetaStatus::ProbeOutOfRange;

    uint32_t* meta = nullptr;
    if (FAILED(m_MetaReadback->Map(0, nullptr, reinterpret_cast<void**>(&meta))))
        return ProbeMetaStatus::MapFailed;
    metaWord = meta[probe];
    m_MetaReadback->Unmap(0, nullptr);
    return ProbeMetaStatus::Ok;
}

const std::vector<BakedGI::RayCandidate>& BakedGI::GetRayCandidates(uint32_t dir) const
{
    // An out-of-range direction gets an empty list rather than a clamp: the
    // caller asked about a direction that does not exist, and answering with
    // direction 0's pool would put another direction's rays under that label.
    static const std::vector<RayCandidate> kEmpty;
    return (dir < kDirections) ? m_RayCandidates[dir] : kEmpty;
}

void BakedGI::LogRayDebugReadout() const
{
    if (!m_RayDebugReadback)
    {
        std::cerr << "[BakedGI RayDebug] no readback buffer — run RecordRayDebug first" << std::endl;
        return;
    }

    uint8_t* mapped = nullptr;
    if (FAILED(m_RayDebugReadback->Map(0, nullptr, reinterpret_cast<void**>(&mapped))))
    {
        std::cerr << "[BakedGI RayDebug] failed to map the readback buffer" << std::endl;
        return;
    }

    const uint8_t* tableReacc  = mapped + (UINT64)kRayDebugTableBase * 16u;
    const uint8_t* tableStored = mapped + kRayDebugStoredOff;

    // --- COMPACT READOUT (2026-11-10): one DC line per dumped record + the
    // self-check verdict. The verbose evidence tables (the per-ray ranking,
    // the direction shares, the hit-surface census, the VHit ray rows) are
    // gone from the CONSOLE only — the readback buffer and the Ray Fan still
    // carry the full data, and the m_RayCandidates build below still runs. ---
    const bool     skySource = (m_RayDebugSource == RayDebugSource::Sky);
    const bool     sunTable  = !skySource && m_SunResponseValid;
    const uint32_t focusDir  = skySource ? m_RayDebugSkyDirection : 0u;

    std::cout << "[BakedGI RayDebug] probe " << m_RayDebugProbe
              << " (grid " << m_DimX << "x" << m_DimY << "x" << m_DimZ
              << " @ " << m_Spacing << "m), source "
              << RayDebugSourceName(m_RayDebugSource);
    if (skySource)
        std::cout << " — all " << kDirections << " sky bins dumped; bin "
                  << focusDir << " is on display";
    else if (sunTable)
        std::cout << " — hour state " << m_RayDebugSunState
                  << " (hour " << (kSunStateHour0 + kSunStateStepHours * (float)m_RayDebugSunState)
                  << ")";
    else
        std::cout << " — binned fallback: no sun table, replay seeded from the direction index";
    std::cout << std::endl;

    // --- Validity gate. Read the probe's meta bit up front, so the reader has
    // the verdict before the DC lines. Do NOT infer invalidity from an
    // all-zero DC line. That inference is false for a metal-lined cavity (diff
    // albedo 0) and for a valid probe sealed from the sky: both store exactly
    // zero and are still VALID. The bake zeroes EVERY stored value of a
    // genuinely invalid probe, so the self-check below fails for it, and this
    // one-line warning says why before the MISMATCH does. ---
    uint32_t   probeMeta  = 0;
    const ProbeMetaStatus metaStatus = ReadProbeMeta(m_RayDebugProbe, probeMeta);
    const bool haveMeta   = (metaStatus == ProbeMetaStatus::Ok);
    const bool probeValid = haveMeta && (probeMeta & 0x1u) != 0u; // BAKED_GI_META_VALID
    // Complete the verdict for the Ray Fan through GetRayDebugKnownInvalid.
    // RecordRayDebug already cleared the pairing for this dump, so writing both
    // here is what makes the verdict exist. Unknown validity means "do NOT dim".
    m_RayDebugValid      = !haveMeta || probeValid;
    m_RayDebugValidProbe = m_RayDebugProbe;
    if (haveMeta && !probeValid)
    {
        std::cout << "[BakedGI RayDebug] WARNING — probe " << m_RayDebugProbe
                  << " is INVALID (meta 0x" << std::hex << probeMeta << std::dec
                  << "): the bake zeroed its stored table, so the DC lines read zero"
                     " and the self-check mismatch below is expected." << std::endl;
    }

    // --- The DC lines: one line per dumped record, sorted by DC luminance
    // high to low (the scan's purpose: which record carries the light). ---
    // The count follows what the dump COPIED: a sun dump copies ONE record
    // (its own hour state), so printing 16 would read past the copy. A sky
    // dump — and the binned fallback's comparison — copy the probe's whole
    // 16-record slice. The FORMAT follows the source's table: the sky slice
    // is the MONOCHROME scalar layout (9 floats per record — the DC is ONE
    // scalar), the sun record is RGB float4. Band 0, coefficient 0 either way.
    const uint32_t rankDirs = sunTable ? 1u : kDirections;
    struct DcRow { float lum; uint32_t dir; float dc[3]; bool mono; };
    std::vector<DcRow> dcRows;
    dcRows.reserve(rankDirs);
    for (uint32_t h = 0; h < rankDirs; ++h)
    {
        DcRow row;
        row.dir  = h;
        row.mono = !sunTable;
        if (sunTable)
        {
            const float* dc = RayDebugTable(tableStored, h, 0u);
            row.dc[0] = dc[0]; row.dc[1] = dc[1]; row.dc[2] = dc[2];
            row.lum = RayDebugLuminance(dc[0], dc[1], dc[2]);
        }
        else
        {
            const float dc = reinterpret_cast<const float*>(tableStored)[(size_t)h * kResponseFloats + 0u];
            row.dc[0] = dc; row.dc[1] = 0.0f; row.dc[2] = 0.0f;
            row.lum = dc;
        }
        dcRows.push_back(row);
    }
    std::sort(dcRows.begin(), dcRows.end(),
              [](const DcRow& a, const DcRow& b) { return a.lum > b.lum; });
    for (const DcRow& row : dcRows)
    {
        std::cout << "    " << (sunTable ? "SUN state " : "SKY bin  ")
                  << (sunTable ? (uint32_t)m_RayDebugSunState : row.dir)
                  << "  probe " << m_RayDebugProbe;
        if (row.mono)
            std::cout << "  dc(mono) " << row.dc[0];
        else
            std::cout << "  dc(" << row.dc[0] << ", " << row.dc[1] << ", " << row.dc[2] << ")";
        std::cout << "  dcLum " << row.lum << std::endl;
    }

    // --- Step 2c: feedback-dominated gather rays of the dump. One entry for
    // each shaded ray whose feedback term beats its direct term at the hit
    // ("direct < Efb"). Cage Trace no longer reads this pool. ---
    //
    // The pool is built for EVERY group, and a SKY dump fills every group, so all
    // sixteen bins have a filled pool. A SUN dump writes group 0 only, so groups
    // 1..15 are zero in a freshly zeroed buffer and their lists come out empty by
    // construction. The UI reads the pool of GetRayDebugDir(), which is the
    // DISPLAYED group, so the combo enumerates the rays on screen and never another
    // direction's.
    //
    // The score is luminance(diffAlbedo * Efb) — the shader's own key. The bake's
    // band-0 coefficient is one constant times the ray's radiance (all 64 rays
    // share the solid angle 4*PI/64), so ranking by carried radiance IS ranking by
    // contribution to the stored response; diffAlbedo stays INSIDE the product,
    // because a ray onto a dark or blue surface carries a large Efb and
    // contributes almost nothing.
    {
        for (uint32_t h = 0; h < kDirections; ++h)
        {
            m_RayCandidates[h].clear();
            for (uint32_t r = 0; r < kDebugGatherRays; ++r)
            {
                const float* rec = RayDebugRecord(mapped, h, r);
                // rec3.w packs status + 4 * sourceRayIndex; decode the status.
                // The shader's test is |status - 2| <= 0.5.
                const float status = RayDebugStatus(rec);
                if (status < 1.5f || status > 2.5f)
                    continue; // a sky miss or a backface reject carries no L and no Efb

                const float* alb  = RayDebugField(rec, BakedGI::kRayRecF4Albedo); // (diffAlbedo.rgb, NdotD)
                const float* L    = RayDebugField(rec, BakedGI::kRayRecF4L);      // (L.rgb, Vhit)
                const float* efb  = RayDebugField(rec, BakedGI::kRayRecF4Efb);    // (Efb.rgb, packed)
                const float  ndotd = alb[3] * L[3]; // NdotD * Vhit, the direct term's weight

                RayCandidate c;
                c.ray       = r;
                c.sourceRay = RayDebugSourceRay(rec);
                c.albedoLum = RayDebugLuminance(alb[0], alb[1], alb[2]);
                c.directLum = RayDebugLuminance(alb[0] * ndotd, alb[1] * ndotd, alb[2] * ndotd);
                c.efbLum    = RayDebugLuminance(alb[0] * efb[0], alb[1] * efb[1], alb[2] * efb[2]);
                c.score     = c.efbLum; // identical on purpose: the key IS the carried feedback
                if (c.efbLum <= c.directLum)
                    continue; // the direct delta at the hit wins: this ray is not a borrow
                m_RayCandidates[h].push_back(c);
            }
        }
        m_RayCandidateDirs = kDirections;
    }

    // --- Self-check: the re-accumulated table vs the stored table, element by
    // element. One verdict LINE, plus the failing records' evidence when the
    // verdict fails — a MISMATCH without its evidence would send the reader
    // hunting with nothing to compare against. A SKY dump checks every bin
    // (a single drifted bin must not hide behind fifteen good ones); a SUN
    // dump checks its one record.
    const uint32_t checkCount = skySource ? kDirections : (sunTable ? 1u : kDirections);

    float maxAbs = 0.0f, maxStored = 0.0f;
    uint32_t worstDir = 0, worstLm = 0;
    uint32_t mismatched = 0u; // bins (or records) that fail their own tolerance
    std::vector<std::pair<uint32_t, std::pair<float, float>>> failed; // (dir, (recAbs, recStored))
    for (uint32_t h = 0; h < checkCount; ++h)
    {
        // Per-record tolerance: a small stored row must not pass on the strength of
        // a large row elsewhere in the probe's slice.
        //
        // FORMAT: the re-accumulated table keeps the debug buffer's float4
        // layout — the SKY replay writes the mono coefficient into channel 0,
        // so a[] reads channel 0 only for a sky dump and all three channels
        // for a sun dump. The stored copy preserves the SOURCE table's own
        // layout: 9 SCALARS per sky record, 9 float4s per sun record.
        float recAbs = 0.0f, recStored = 0.0f;
        uint32_t recLm = 0;
        const uint32_t channels = sunTable ? 3u : 1u;
        for (uint32_t lm = 0; lm < kResponseFloat4s; ++lm)
        {
            const float* a = RayDebugTable(tableReacc, h, lm); // float4 layout, both sources
            const float* b = sunTable ? RayDebugTable(tableStored, h, lm)   // RGB float4
                                      : reinterpret_cast<const float*>(tableStored)
                                            + (size_t)h * kResponseFloats + lm; // mono scalar
            for (uint32_t c = 0; c < channels; ++c)
            {
                const float d = std::fabs(a[c] - b[c]);
                if (d > recAbs) { recAbs = d; recLm = lm; }
                recStored = std::max(recStored, std::fabs(b[c]));
            }
        }
        const float recTol = 1e-4f * std::max(1.0f, recStored);
        if (recAbs > recTol)
        {
            ++mismatched;
            failed.emplace_back(h, std::make_pair(recAbs, recStored));
        }
        if (recAbs > maxAbs) { maxAbs = recAbs; worstDir = h; worstLm = recLm; }
        maxStored = std::max(maxStored, recStored);
    }
    const float tol = 1e-4f * std::max(1.0f, maxStored);
    // Count-driven, not a second comparison of the same numbers: for one record this
    // is identical to "max |diff| <= tol", and for sixteen it cannot claim a MATCH
    // while a bin failed.
    const bool pass = (mismatched == 0u);

    std::cout << "[BakedGI RayDebug] self-check: "
              << (pass ? "MATCH" : "MISMATCH") << " — max |diff| " << maxAbs
              << " (worst at " << (skySource ? "bin " : "record ") << worstDir
              << ", lm " << worstLm << "), tol " << tol << ", source "
              << RayDebugSourceName(m_RayDebugSource) << ", " << checkCount
              << (checkCount == 1u ? " record" : " records") << std::endl;
    if (!pass)
    {
        std::cout << "    " << mismatched << " of " << checkCount
                  << " record(s) exceed their own tolerance (max |diff|, max |stored|):"
                  << std::endl;
        for (const auto& f : failed)
            std::cout << "        " << (skySource ? "bin " : "record ") << f.first
                      << "  max |diff| " << f.second.first
                      << "  max |stored| " << f.second.second << std::endl;
        std::cout << "    MISMATCH means the RNG stream drifted; read the rays with care"
                  << std::endl;
    }
    if (haveMeta && !probeValid)
        std::cout << "    NOT A VERDICT — the probe is invalid, so its stored table is all zero."
                  << " The mismatch above is expected." << std::endl;
    else if (!haveMeta)
    {
        // Name the cause. The two causes need different fixes, so one
        // shared "no meta readback" line would name the wrong reason after
        // a rebuild with a smaller grid.
        if (metaStatus == ProbeMetaStatus::NoReadback)
            std::cout << "    note: no meta readback buffer (the bake has not run), so the verdict"
                         " assumes a valid probe" << std::endl;
        else if (metaStatus == ProbeMetaStatus::ProbeOutOfRange)
            std::cout << "    note: probe " << m_RayDebugProbe << " is at or past the probe count "
                      << m_ProbeCount << " (the grid changed), so the verdict assumes a valid probe"
                      << std::endl;
        else
            std::cout << "    note: the meta readback could not be mapped, so the verdict assumes"
                         " a valid probe" << std::endl;
    }

    m_RayDebugReadback->Unmap(0, nullptr);
}

// =============================================================================
// Equinox hour states — the CPU mirror
// =============================================================================
//
// ONE formula, stated once in the shader (BakedGISunDirectionAtHour,
// BakedGI.hlsli) and once here. Both call sites below go through this function,
// so the bake's 17 directions, the ray-debug replay direction and the frame
// constants cannot disagree with each other. A drift from the SHADER is the real
// risk: it leaves the bake and the fold on different arcs and the image stays
// plausible, so nothing reports it. The reference below is the guard.
//
// Reference values, kEquinoxSunY = 0.906106471, latitude = acos(kEquinoxSunY):
//   hour 12 -> (0.000000000, 0.906106471, 0.423049718)   <- the authored sun, EXACT
//   hour  6 -> (1.000000000, 0.000000000, 0.000000000)   <- sunrise, on the horizon
//   hour 18 -> (-1.000000000, 0.000000000, 0.000000000)  <- sunset, on the horizon
//   hour  6.75 -> (0.980785, 0.176773, 0.082533)
// Every one of them is unit length by construction: sin^2 H + cos^2 H = 1. There
// is no normalize here, so there is no near-zero denominator and no NaN case.
//
// The arithmetic is DOUBLE and the result is stored to float. That is what makes
// state 8 reproduce the authored float3 exactly: the latitude has to keep more
// than six decimals for the round trip, and a float latitude does not.
DirectX::XMFLOAT3 BakedGI::SunDirectionAtHour(float hour)
{
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double H      = 15.0 * ((double)hour - 12.0) * kDegToRad;
    const double latRad = std::acos(kEquinoxSunY);
    return DirectX::XMFLOAT3((float)(-std::sin(H)),
                             (float)(std::cos(latRad) * std::cos(H)),
                             (float)(std::sin(latRad) * std::cos(H)));
}

DirectX::XMFLOAT3 BakedGI::SunDirectionAtHourCPU(uint32_t state)
{
    return SunDirectionAtHour(kSunStateHour0 + kSunStateStepHours * (float)state);
}

// =============================================================================
// Fibonacci sky-quadrature directions — the CPU mirror
// =============================================================================
//
// ONE formula, stated once in the shader (BakedGIDeltaDirection,
// BakedGI.hlsli:33-39) and once here. The bake, the sky replay and this mirror all
// use it, so the direction the log prints is the direction the GPU traced.
//
// Every step is FLOAT, in the shader's own order, because the shader's literal
// 2.39996323f and its float divide are part of the answer: a double computation
// would land on a different last bit for the higher bins, where phi is near 28.8
// radians and the argument reduction of cos/sin amplifies the difference.
//
// The normalization divides by sqrt(dot) rather than multiplying by rsqrt. HLSL's
// normalize multiplies by rsqrt, whose hardware approximation can differ by about
// 2e-7 relative — far below the 1e-6 the reference check allows.
DirectX::XMFLOAT3 BakedGI::DeltaDirection(uint32_t i)
{
    const float y   = ((float)i + 0.5f) / (float)kDirections;
    const float phi = (float)i * 2.39996323f; // golden angle, the shader's literal
    const float r   = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float x   = r * std::cos(phi);
    const float z   = r * std::sin(phi);
    // Unit length by construction only in exact arithmetic: 1 - y^2 + y^2 = 1, but
    // the rounded sine and cosine break it. Normalize, as the shader does.
    const float len = std::sqrt(x * x + y * y + z * z);
    return DirectX::XMFLOAT3(x / len, y / len, z / len);
}

// Reference values of BakedGIDeltaDirection, read from DXC's OWN constant folding
// of that exact function, not from a second derivation:
//
//   dxc -T cs_6_6 -E main probe.hlsl -Fc probe.asm
//     Out[0] = float4(BakedGIDeltaDirection(0u),  0) -> ( 0.99951159954071045, 0.03125, 0)
//     Out[1] = float4(BakedGIDeltaDirection(12u), 0) -> (-0.54008126258850098, 0.78125, -0.31298670172691345)
//
// The measured difference between this mirror and the folded constants is exactly
// zero for both indices. The tolerance below is therefore for the rsqrt
// approximation on the GPU, not for the formula.
bool BakedGI::VerifyDeltaDirectionMirror()
{
    constexpr float kTol = 1e-6f;

    struct Ref
    {
        uint32_t i;
        float x, y, z;
    };
    static const Ref kRefs[] =
    {
        {  0u,  0.99951159954071045f, 0.03125f,  0.0f                  },
        { 12u, -0.54008126258850098f, 0.78125f, -0.31298670172691345f  },
    };

    for (const Ref& ref : kRefs)
    {
        const DirectX::XMFLOAT3 d = DeltaDirection(ref.i);
        if (std::fabs(d.x - ref.x) > kTol ||
            std::fabs(d.y - ref.y) > kTol ||
            std::fabs(d.z - ref.z) > kTol)
        {
            std::cerr << "[BakedGI] DELTA DIRECTION MIRROR DRIFT at direction " << ref.i
                      << ": got (" << d.x << ", " << d.y << ", " << d.z
                      << "), the shader folds (" << ref.x << ", " << ref.y << ", " << ref.z
                      << ")" << std::endl;
            return false;
        }
    }
    return true;
}

BakedGI::SunHourBlend BakedGI::SunBlendForHour(float hour)
{
    SunHourBlend b;
    b.u = (hour - kSunStateHour0) / kSunStateStepHours;
    // The clamp is what makes the night case safe with no branch: below hour 6 and
    // above hour 18 the end pair is returned and the sun irradiance is already
    // near zero, so the sun term fades out without a step.
    const float clamped = std::max(0.0f, std::min(b.u, (float)(kSunStates - 2)));
    b.i0 = (uint32_t)clamped;
    b.t  = std::max(0.0f, std::min(b.u - (float)b.i0, 1.0f));
    b.inDaylight = (hour >= kSunStateHour0) &&
                   (hour <= kSunStateHour0 + kSunStateStepHours * (float)(kSunStates - 1));
    return b;
}

bool BakedGI::HasSunResponseFor(float hour) const
{
    if (!m_SunResponseValid)
        return false;

    // The table holds every hour state, so the only question left is whether the
    // hour is a value the fold can describe. The fold itself clamps, so the only
    // input it cannot survive is a NaN: NaN fails both compares and therefore
    // reports false here instead of reaching a descriptor index.
    return (hour >= 0.0f) && (hour <= 24.0f);
}

// -----------------------------------------------------------------------------
// Probes/ disk cache
// -----------------------------------------------------------------------------

bool BakedGI::CreateProbeBuffers()
{
    // The caller synced the GPU before recording, so releasing the previous
    // bake's buffers here is safe (same pattern as
    // Renderer::BuildAccelerationStructures).
    m_Response[0]   = {};
    m_Response[1]   = {};
    m_SunResponse[0] = {};
    m_SunResponse[1] = {};
    m_LitProbes     = {};
    m_LitProbesSky  = {};
    m_LitProbesSun  = {};
    m_Meta          = {};
    m_Visibility    = {};
    m_SkyVisBins    = {};
    m_SkyVisBinsValid = false;

    // The SKY response pair is MONOCHROME: scalar SH9 per record (the GoW
    // factorization), 36 B per record. The SUN pair stays RGB float4 (144 B).
    const uint64_t responseElems = (uint64_t)m_ProbeCount * kDirections * kResponseFloats;
    // Sun table: one record for EACH hour state, per probe. 17 x 144 B = 2448 B
    // per probe per buffer. Created only when the sun pass runs, so a bake that
    // does not need the sun pays nothing.
    const uint64_t sunElems = (uint64_t)m_ProbeCount * kSunStates * kResponseFloat4s;
    if (!CreateStructuredBuffer(m_Response[0], sizeof(float), responseElems,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIResponse0") ||
        !CreateStructuredBuffer(m_Response[1], sizeof(float), responseElems,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIResponse1") ||
        (!CreateStructuredBuffer(m_SunResponse[0], sizeof(float) * 4, sunElems,
                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGISun0") ||
         !CreateStructuredBuffer(m_SunResponse[1], sizeof(float) * 4, sunElems,
                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGISun1")) ||
        !CreateStructuredBuffer(m_LitProbes, sizeof(float) * 4, (uint64_t)m_ProbeCount * kLitFloat4s,
                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGILit") ||
        !CreateStructuredBuffer(m_LitProbesSky, sizeof(float) * 4, (uint64_t)m_ProbeCount * kLitFloat4s,
                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGILitSky") ||
        !CreateStructuredBuffer(m_LitProbesSun, sizeof(float) * 4, (uint64_t)m_ProbeCount * kLitFloat4s,
                                 D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGILitSun") ||
        !CreateStructuredBuffer(m_Meta, sizeof(uint32_t), m_ProbeCount,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIMeta") ||
        !CreateStructuredBuffer(m_Visibility, sizeof(float) * 2, (uint64_t)m_ProbeCount * kVisStride,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGIVisibility") ||
        // Per-bin sky visibility (option A): 16 open-ray fractions for each
        // probe, 64 B each. Written by the visibility dispatch
        // (Vis.skyVisBinsUAVIdx), part of the required chain. The runtime
        // fetch reads it through the receiver's cage weights.
        !CreateStructuredBuffer(m_SkyVisBins, sizeof(float), (uint64_t)m_ProbeCount * kSkyVisBinsPerProbe,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "SB_BakedGISkyVisBins") ||
        !CreateStructuredBuffer(m_ProbeOffsets, sizeof(float) * 4, m_ProbeCount,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, "SB_BakedGIProbeOffsets") ||
        !CreateBuffer(m_ProbeOffsetUpload, (UINT64)m_ProbeCount * sizeof(float) * 4,
                      D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                      "UB_BakedGIProbeOffsets") ||
        !CreateStructuredBuffer(m_ActiveProbes, sizeof(uint32_t), kMaxActiveProbes,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, "SB_BakedGIActiveProbes") ||
        !CreateBuffer(m_ActiveProbeUpload, (UINT64)kMaxActiveProbes * sizeof(uint32_t),
                      D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                      "UB_BakedGIActiveProbes") ||
        !CreateStructuredBuffer(m_ProbeIndexLabels, sizeof(uint32_t), kMaxProbeIndexLabels,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, "SB_BakedGIProbeIndexLabels") ||
        !CreateBuffer(m_ProbeIndexLabelUpload, (UINT64)kMaxProbeIndexLabels * sizeof(uint32_t),
                      D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                      "UB_BakedGIProbeIndexLabels"))
    {
        std::cerr << "[BakedGI] Failed to create probe buffers" << std::endl;
        return false;
    }
    m_ProbeOffsetsDirty = true;
    m_ActiveProbesDirty = true;
    m_ProbeIndexLabelsDirty = true;
    return true;
}

bool BakedGI::ClampProbeOffset(DirectX::XMFLOAT3& offset) const
{
    const float limit = kProbeOffsetLimit * m_Spacing;
    const float lenSq = offset.x * offset.x + offset.y * offset.y + offset.z * offset.z;
    const float limitSq = limit * limit;
    if (!(lenSq > limitSq))
        return false;
    const float scale = limit / std::sqrt(lenSq);
    offset.x *= scale;
    offset.y *= scale;
    offset.z *= scale;
    return true;
}

bool BakedGI::SetProbeOffset(uint32_t probe, const DirectX::XMFLOAT3& requested,
                             DirectX::XMFLOAT3* applied, bool* wasClamped)
{
    if (wasClamped)
        *wasClamped = false;
    if (!m_ProbeOffsets.resource || probe >= m_ProbeCount || probe >= m_ProbeOffsetsCPU.size())
        return false;
    if (!std::isfinite(requested.x) || !std::isfinite(requested.y) || !std::isfinite(requested.z))
        return false;

    DirectX::XMFLOAT3 stored = requested;
    const bool clamped = ClampProbeOffset(stored);
    if (wasClamped)
        *wasClamped = clamped;
    if (applied)
        *applied = stored;

    DirectX::XMFLOAT4& dst = m_ProbeOffsetsCPU[probe];
    if (dst.x != stored.x || dst.y != stored.y || dst.z != stored.z)
    {
        dst = { stored.x, stored.y, stored.z, 0.0f };
        m_ProbeOffsetsDirty = true;
        m_ProbeOffsetsUnsaved = true;
    }
    return true;
}

uint32_t BakedGI::CountNonZeroProbeOffsets() const
{
    uint32_t count = 0;
    for (const DirectX::XMFLOAT4& o : m_ProbeOffsetsCPU)
    {
        if (o.x != 0.0f || o.y != 0.0f || o.z != 0.0f)
            ++count;
    }
    return count;
}

bool BakedGI::LoadProbeLayout(const std::string& modelPath)
{
    const std::filesystem::path path = ProbeLayoutPath(modelPath, m_Spacing);
    if (path.empty())
        return false;

    std::ifstream in(path);
    if (!in.is_open())
    {
        std::cout << "[BakedGI] No probe offset file: " << path.string() << std::endl;
        return false;
    }

    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();

    jsmn_parser parser;
    jsmn_init(&parser);
    const int needed = jsmn_parse(&parser, json.c_str(), json.size(), nullptr, 0);
    if (needed <= 0)
    {
        std::cerr << "[BakedGI] Probe offset file is not valid JSON: " << path.string() << std::endl;
        return false;
    }

    std::vector<jsmntok_t> tokens((size_t)needed);
    jsmn_init(&parser);
    const int count = jsmn_parse(&parser, json.c_str(), json.size(), tokens.data(), (unsigned)tokens.size());
    if (count <= 0 || tokens[0].type != JSMN_OBJECT)
    {
        std::cerr << "[BakedGI] Probe offset file must be a JSON object: " << path.string() << std::endl;
        return false;
    }

    uint32_t formatVersion = 0;
    bool haveGrid = false;
    float spacing = 0.0f;
    uint32_t dim[3] = {};
    DirectX::XMFLOAT3 gridMin = {};
    uint32_t probeCount = 0;
    int offsetsIndex = -1;

    int i = 1;
    while (i < count)
    {
        if (tokens[i].type != JSMN_STRING || i + 1 >= count)
        {
            std::cerr << "[BakedGI] Probe offset file is malformed: " << path.string() << std::endl;
            return false;
        }
        const jsmntok_t& key = tokens[i];
        const int valueIndex = i + 1;
        if (JsonTokenEquals(json, key, "format_version"))
        {
            if (!JsonParseUint(json, tokens[valueIndex], formatVersion))
                return false;
        }
        else if (JsonTokenEquals(json, key, "grid") && tokens[valueIndex].type == JSMN_OBJECT)
        {
            haveGrid = true;
            int g = valueIndex + 1;
            const int gridEnd = tokens[valueIndex].end;
            while (g < count && tokens[g].start < gridEnd)
            {
                if (tokens[g].type != JSMN_STRING || g + 1 >= count)
                    return false;
                const jsmntok_t& gkey = tokens[g];
                const int gval = g + 1;
                if (JsonTokenEquals(json, gkey, "spacing"))
                    JsonParseFloat(json, tokens[gval], spacing);
                else if (JsonTokenEquals(json, gkey, "dim"))
                    JsonParseUint3(json, tokens, gval, dim);
                else if (JsonTokenEquals(json, gkey, "grid_min"))
                    JsonParseFloat3(json, tokens, gval, gridMin);
                else if (JsonTokenEquals(json, gkey, "probe_count"))
                    JsonParseUint(json, tokens[gval], probeCount);
                g = JsonSkipToken(tokens, gval);
            }
        }
        else if (JsonTokenEquals(json, key, "offsets") && tokens[valueIndex].type == JSMN_ARRAY)
        {
            offsetsIndex = valueIndex;
        }
        i = JsonSkipToken(tokens, valueIndex);
    }

    if (formatVersion != kProbeLayoutVersion || !haveGrid)
    {
        std::cerr << "[BakedGI] Probe offset file REJECTED: unsupported format in "
                  << path.string() << std::endl;
        return false;
    }
    if (dim[0] != m_DimX || dim[1] != m_DimY || dim[2] != m_DimZ ||
        probeCount != m_ProbeCount ||
        std::fabs(spacing - m_Spacing) > 1e-6f ||
        std::fabs(gridMin.x - m_GridMin.x) > 1e-4f ||
        std::fabs(gridMin.y - m_GridMin.y) > 1e-4f ||
        std::fabs(gridMin.z - m_GridMin.z) > 1e-4f)
    {
        std::cerr << "[BakedGI] Probe offset file REJECTED: grid mismatch in "
                  << path.string() << std::endl;
        return false;
    }

    m_ProbeOffsetsCPU.assign(m_ProbeCount, DirectX::XMFLOAT4{ 0.0f, 0.0f, 0.0f, 0.0f });
    m_ProbeOffsetsDirty = true;

    uint32_t applied = 0;
    if (offsetsIndex >= 0)
    {
        int entry = offsetsIndex + 1;
        const int offsetsEnd = tokens[offsetsIndex].end;
        while (entry < count && tokens[entry].start < offsetsEnd)
        {
            if (tokens[entry].type != JSMN_OBJECT)
            {
                entry = JsonSkipToken(tokens, entry);
                continue;
            }
            uint32_t probeIndex = 0xFFFFFFFFu;
            DirectX::XMFLOAT3 offset = {};
            bool haveIndex = false;
            bool haveOffset = false;
            int f = entry + 1;
            const int entryEnd = tokens[entry].end;
            while (f < count && tokens[f].start < entryEnd)
            {
                if (tokens[f].type != JSMN_STRING || f + 1 >= count)
                    break;
                const jsmntok_t& ekey = tokens[f];
                const int eval = f + 1;
                if (JsonTokenEquals(json, ekey, "probe_index"))
                    haveIndex = JsonParseUint(json, tokens[eval], probeIndex);
                else if (JsonTokenEquals(json, ekey, "offset"))
                    haveOffset = JsonParseFloat3(json, tokens, eval, offset);
                f = JsonSkipToken(tokens, eval);
            }
            if (haveIndex && haveOffset && probeIndex < m_ProbeCount)
            {
                if (SetProbeOffset(probeIndex, offset))
                    ++applied;
            }
            else
            {
                std::cerr << "[BakedGI] Probe offset entry skipped in " << path.string() << std::endl;
            }
            entry = JsonSkipToken(tokens, entry);
        }
    }

    m_ProbeOffsetsUnsaved = false;
    ClearProbeOffsetRestore();
    std::cout << "[BakedGI] Loaded " << applied << " probe offsets from "
              << path.string() << std::endl;
    return true;
}

bool BakedGI::SaveProbeLayout(const std::string& modelPath)
{
    if (m_ProbeCount == 0 || m_ProbeOffsetsCPU.size() != m_ProbeCount)
        return false;

    const std::filesystem::path path = ProbeLayoutPath(modelPath, m_Spacing);
    if (path.empty())
        return false;

    std::ostringstream out;
    out << "{\n";
    out << "  \"format_version\": " << kProbeLayoutVersion << ",\n";
    out << "  \"model\": \"" << JsonEscape(modelPath) << "\",\n";
    out << "  \"grid\": {\n";
    out << "    \"spacing\": " << m_Spacing << ",\n";
    out << "    \"dim\": [" << m_DimX << ", " << m_DimY << ", " << m_DimZ << "],\n";
    out << "    \"grid_min\": [" << m_GridMin.x << ", " << m_GridMin.y << ", " << m_GridMin.z << "],\n";
    out << "    \"probe_count\": " << m_ProbeCount << ",\n";
    out << "    \"offset_limit_ratio\": " << kProbeOffsetLimit << "\n";
    out << "  },\n";
    out << "  \"offsets\": [";

    bool first = true;
    for (uint32_t p = 0; p < m_ProbeCount; ++p)
    {
        const DirectX::XMFLOAT4& o = m_ProbeOffsetsCPU[p];
        if (o.x == 0.0f && o.y == 0.0f && o.z == 0.0f)
            continue;
        out << (first ? "\n" : ",\n");
        first = false;
        out << "    { \"probe_index\": " << p
            << ", \"offset\": [" << o.x << ", " << o.y << ", " << o.z << "] }";
    }
    if (!first)
        out << "\n  ";
    out << "]\n}\n";

    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        if (!file.is_open())
        {
            std::cerr << "[BakedGI] Failed to write probe offsets: " << tmp.string() << std::endl;
            return false;
        }
        file << out.str();
        if (!file)
        {
            std::cerr << "[BakedGI] Failed to write probe offsets: " << tmp.string() << std::endl;
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::rename(tmp, path, ec);
    if (ec)
    {
        std::cerr << "[BakedGI] Failed to replace probe offsets: " << path.string()
                  << " (" << ec.message() << ")" << std::endl;
        return false;
    }

    m_ProbeOffsetsUnsaved = false;
    ClearProbeOffsetRestore();
    std::cout << "[BakedGI] Saved " << CountNonZeroProbeOffsets()
              << " probe offsets to " << path.string() << std::endl;
    return true;
}

void BakedGI::RememberProbeOffsetForRestore(uint32_t probe)
{
    if (probe >= m_ProbeCount || m_ProbeOffsetRestore.find(probe) != m_ProbeOffsetRestore.end())
        return;
    m_ProbeOffsetRestore.emplace(probe, GetProbeOffset(probe));
}

bool BakedGI::GetProbeOffsetRestore(uint32_t probe, DirectX::XMFLOAT3& out) const
{
    const auto it = m_ProbeOffsetRestore.find(probe);
    if (it == m_ProbeOffsetRestore.end())
        return false;
    out = it->second;
    return true;
}

bool BakedGI::HasProbeOffsetRestore(uint32_t probe) const
{
    return m_ProbeOffsetRestore.find(probe) != m_ProbeOffsetRestore.end();
}

void BakedGI::ForgetProbeOffsetRestore(uint32_t probe)
{
    m_ProbeOffsetRestore.erase(probe);
}

void BakedGI::ClearProbeOffsetRestore()
{
    m_ProbeOffsetRestore.clear();
}

uint32_t BakedGI::CollectProbeOffsetRestores(std::vector<uint32_t>& out) const
{
    out.clear();
    out.reserve(m_ProbeOffsetRestore.size());
    for (const auto& entry : m_ProbeOffsetRestore)
        out.push_back(entry.first);
    std::sort(out.begin(), out.end());
    return (uint32_t)out.size();
}

DirectX::XMFLOAT3 BakedGI::GetProbeOffset(uint32_t probe) const
{
    if (probe >= m_ProbeOffsetsCPU.size())
        return { 0.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT4& o = m_ProbeOffsetsCPU[probe];
    return { o.x, o.y, o.z };
}

uint32_t BakedGI::GetProbeOffsetSRVIndex() const
{
    if (!m_ProbeOffsets.resource || m_ProbeOffsets.srvIndex < 0)
        return kProbeOffsetNoSRV;
    return (uint32_t)m_ProbeOffsets.srvIndex;
}

void BakedGI::RecordProbeOffsetUpload(ID3D12GraphicsCommandList* cmdList)
{
    if (!cmdList || !m_ProbeOffsetsDirty || !m_ProbeOffsets.resource || !m_ProbeOffsetUpload.cpuPtr)
        return;
    if (m_ProbeOffsetsCPU.size() != m_ProbeCount)
        return;

    const UINT64 bytes = (UINT64)m_ProbeCount * sizeof(DirectX::XMFLOAT4);
    memcpy(m_ProbeOffsetUpload.cpuPtr, m_ProbeOffsetsCPU.data(), (size_t)bytes);
    m_ProbeOffsets.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeOffsets.resource.Get(), 0,
                              m_ProbeOffsetUpload.resource.Get(), 0, bytes);
    m_ProbeOffsets.Transition(cmdList,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_ProbeOffsetsDirty = false;
}

uint32_t BakedGI::GetActiveProbeSRVIndex() const
{
    if (!m_ActiveProbes.resource || m_ActiveProbes.srvIndex < 0)
        return kActiveProbeNoSRV;
    return (uint32_t)m_ActiveProbes.srvIndex;
}

namespace {

bool ProbeInsideExpandedFrustum(const DirectX::XMFLOAT3& world, const BakedGI::ProbeRegionQuery& query)
{
    const DirectX::XMVECTOR p = DirectX::XMVector3TransformCoord(
        DirectX::XMLoadFloat3(&world), DirectX::XMLoadFloat4x4(&query.view));
    const float x = DirectX::XMVectorGetX(p);
    const float y = DirectX::XMVectorGetY(p);
    const float z = DirectX::XMVectorGetZ(p);
    const float margin = std::max(0.0f, query.frustumMargin);
    const float tx = query.tanHalfFovX;
    const float ty = query.tanHalfFovY;
    // RH view looks down -Z. Each side plane passes through the camera.
    // Inside the expanded plane: the inward half-space, loosened by `margin`.
    if (x + z * tx > margin) return false;
    if (-x + z * tx > margin) return false;
    if (y + z * ty > margin) return false;
    if (-y + z * ty > margin) return false;
    if (-z + margin < query.nearZ) return false;
    return true;
}

} // namespace

uint32_t BakedGI::QueryProbesInRegion(const ProbeRegionQuery& query, uint32_t maxCount,
                                     std::vector<ProbeRegionHit>& out) const
{
    out.clear();
    const bool finite = std::isfinite(query.center.x) && std::isfinite(query.center.y) &&
                        std::isfinite(query.center.z) && std::isfinite(query.radius);
    if (!finite || query.radius <= 0.0f || maxCount == 0u ||
        m_ProbeCount == 0u || m_Spacing <= 0.0f ||
        m_DimX == 0u || m_DimY == 0u || m_DimZ == 0u)
        return 0u;

    const float r = query.radius;
    const float pad = m_Spacing; // one cell, so a 0.45-spacing offset cannot fall outside the walk
    const int x0 = std::max(0, (int)std::floor((query.center.x - r - pad - m_GridMin.x) / m_Spacing));
    const int y0 = std::max(0, (int)std::floor((query.center.y - r - pad - m_GridMin.y) / m_Spacing));
    const int z0 = std::max(0, (int)std::floor((query.center.z - r - pad - m_GridMin.z) / m_Spacing));
    const int x1 = std::min((int)m_DimX - 1, (int)std::ceil((query.center.x + r + pad - m_GridMin.x) / m_Spacing));
    const int y1 = std::min((int)m_DimY - 1, (int)std::ceil((query.center.y + r + pad - m_GridMin.y) / m_Spacing));
    const int z1 = std::min((int)m_DimZ - 1, (int)std::ceil((query.center.z + r + pad - m_GridMin.z) / m_Spacing));

    const bool frustum = query.useFrustum &&
                         std::isfinite(query.tanHalfFovX) && std::isfinite(query.tanHalfFovY) &&
                         query.tanHalfFovX > 0.0f && query.tanHalfFovY > 0.0f;

    const float r2 = r * r;
    for (int z = z0; z <= z1; ++z)
    {
        for (int y = y0; y <= y1; ++y)
        {
            for (int x = x0; x <= x1; ++x)
            {
                const uint32_t probe = ((uint32_t)z * m_DimY + (uint32_t)y) * m_DimX + (uint32_t)x;
                if (probe >= m_ProbeCount)
                    continue;
                DirectX::XMFLOAT3 pos = {
                    m_GridMin.x + (float)x * m_Spacing,
                    m_GridMin.y + (float)y * m_Spacing,
                    m_GridMin.z + (float)z * m_Spacing };
                if (probe < m_ProbeOffsetsCPU.size())
                {
                    pos.x += m_ProbeOffsetsCPU[probe].x;
                    pos.y += m_ProbeOffsetsCPU[probe].y;
                    pos.z += m_ProbeOffsetsCPU[probe].z;
                }
                const float dx = pos.x - query.center.x;
                const float dy = pos.y - query.center.y;
                const float dz = pos.z - query.center.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > r2)
                    continue;
                if (frustum && !ProbeInsideExpandedFrustum(pos, query))
                    continue;
                out.push_back({ probe, d2 });
            }
        }
    }

    const auto nearer = [](const ProbeRegionHit& a, const ProbeRegionHit& b)
    {
        return a.distanceSq < b.distanceSq ||
               (a.distanceSq == b.distanceSq && a.index < b.index);
    };
    if (out.size() > maxCount)
    {
        std::nth_element(out.begin(), out.begin() + maxCount, out.end(), nearer);
        out.resize(maxCount);
    }
    std::sort(out.begin(), out.end(), nearer);
    return (uint32_t)out.size();
}

uint32_t BakedGI::SelectProbesInRegion(const ProbeRegionQuery& query)
{
    std::vector<ProbeRegionHit> hits;
    QueryProbesInRegion(query, kMaxActiveProbes, hits);

    std::vector<uint32_t> next;
    next.reserve(hits.size());
    for (const ProbeRegionHit& hit : hits)
        next.push_back(hit.index);
    std::sort(next.begin(), next.end());

    if (next != m_ActiveProbesCPU)
    {
        m_ActiveProbesCPU = std::move(next);
        m_ActiveProbesDirty = true;
    }
    return (uint32_t)m_ActiveProbesCPU.size();
}

void BakedGI::RecordActiveProbeUpload(ID3D12GraphicsCommandList* cmdList)
{
    if (!cmdList || !m_ActiveProbesDirty || !m_ActiveProbes.resource || !m_ActiveProbeUpload.cpuPtr)
        return;
    const uint32_t n = (uint32_t)m_ActiveProbesCPU.size();
    if (n == 0u || n > kMaxActiveProbes)
    {
        m_ActiveProbesDirty = false;
        return;
    }
    const UINT64 bytes = (UINT64)n * sizeof(uint32_t);
    memcpy(m_ActiveProbeUpload.cpuPtr, m_ActiveProbesCPU.data(), (size_t)bytes);
    m_ActiveProbes.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ActiveProbes.resource.Get(), 0,
                              m_ActiveProbeUpload.resource.Get(), 0, bytes);
    // The debug overlay reads the list from the vertex shader.
    m_ActiveProbes.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    m_ActiveProbesDirty = false;
}

void BakedGI::ClearProbeIndexLabels()
{
    if (m_ProbeIndexLabelsCPU.empty())
        return;
    m_ProbeIndexLabelsCPU.clear();
    m_ProbeIndexLabelsDirty = true;
}

uint32_t BakedGI::CollectProbeIndexLabels(const DirectX::XMFLOAT3& center, float radius)
{
    ProbeRegionQuery query = {};
    query.center = center;
    query.radius = radius;

    std::vector<ProbeRegionHit> hits;
    QueryProbesInRegion(query, kMaxProbeIndexLabels, hits);

    std::vector<uint32_t> next;
    next.reserve(hits.size());
    for (const ProbeRegionHit& hit : hits)
        next.push_back(hit.index);
    std::sort(next.begin(), next.end());

    if (next != m_ProbeIndexLabelsCPU)
    {
        m_ProbeIndexLabelsCPU = std::move(next);
        m_ProbeIndexLabelsDirty = true;
    }
    return (uint32_t)m_ProbeIndexLabelsCPU.size();
}

uint32_t BakedGI::QueryProbesNearPoint(const ProbeRegionQuery& query,
                                       uint32_t maxCount, std::vector<NearbyProbe>& out) const
{
    out.clear();
    if (!m_Valid)
        return 0u;

    std::vector<ProbeRegionHit> hits;
    QueryProbesInRegion(query, maxCount, hits);

    uint32_t* meta = nullptr;
    const bool haveMeta = m_MetaReadback &&
        SUCCEEDED(m_MetaReadback->Map(0, nullptr, reinterpret_cast<void**>(&meta)));

    const uint32_t layerSize = m_DimX * m_DimY;
    out.reserve(hits.size());
    for (const ProbeRegionHit& hit : hits)
    {
        NearbyProbe row;
        row.index = hit.index;
        row.cellX = row.index % m_DimX;
        row.cellY = (row.index / m_DimX) % m_DimY;
        row.cellZ = row.index / layerSize;
        row.offset = GetProbeOffset(row.index);
        row.world = {
            m_GridMin.x + (float)row.cellX * m_Spacing + row.offset.x,
            m_GridMin.y + (float)row.cellY * m_Spacing + row.offset.y,
            m_GridMin.z + (float)row.cellZ * m_Spacing + row.offset.z };
        row.distance = std::sqrt(hit.distanceSq);
        row.valid = haveMeta && row.index < m_ProbeCount && ((meta[row.index] & 0x1u) != 0u);
        out.push_back(row);
    }

    if (haveMeta)
        m_MetaReadback->Unmap(0, nullptr);
    return (uint32_t)out.size();
}

uint32_t BakedGI::QueryProbesNearPoint(const DirectX::XMFLOAT3& point, float radius,
                                       uint32_t maxCount, std::vector<NearbyProbe>& out) const
{
    ProbeRegionQuery query = {};
    query.center = point;
    query.radius = radius;
    return QueryProbesNearPoint(query, maxCount, out);
}

bool BakedGI::DescribeProbe(uint32_t index, NearbyProbe& out) const
{
    out = {};
    if (!m_Valid || index >= m_ProbeCount || m_DimX == 0u || m_DimY == 0u)
        return false;

    const uint32_t layerSize = m_DimX * m_DimY;
    out.index = index;
    out.cellX = index % m_DimX;
    out.cellY = (index / m_DimX) % m_DimY;
    out.cellZ = index / layerSize;
    out.offset = GetProbeOffset(index);
    out.world = {
        m_GridMin.x + (float)out.cellX * m_Spacing + out.offset.x,
        m_GridMin.y + (float)out.cellY * m_Spacing + out.offset.y,
        m_GridMin.z + (float)out.cellZ * m_Spacing + out.offset.z };
    out.distance = 0.0f;

    uint32_t metaWord = 0;
    out.valid = ReadProbeMeta(index, metaWord) == ProbeMetaStatus::Ok && ((metaWord & 0x1u) != 0u);
    return true;
}

namespace
{
    bool EnsureProbeIrradianceBuffers(ID3D12Device* device, GPUBuffer& indices, GPUBuffer& upload,
                                      GPUBuffer& output, Microsoft::WRL::ComPtr<ID3D12Resource>& readback)
    {
        if (!device)
            return false;
        if (indices.resource && upload.resource && output.resource && readback)
            return true;

        if (!CreateStructuredBuffer(indices, sizeof(uint32_t), BakedGI::kMaxProbeIrradianceReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                    "SB_BakedGIProbeIrradianceIdx") ||
            !CreateBuffer(upload, (UINT64)BakedGI::kMaxProbeIrradianceReads * sizeof(uint32_t),
                          D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                          "UB_BakedGIProbeIrradianceIdx") ||
            !CreateStructuredBuffer(output, sizeof(BakedGIProbeIrradianceRecord),
                                    BakedGI::kMaxProbeIrradianceReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIProbeIrradianceOut"))
        {
            std::cerr << "[BakedGI] Failed to create the probe-irradiance buffers" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(
            (UINT64)BakedGI::kMaxProbeIrradianceReads * sizeof(BakedGIProbeIrradianceRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&readback))))
        {
            std::cerr << "[BakedGI] Failed to create the probe-irradiance readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(readback.Get(), "RB_BakedGIProbeIrradiance");
        return true;
    }
}

bool BakedGI::RecordProbeIrradianceReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                            ID3D12RootSignature* rootSignature,
                                            D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                            const uint32_t* probeIndices, uint32_t count,
                                            uint32_t skyMatrixSRVIndex)
{
    if (!device || !cmdList || !rootSignature || !m_ProbeIrradiancePSO || !m_Valid)
        return false;
    if (!probeIndices || count == 0u || count > kMaxProbeIrradianceReads)
        return false;
    if (!m_LitProbes.resource || !m_LitProbesSky.resource || !m_LitProbesSun.resource || !m_Meta.resource)
        return false;
    if (m_LitProbes.srvIndex < 0 || m_LitProbesSky.srvIndex < 0 ||
        m_LitProbesSun.srvIndex < 0 || m_Meta.srvIndex < 0)
        return false;

    for (uint32_t i = 0; i < count; ++i)
    {
        if (probeIndices[i] >= m_ProbeCount)
            return false;
    }

    if (!EnsureProbeIrradianceBuffers(device, m_ProbeIrradianceIndices, m_ProbeIrradianceIndexUpload,
                                      m_ProbeIrradianceOut, m_ProbeIrradianceReadback))
        return false;
    if (!m_ProbeIrradianceIndexUpload.cpuPtr || m_ProbeIrradianceIndices.srvIndex < 0 ||
        m_ProbeIrradianceOut.uavIndex < 0)
        return false;

    const UINT64 indexBytes = (UINT64)count * sizeof(uint32_t);
    memcpy(m_ProbeIrradianceIndexUpload.cpuPtr, probeIndices, (size_t)indexBytes);
    m_ProbeIrradianceIndices.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeIrradianceIndices.resource.Get(), 0,
                              m_ProbeIrradianceIndexUpload.resource.Get(), 0, indexBytes);
    m_ProbeIrradianceIndices.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    m_LitProbes.Transition(cmdList, shaderRead);
    m_LitProbesSky.Transition(cmdList, shaderRead);
    m_LitProbesSun.Transition(cmdList, shaderRead);
    m_Meta.Transition(cmdList, shaderRead);
    if (m_SkyVisBinsValid && m_SkyVisBins.resource)
        m_SkyVisBins.Transition(cmdList, shaderRead);
    m_ProbeIrradianceOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const bool hasSkyAmbient = m_SkyVisBinsValid &&
        skyMatrixSRVIndex != 0xFFFFFFFFu &&
        GetSkyVisBinsSRVIndex() != kSkyVisBinsNoSRV;

    BakedGIProbeIrradianceParams p = {};
    p.probeCount = count;
    p.indexSRVIdx = (uint32_t)m_ProbeIrradianceIndices.srvIndex;
    p.outUAVIdx = (uint32_t)m_ProbeIrradianceOut.uavIndex;
    p.litSRVIdx = (uint32_t)m_LitProbes.srvIndex;
    p.litSkySRVIdx = (uint32_t)m_LitProbesSky.srvIndex;
    p.litSunSRVIdx = (uint32_t)m_LitProbesSun.srvIndex;
    p.metaSRVIdx = (uint32_t)m_Meta.srvIndex;
    p.visBinsSRVIdx = hasSkyAmbient ? GetSkyVisBinsSRVIndex() : kSkyVisBinsNoSRV;
    p.ambientMatrixSRVIdx = hasSkyAmbient ? skyMatrixSRVIndex : 0xFFFFFFFFu;

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIProbeIrradianceParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ProbeIrradiancePSO.Get());
    cmdList->Dispatch((count + 63u) / 64u, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ProbeIrradianceOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_ProbeIrradianceOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ProbeIrradianceReadback.Get(), 0,
                              m_ProbeIrradianceOut.resource.Get(), 0,
                              (UINT64)count * sizeof(BakedGIProbeIrradianceRecord));
    m_ProbeIrradianceOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Restore the post-fold / post-bake states the runtime path expects.
    m_LitProbes.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_LitProbesSky.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_LitProbesSun.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadProbeIrradianceReadback(uint32_t count, std::vector<ProbeIrradianceSample>& out) const
{
    out.clear();
    if (!m_ProbeIrradianceReadback || count == 0u || count > kMaxProbeIrradianceReads)
        return false;

    BakedGIProbeIrradianceRecord* recs = nullptr;
    if (FAILED(m_ProbeIrradianceReadback->Map(0, nullptr, reinterpret_cast<void**>(&recs))))
        return false;

    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const BakedGIProbeIrradianceRecord& rec = recs[i];
        ProbeIrradianceSample sample;
        sample.index = rec.index;
        sample.valid = rec.valid != 0u;
        sample.litTotalDC[0] = rec.litTotalDC.x;
        sample.litTotalDC[1] = rec.litTotalDC.y;
        sample.litTotalDC[2] = rec.litTotalDC.z;
        sample.litSkyDC[0] = rec.litSkyDC.x;
        sample.litSkyDC[1] = rec.litSkyDC.y;
        sample.litSkyDC[2] = rec.litSkyDC.z;
        sample.litSunDC[0] = rec.litSunDC.x;
        sample.litSunDC[1] = rec.litSunDC.y;
        sample.litSunDC[2] = rec.litSunDC.z;
        sample.skyAmbientDC[0] = rec.skyAmbientDC.x;
        sample.skyAmbientDC[1] = rec.skyAmbientDC.y;
        sample.skyAmbientDC[2] = rec.skyAmbientDC.z;
        sample.irradianceLum = rec.irradianceLum;
        sample.skyVisOpenMean = rec.skyVisOpenMean;
        out.push_back(sample);
    }
    m_ProbeIrradianceReadback->Unmap(0, nullptr);
    return true;
}

namespace
{
    bool EnsureProbeDirectionalBuffers(ID3D12Device* device, GPUBuffer& indices, GPUBuffer& upload,
                                       GPUBuffer& output, Microsoft::WRL::ComPtr<ID3D12Resource>& readback)
    {
        if (!device)
            return false;
        if (indices.resource && upload.resource && output.resource && readback)
            return true;

        if (!CreateStructuredBuffer(indices, sizeof(uint32_t), BakedGI::kMaxProbeDirectionalReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                    "SB_BakedGIProbeDirectionalIdx") ||
            !CreateBuffer(upload, (UINT64)BakedGI::kMaxProbeDirectionalReads * sizeof(uint32_t),
                          D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                          "UB_BakedGIProbeDirectionalIdx") ||
            !CreateStructuredBuffer(output, sizeof(BakedGIProbeDirectionalRecord),
                                    BakedGI::kMaxProbeDirectionalReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIProbeDirectionalOut"))
        {
            std::cerr << "[BakedGI] Failed to create the probe-directional buffers" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(
            (UINT64)BakedGI::kMaxProbeDirectionalReads * sizeof(BakedGIProbeDirectionalRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&readback))))
        {
            std::cerr << "[BakedGI] Failed to create the probe-directional readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(readback.Get(), "RB_BakedGIProbeDirectional");
        return true;
    }
}

bool BakedGI::RecordProbeDirectionalReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                             ID3D12RootSignature* rootSignature,
                                             D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                             const uint32_t* probeIndices, uint32_t count,
                                             const float worldNormal[3],
                                             uint32_t skyMatrixSRVIndex)
{
    if (!device || !cmdList || !rootSignature || !m_ProbeDirectionalPSO || !m_Valid)
        return false;
    if (!probeIndices || count == 0u || count > kMaxProbeDirectionalReads || !worldNormal)
        return false;
    if (!m_LitProbesSky.resource || !m_LitProbesSun.resource || !m_Meta.resource)
        return false;
    if (m_LitProbesSky.srvIndex < 0 || m_LitProbesSun.srvIndex < 0 || m_Meta.srvIndex < 0)
        return false;

    for (uint32_t i = 0; i < count; ++i)
    {
        if (probeIndices[i] >= m_ProbeCount)
            return false;
    }

    if (!EnsureProbeDirectionalBuffers(device, m_ProbeDirectionalIndices, m_ProbeDirectionalIndexUpload,
                                       m_ProbeDirectionalOut, m_ProbeDirectionalReadback))
        return false;
    if (!m_ProbeDirectionalIndexUpload.cpuPtr || m_ProbeDirectionalIndices.srvIndex < 0 ||
        m_ProbeDirectionalOut.uavIndex < 0)
        return false;

    const UINT64 indexBytes = (UINT64)count * sizeof(uint32_t);
    memcpy(m_ProbeDirectionalIndexUpload.cpuPtr, probeIndices, (size_t)indexBytes);
    m_ProbeDirectionalIndices.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeDirectionalIndices.resource.Get(), 0,
                              m_ProbeDirectionalIndexUpload.resource.Get(), 0, indexBytes);
    m_ProbeDirectionalIndices.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    m_LitProbesSky.Transition(cmdList, shaderRead);
    m_LitProbesSun.Transition(cmdList, shaderRead);
    m_Meta.Transition(cmdList, shaderRead);
    if (m_SkyVisBinsValid && m_SkyVisBins.resource)
        m_SkyVisBins.Transition(cmdList, shaderRead);
    m_ProbeDirectionalOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const bool hasSkyAmbient = m_SkyVisBinsValid &&
        skyMatrixSRVIndex != 0xFFFFFFFFu &&
        GetSkyVisBinsSRVIndex() != kSkyVisBinsNoSRV;

    BakedGIProbeDirectionalParams p = {};
    p.probeCount = count;
    p.indexSRVIdx = (uint32_t)m_ProbeDirectionalIndices.srvIndex;
    p.outUAVIdx = (uint32_t)m_ProbeDirectionalOut.uavIndex;
    p.litSkySRVIdx = (uint32_t)m_LitProbesSky.srvIndex;
    p.litSunSRVIdx = (uint32_t)m_LitProbesSun.srvIndex;
    p.metaSRVIdx = (uint32_t)m_Meta.srvIndex;
    p.visBinsSRVIdx = hasSkyAmbient ? GetSkyVisBinsSRVIndex() : kSkyVisBinsNoSRV;
    p.ambientMatrixSRVIdx = hasSkyAmbient ? skyMatrixSRVIndex : 0xFFFFFFFFu;
    p.nX = worldNormal[0];
    p.nY = worldNormal[1];
    p.nZ = worldNormal[2];

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIProbeDirectionalParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ProbeDirectionalPSO.Get());
    cmdList->Dispatch((count + 63u) / 64u, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ProbeDirectionalOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_ProbeDirectionalOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ProbeDirectionalReadback.Get(), 0,
                              m_ProbeDirectionalOut.resource.Get(), 0,
                              (UINT64)count * sizeof(BakedGIProbeDirectionalRecord));
    m_ProbeDirectionalOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    m_LitProbesSky.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_LitProbesSun.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadProbeDirectionalReadback(uint32_t count, std::vector<ProbeDirectionalSample>& out) const
{
    out.clear();
    if (!m_ProbeDirectionalReadback || count == 0u || count > kMaxProbeDirectionalReads)
        return false;

    BakedGIProbeDirectionalRecord* recs = nullptr;
    if (FAILED(m_ProbeDirectionalReadback->Map(0, nullptr, reinterpret_cast<void**>(&recs))))
        return false;

    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const BakedGIProbeDirectionalRecord& rec = recs[i];
        ProbeDirectionalSample sample;
        sample.index = rec.index;
        sample.valid = rec.valid != 0u;
        sample.skyBounce[0] = rec.skyBounce.x;
        sample.skyBounce[1] = rec.skyBounce.y;
        sample.skyBounce[2] = rec.skyBounce.z;
        sample.skyBounceLum = rec.skyBounceLum;
        sample.sunBounce[0] = rec.sunBounce.x;
        sample.sunBounce[1] = rec.sunBounce.y;
        sample.sunBounce[2] = rec.sunBounce.z;
        sample.sunBounceLum = rec.sunBounceLum;
        sample.skyAmbient[0] = rec.skyAmbient.x;
        sample.skyAmbient[1] = rec.skyAmbient.y;
        sample.skyAmbient[2] = rec.skyAmbient.z;
        sample.skyAmbientLum = rec.skyAmbientLum;
        sample.total[0] = rec.total.x;
        sample.total[1] = rec.total.y;
        sample.total[2] = rec.total.z;
        sample.totalLum = rec.totalLum;
        sample.totalClamped[0] = rec.totalClamped.x;
        sample.totalClamped[1] = rec.totalClamped.y;
        sample.totalClamped[2] = rec.totalClamped.z;
        sample.totalClampedLum = rec.totalClampedLum;
        sample.skyVisOpenMean = rec.skyVisOpenMean;
        for (uint32_t b = 0; b < 16u; ++b)
        {
            sample.skyVis[b] = rec.skyVis[b];
            sample.skyAmbientBin[b][0] = rec.skyAmbientBin[b].x;
            sample.skyAmbientBin[b][1] = rec.skyAmbientBin[b].y;
            sample.skyAmbientBin[b][2] = rec.skyAmbientBin[b].z;
        }
        out.push_back(sample);
    }
    m_ProbeDirectionalReadback->Unmap(0, nullptr);
    return true;
}

bool BakedGI::RecordReceiverReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                     ID3D12RootSignature* rootSignature,
                                     D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                     const float worldPosition[3], const float worldNormal[3],
                                     const float viewDirection[3])
{
    if (!device || !cmdList || !rootSignature || !m_ReceiverPSO || !m_Valid)
        return false;
    if (!worldPosition || !worldNormal || !viewDirection)
        return false;
    if (!m_LitProbes.resource || !m_Meta.resource || !m_Visibility.resource)
        return false;
    if (m_LitProbes.srvIndex < 0 || m_Meta.srvIndex < 0 || m_Visibility.srvIndex < 0)
        return false;

    if (!m_ReceiverOut.resource)
    {
        if (!CreateStructuredBuffer(m_ReceiverOut, sizeof(BakedGIReceiverRecord), 1,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIReceiverOut"))
        {
            std::cerr << "[BakedGI] Failed to create the receiver output buffer" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(sizeof(BakedGIReceiverRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&m_ReceiverReadback))))
        {
            std::cerr << "[BakedGI] Failed to create the receiver readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(m_ReceiverReadback.Get(), "RB_BakedGIReceiver");
    }
    if (m_ReceiverOut.uavIndex < 0 || !m_ReceiverReadback)
        return false;

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    m_LitProbes.Transition(cmdList, shaderRead);
    m_Meta.Transition(cmdList, shaderRead);
    m_Visibility.Transition(cmdList, shaderRead);
    if (m_ProbeOffsets.resource)
        m_ProbeOffsets.Transition(cmdList, shaderRead);
    if (m_SkyVisBinsValid && m_SkyVisBins.resource)
        m_SkyVisBins.Transition(cmdList, shaderRead);
    m_ReceiverOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    BakedGIReceiverParams p = {};
    p.outUAVIdx = (uint32_t)m_ReceiverOut.uavIndex;
    p.posX = worldPosition[0];
    p.posY = worldPosition[1];
    p.posZ = worldPosition[2];
    p.nX = worldNormal[0];
    p.nY = worldNormal[1];
    p.nZ = worldNormal[2];
    p.vX = viewDirection[0];
    p.vY = viewDirection[1];
    p.vZ = viewDirection[2];

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIReceiverParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ReceiverPSO.Get());
    cmdList->Dispatch(1, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ReceiverOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_ReceiverOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ReceiverReadback.Get(), 0, m_ReceiverOut.resource.Get(), 0,
                              sizeof(BakedGIReceiverRecord));
    m_ReceiverOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    m_LitProbes.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadReceiverReadback(ReceiverSample& out) const
{
    out = {};
    if (!m_ReceiverReadback)
        return false;

    BakedGIReceiverRecord* rec = nullptr;
    if (FAILED(m_ReceiverReadback->Map(0, nullptr, reinterpret_cast<void**>(&rec))))
        return false;

    out.biasedPosition[0] = rec->biasedPos.x;
    out.biasedPosition[1] = rec->biasedPos.y;
    out.biasedPosition[2] = rec->biasedPos.z;
    out.cell[0] = rec->cellX;
    out.cell[1] = rec->cellY;
    out.cell[2] = rec->cellZ;
    out.probeIndex[0] = rec->probe0;
    out.probeIndex[1] = rec->probe1;
    out.probeIndex[2] = rec->probe2;
    out.probeIndex[3] = rec->probe3;
    out.probeIndex[4] = rec->probe4;
    out.probeIndex[5] = rec->probe5;
    out.probeIndex[6] = rec->probe6;
    out.probeIndex[7] = rec->probe7;
    out.tier = rec->tier;
    out.irradiance[0] = rec->irradiance.x;
    out.irradiance[1] = rec->irradiance.y;
    out.irradiance[2] = rec->irradiance.z;
    out.irradianceLum = rec->irradianceLum;
    m_ReceiverReadback->Unmap(0, nullptr);
    return true;
}

bool BakedGI::RecordReceiverWeightsReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                            ID3D12RootSignature* rootSignature,
                                            D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                            const float worldPosition[3], const float worldNormal[3],
                                            const float viewDirection[3])
{
    if (!device || !cmdList || !rootSignature || !m_ReceiverWeightsPSO || !m_Valid)
        return false;
    if (!worldPosition || !worldNormal || !viewDirection)
        return false;
    if (!m_LitProbes.resource || !m_Meta.resource || !m_Visibility.resource)
        return false;
    if (m_LitProbes.srvIndex < 0 || m_Meta.srvIndex < 0 || m_Visibility.srvIndex < 0)
        return false;

    if (!m_ReceiverWeightsOut.resource)
    {
        if (!CreateStructuredBuffer(m_ReceiverWeightsOut, sizeof(BakedGIReceiverWeightsRecord), 1,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIReceiverWeightsOut"))
        {
            std::cerr << "[BakedGI] Failed to create the receiver weights output buffer" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(sizeof(BakedGIReceiverWeightsRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&m_ReceiverWeightsReadback))))
        {
            std::cerr << "[BakedGI] Failed to create the receiver weights readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(m_ReceiverWeightsReadback.Get(), "RB_BakedGIReceiverWeights");
    }
    if (m_ReceiverWeightsOut.uavIndex < 0 || !m_ReceiverWeightsReadback)
        return false;

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    m_LitProbes.Transition(cmdList, shaderRead);
    m_Meta.Transition(cmdList, shaderRead);
    m_Visibility.Transition(cmdList, shaderRead);
    if (m_ProbeOffsets.resource)
        m_ProbeOffsets.Transition(cmdList, shaderRead);
    if (m_SkyVisBinsValid && m_SkyVisBins.resource)
        m_SkyVisBins.Transition(cmdList, shaderRead);
    m_ReceiverWeightsOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    BakedGIReceiverParams p = {};
    p.outUAVIdx = (uint32_t)m_ReceiverWeightsOut.uavIndex;
    p.posX = worldPosition[0];
    p.posY = worldPosition[1];
    p.posZ = worldPosition[2];
    p.nX = worldNormal[0];
    p.nY = worldNormal[1];
    p.nZ = worldNormal[2];
    p.vX = viewDirection[0];
    p.vY = viewDirection[1];
    p.vZ = viewDirection[2];

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIReceiverParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ReceiverWeightsPSO.Get());
    cmdList->Dispatch(1, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ReceiverWeightsOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_ReceiverWeightsOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ReceiverWeightsReadback.Get(), 0, m_ReceiverWeightsOut.resource.Get(), 0,
                              sizeof(BakedGIReceiverWeightsRecord));
    m_ReceiverWeightsOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    m_LitProbes.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadReceiverWeightsReadback(ReceiverWeightsSample& out) const
{
    out = {};
    if (!m_ReceiverWeightsReadback)
        return false;

    BakedGIReceiverWeightsRecord* rec = nullptr;
    if (FAILED(m_ReceiverWeightsReadback->Map(0, nullptr, reinterpret_cast<void**>(&rec))))
        return false;

    out.biasedPosition[0] = rec->biasedPos.x;
    out.biasedPosition[1] = rec->biasedPos.y;
    out.biasedPosition[2] = rec->biasedPos.z;
    out.cell[0] = rec->cellX;
    out.cell[1] = rec->cellY;
    out.cell[2] = rec->cellZ;
    out.tier = rec->tier;
    out.visCheck = rec->visCheck;
    out.sumTri = rec->sumTri;
    out.sumBF = rec->sumBF;
    out.sumFull = rec->sumFull;
    out.wsum = rec->wsum;
    out.irradiance[0] = rec->irradiance.x;
    out.irradiance[1] = rec->irradiance.y;
    out.irradiance[2] = rec->irradiance.z;
    out.irradianceLum = rec->irradianceLum;
    out.irradianceUnclamped[0] = rec->irradianceUnclamped.x;
    out.irradianceUnclamped[1] = rec->irradianceUnclamped.y;
    out.irradianceUnclamped[2] = rec->irradianceUnclamped.z;
    for (uint32_t k = 0; k < 8u; ++k)
    {
        const BakedGIReceiverWeightRow& src = rec->rows[k];
        ReceiverWeightRow& dst = out.rows[k];
        dst.probeIndex = src.probeIndex;
        dst.cell[0] = src.cellX;
        dst.cell[1] = src.cellY;
        dst.cell[2] = src.cellZ;
        dst.valid = src.valid != 0u;
        dst.sampledMoments = src.sampledMoments != 0u;
        dst.worldPosition[0] = src.worldPos.x;
        dst.worldPosition[1] = src.worldPos.y;
        dst.worldPosition[2] = src.worldPos.z;
        dst.offset[0] = src.offset.x;
        dst.offset[1] = src.offset.y;
        dst.offset[2] = src.offset.z;
        dst.dist = src.dist;
        dst.trilinear = src.trilinear;
        dst.wTri = src.wTri;
        dst.backface = src.backface;
        dst.wBF = src.wBF;
        dst.momentMean = src.momentMean;
        dst.momentMeanSq = src.momentMeanSq;
        dst.variance = src.variance;
        dst.chebyshev = src.chebyshev;
        dst.wFull = src.wFull;
        dst.selectedWeight = src.selectedWeight;
        dst.normalizedWeight = src.normalizedWeight;
        dst.signedIrradiance[0] = src.signedIrradiance.x;
        dst.signedIrradiance[1] = src.signedIrradiance.y;
        dst.signedIrradiance[2] = src.signedIrradiance.z;
    }
    m_ReceiverWeightsReadback->Unmap(0, nullptr);
    return true;
}

uint32_t BakedGI::GetProbeIndexLabelSRVIndex() const
{
    if (!m_ProbeIndexLabels.resource || m_ProbeIndexLabels.srvIndex < 0)
        return kProbeIndexLabelNoSRV;
    return (uint32_t)m_ProbeIndexLabels.srvIndex;
}

void BakedGI::RecordProbeIndexLabelUpload(ID3D12GraphicsCommandList* cmdList)
{
    if (!cmdList || !m_ProbeIndexLabelsDirty || !m_ProbeIndexLabels.resource || !m_ProbeIndexLabelUpload.cpuPtr)
        return;
    const uint32_t n = (uint32_t)m_ProbeIndexLabelsCPU.size();
    if (n == 0u || n > kMaxProbeIndexLabels)
    {
        m_ProbeIndexLabelsDirty = false;
        return;
    }
    const UINT64 bytes = (UINT64)n * sizeof(uint32_t);
    memcpy(m_ProbeIndexLabelUpload.cpuPtr, m_ProbeIndexLabelsCPU.data(), (size_t)bytes);
    m_ProbeIndexLabels.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeIndexLabels.resource.Get(), 0,
                              m_ProbeIndexLabelUpload.resource.Get(), 0, bytes);
    m_ProbeIndexLabels.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    m_ProbeIndexLabelsDirty = false;
}

void BakedGI::RecordProbeIndexLabels(ID3D12GraphicsCommandList* cmdList,
                                     ID3D12RootSignature* rootSignature,
                                     D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                     uint32_t dataUAVIdx, uint32_t glyphSRVIdx, float fontSize,
                                     uint32_t backbufferWidth, uint32_t backbufferHeight)
{
    const uint32_t n = (uint32_t)m_ProbeIndexLabelsCPU.size();
    if (!cmdList || !rootSignature || !m_ProbeIndexLabelPSO || !m_Valid ||
        n == 0u || n > kMaxProbeIndexLabels ||
        !m_ProbeIndexLabels.resource || !m_Meta.resource)
        return;

    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    if (m_ProbeOffsets.resource)
        m_ProbeOffsets.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_ProbeIndexLabels.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    BakedGIProbeIndexLabelParams params = {};
    params.DataUAVIdx        = dataUAVIdx;
    params.GlyphSRVIdx       = glyphSRVIdx;
    params.FontSize          = fontSize;
    params.BackbufferWidth   = (float)backbufferWidth;
    params.BackbufferHeight  = (float)backbufferHeight;
    params.LabelCount        = n;
    params.MetaSRVIdx        = (uint32_t)m_Meta.srvIndex;
    params.ProbeIndexSRVIdx  = GetProbeIndexLabelSRVIndex();

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIProbeIndexLabelParams) / 4, &params, 0);
    cmdList->SetPipelineState(m_ProbeIndexLabelPSO.Get());
    cmdList->Dispatch((n + 63u) / 64u, 1, 1);

    // Partial rebake writes meta as a UAV and does not transition first.
    // Leave the buffer in the post-bake UAV state.
    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

// Debug-only capture, created on the dispatch path only: the term snapshots and
// the folded per-probe response balls that the "Efb Contribution" view reads.
//
// SIZING. One snapshot is a whole transport table: probeCount x 16 x 9 float4,
// 2304 B for each probe (about 27 MB at 11,616 probes, 50 MB at 21,952). The
// kIterSnapshotCount = kBakeIterations - 1 snapshots plus kBakeIterations balls
// (144 B for each probe — the ball is a per-probe SH9) is the whole cost, and it
// is what the view costs when it is never opened. It is paid on a bake, which is
// a user action, not on the frame path.
//
// The GPUBuffer structs are deliberately NOT reset first. CreateStructuredBuffer
// reuses an existing descriptor slot when it has one, so a re-bake replaces the
// resource without consuming a fresh SRV/UAV pair from a heap that has no free —
// the pattern the ray-debug buffer documents in RecordRayDebug.
bool BakedGI::CreateIterationBuffers()
{
    // The snapshots hold the MONOCHROME sky table's format (scalar records).
    const uint64_t responseElems = (uint64_t)m_ProbeCount * kDirections * kResponseFloats;

    for (uint32_t s = 0; s < kIterSnapshotCount; ++s)
    {
        char name[48];
        snprintf(name, sizeof(name), "SB_BakedGIResponseIter%u", s);
        // COPY_DEST: these buffers only ever receive a CopyBufferRegion during
        // the bake, and the fold pass transitions them for its SRV read.
        if (!CreateStructuredBuffer(m_ResponseIter[s], sizeof(float), responseElems,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, name))
        {
            std::cerr << "[BakedGI] Failed to create the term snapshot " << s << std::endl;
            return false;
        }
    }

    for (uint32_t t = 0; t < kBakeIterations; ++t)
    {
        char name[48];
        snprintf(name, sizeof(name), "SB_BakedGIEfbBall%u", t);
        if (!CreateStructuredBuffer(m_EfbBall[t], sizeof(float) * 4, (uint64_t)m_ProbeCount * kEfbBallFloat4s,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, name))
        {
            std::cerr << "[BakedGI] Failed to create the response ball " << t << std::endl;
            return false;
        }
    }
    return true;
}

void BakedGI::SnapshotResponseTable(ID3D12GraphicsCommandList* cmdList, uint32_t src, uint32_t snapshot)
{
    GPUBuffer& source = m_Response[src];
    GPUBuffer& dest   = m_ResponseIter[snapshot];
    // The sky table's MONOCHROME format: 9 scalars per record.
    const UINT64 bytes = (UINT64)m_ProbeCount * kDirections * kResponseFloats * 4u;

    // The source is in UNORDERED_ACCESS (the bake dispatch wrote it), the
    // destination in COPY_DEST (CreationIterationBuffers). Round-trip the source
    // so the next transport iteration still finds the state it expects — the same
    // record-copy-record shape as the ray-debug dump's stored-table copy.
    source.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(dest.resource.Get(), 0, source.resource.Get(), 0, bytes);
    source.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

void BakedGI::TransitionEfbBallsForRead(ID3D12GraphicsCommandList* cmdList)
{
    if (!cmdList)
        return;
    // See TransitionRayDebugForRead for why this sits at the read site and not in
    // the bake: every bake builds NEW resources (CreateIterationBuffers calls
    // CreateCommittedResource), so the state tracker cannot go stale between
    // bakes, and GPUResource::Transition makes the call free after the first.
    for (uint32_t t = 0; t < kBakeIterations; ++t)
        m_EfbBall[t].Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // The view's single-direction mode reads the TRANSPORT TABLES, not the balls:
    // one direction cannot be recovered from a 16-direction sum. The bake leaves
    // them tracked as UNORDERED_ACCESS and reads them as SRVs behind a UAV barrier
    // alone — the convention RecordBake documents at :373-374, which is fine for a
    // compute read on the bake's own list. This read happens on a LATER FRAME and
    // from the VERTEX stage, so the read site takes the real barrier rather than
    // inheriting that assumption. Transition guards the change, so this costs one
    // barrier per bake, not one per frame.
    for (uint32_t s = 0; s < kIterSnapshotCount; ++s)
        m_ResponseIter[s].Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    m_Response[m_FinalResponse].Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}


void BakedGI::RecordUpdate(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSignature,
                           D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                           const DirectX::XMFLOAT3& sunIrradiance, float hour,
                           uint32_t singleProbeIndex)
{
    if (!m_Valid || !m_UpdatePSO)
        return;
    const bool singleProbe = (singleProbeIndex != kSingleProbeNone);
    if (singleProbe && singleProbeIndex >= m_ProbeCount)
        return;

    BakedGIUpdateParams p = {};
    p.sunIrradianceX = sunIrradiance.x;
    p.sunIrradianceY = sunIrradiance.y;
    p.sunIrradianceZ = sunIrradiance.z;
    // The sun input is the hour. The fold picks the two baked states that bracket
    // it, so no live direction reaches the shader.
    p.hour               = hour;
    p.sunResponseSRVIdx  = GetUpdateSunResponseSRVIndex();
    if (p.sunResponseSRVIdx == 0u)
    {
        // No sun table: the fold would read descriptor 0 through the wrong view.
        // Report and leave the lit buffer alone rather than write garbage.
        std::cerr << "[BakedGI] hour-state fold requested with no sun table — skipped"
                  << std::endl;
        return;
    }
    p.responseSRVIdx = GetUpdateResponseSRVIndex();
    p.metaSRVIdx      = (uint32_t)m_Meta.srvIndex;
    p.litUAVIdx       = (uint32_t)m_LitProbes.uavIndex;
    p.litSkyUAVIdx    = (uint32_t)m_LitProbesSky.uavIndex;
    p.litSunUAVIdx     = (uint32_t)m_LitProbesSun.uavIndex;
    p.gridMinX = m_GridMin.x; p.gridMinY = m_GridMin.y; p.gridMinZ = m_GridMin.z;
    p.spacing  = m_Spacing;
    p.dimX = m_DimX; p.dimY = m_DimY; p.dimZ = m_DimZ;
    p.singleProbeIndex = singleProbeIndex;

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIUpdateParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_UpdatePSO.Get());
    if (singleProbe)
        cmdList->Dispatch(1, 1, 1);
    else
        cmdList->Dispatch((m_ProbeCount + 63) / 64, 1, 1);

    D3D12_RESOURCE_BARRIER barriers[3] = {
        CD3DX12_RESOURCE_BARRIER::UAV(m_LitProbes.resource.Get()),
        CD3DX12_RESOURCE_BARRIER::UAV(m_LitProbesSky.resource.Get()),
        CD3DX12_RESOURCE_BARRIER::UAV(m_LitProbesSun.resource.Get()),
    };
    cmdList->ResourceBarrier(3, barriers);
}

namespace
{
    bool EnsureProbeGeometryBuffers(ID3D12Device* device, GPUBuffer& indices, GPUBuffer& upload,
                                    GPUBuffer& output, GPUBuffer& rayOutput,
                                    Microsoft::WRL::ComPtr<ID3D12Resource>& readback,
                                    Microsoft::WRL::ComPtr<ID3D12Resource>& rayReadback)
    {
        if (!device)
            return false;
        if (indices.resource && upload.resource && output.resource && rayOutput.resource &&
            readback && rayReadback)
            return true;

        const uint32_t rayCount = BakedGI::kMaxProbeGeometryRayReads * BakedGI::kClassifyRayInstances;
        if (!CreateStructuredBuffer(indices, sizeof(uint32_t), BakedGI::kMaxProbeGeometryReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                    "SB_BakedGIProbeGeometryIdx") ||
            !CreateBuffer(upload, (UINT64)BakedGI::kMaxProbeGeometryReads * sizeof(uint32_t),
                          D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                          "UB_BakedGIProbeGeometryIdx") ||
            !CreateStructuredBuffer(output, sizeof(BakedGIProbeGeometryRecord),
                                    BakedGI::kMaxProbeGeometryReads,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIProbeGeometryOut") ||
            !CreateStructuredBuffer(rayOutput, sizeof(BakedGIProbeGeometryRay), rayCount,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIProbeGeometryRays"))
        {
            std::cerr << "[BakedGI] Failed to create the probe-geometry buffers" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(
            (UINT64)BakedGI::kMaxProbeGeometryReads * sizeof(BakedGIProbeGeometryRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&readback))))
        {
            std::cerr << "[BakedGI] Failed to create the probe-geometry readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(readback.Get(), "RB_BakedGIProbeGeometry");

        D3D12_RESOURCE_DESC rayDesc = CD3DX12_RESOURCE_DESC::Buffer(
            (UINT64)rayCount * sizeof(BakedGIProbeGeometryRay));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &rayDesc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&rayReadback))))
        {
            std::cerr << "[BakedGI] Failed to create the probe-geometry ray readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(rayReadback.Get(), "RB_BakedGIProbeGeometryRays");
        return true;
    }
}

bool BakedGI::RecordProbeGeometryReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                          ID3D12RootSignature* rootSignature,
                                          D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                          D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                                          D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                                          D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                                          D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                                          D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                                          const uint32_t* probeIndices, uint32_t count,
                                          bool includeRays)
{
    if (!device || !cmdList || !rootSignature || !m_ProbeGeometryPSO || !m_Valid)
        return false;
    if (!probeIndices || count == 0u || count > kMaxProbeGeometryReads)
        return false;
    if (includeRays && count > kMaxProbeGeometryRayReads)
        return false;
    if (!m_Meta.resource || m_Meta.srvIndex < 0)
        return false;
    if (tlasAddress == 0 || materialsAddress == 0 || drawNodesAddress == 0 ||
        indicesAddress == 0 || verticesAddress == 0)
        return false;

    for (uint32_t i = 0; i < count; ++i)
    {
        if (probeIndices[i] >= m_ProbeCount)
            return false;
    }

    if (!EnsureProbeGeometryBuffers(device, m_ProbeGeometryIndices, m_ProbeGeometryIndexUpload,
                                    m_ProbeGeometryOut, m_ProbeGeometryRayOut,
                                    m_ProbeGeometryReadback, m_ProbeGeometryRayReadback))
        return false;
    if (!m_ProbeGeometryIndexUpload.cpuPtr || m_ProbeGeometryIndices.srvIndex < 0 ||
        m_ProbeGeometryOut.uavIndex < 0 || m_ProbeGeometryRayOut.uavIndex < 0)
        return false;

    RecordProbeOffsetUpload(cmdList);

    const UINT64 indexBytes = (UINT64)count * sizeof(uint32_t);
    memcpy(m_ProbeGeometryIndexUpload.cpuPtr, probeIndices, (size_t)indexBytes);
    m_ProbeGeometryIndices.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeGeometryIndices.resource.Get(), 0,
                              m_ProbeGeometryIndexUpload.resource.Get(), 0, indexBytes);
    m_ProbeGeometryIndices.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    m_Meta.Transition(cmdList, shaderRead);
    if (m_ProbeOffsets.resource)
        m_ProbeOffsets.Transition(cmdList, shaderRead);
    m_ProbeGeometryOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (includeRays)
        m_ProbeGeometryRayOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    BakedGIProbeGeometryParams p = {};
    p.probeCount = count;
    p.indexSRVIdx = (uint32_t)m_ProbeGeometryIndices.srvIndex;
    p.outUAVIdx = (uint32_t)m_ProbeGeometryOut.uavIndex;
    p.rayOutUAVIdx = (uint32_t)m_ProbeGeometryRayOut.uavIndex;
    p.metaSRVIdx = (uint32_t)m_Meta.srvIndex;
    p.probeOffsetSRVIdx = GetProbeOffsetSRVIndex();
    p.includeRays = includeRays ? 1u : 0u;
    p.gridMinX = m_GridMin.x;
    p.gridMinY = m_GridMin.y;
    p.gridMinZ = m_GridMin.z;
    p.spacing = m_Spacing;
    p.dimX = m_DimX;
    p.dimY = m_DimY;
    p.dimZ = m_DimZ;

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIProbeGeometryParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ProbeGeometryPSO.Get());
    cmdList->Dispatch((count + 63u) / 64u, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ProbeGeometryOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);
    if (includeRays)
    {
        D3D12_RESOURCE_BARRIER rayUav = CD3DX12_RESOURCE_BARRIER::UAV(m_ProbeGeometryRayOut.resource.Get());
        cmdList->ResourceBarrier(1, &rayUav);
    }

    m_ProbeGeometryOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ProbeGeometryReadback.Get(), 0, m_ProbeGeometryOut.resource.Get(), 0,
                              (UINT64)count * sizeof(BakedGIProbeGeometryRecord));
    m_ProbeGeometryOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (includeRays)
    {
        m_ProbeGeometryRayOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmdList->CopyBufferRegion(m_ProbeGeometryRayReadback.Get(), 0,
                                  m_ProbeGeometryRayOut.resource.Get(), 0,
                                  (UINT64)count * BakedGI::kClassifyRayInstances *
                                      sizeof(BakedGIProbeGeometryRay));
        m_ProbeGeometryRayOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    m_Meta.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadProbeGeometryReadback(uint32_t count, bool includeRays,
                                        std::vector<ProbeGeometrySample>& out) const
{
    out.clear();
    if (!m_ProbeGeometryReadback || count == 0u || count > kMaxProbeGeometryReads)
        return false;
    if (includeRays && (!m_ProbeGeometryRayReadback || count > kMaxProbeGeometryRayReads))
        return false;

    BakedGIProbeGeometryRecord* recs = nullptr;
    if (FAILED(m_ProbeGeometryReadback->Map(0, nullptr, reinterpret_cast<void**>(&recs))))
        return false;

    BakedGIProbeGeometryRay* rays = nullptr;
    if (includeRays &&
        FAILED(m_ProbeGeometryRayReadback->Map(0, nullptr, reinterpret_cast<void**>(&rays))))
    {
        m_ProbeGeometryReadback->Unmap(0, nullptr);
        return false;
    }

    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const BakedGIProbeGeometryRecord& rec = recs[i];
        ProbeGeometrySample sample;
        sample.index = rec.index;
        sample.cell[0] = rec.cellX;
        sample.cell[1] = rec.cellY;
        sample.cell[2] = rec.cellZ;
        sample.latticePosition[0] = rec.latticePos.x;
        sample.latticePosition[1] = rec.latticePos.y;
        sample.latticePosition[2] = rec.latticePos.z;
        sample.offset[0] = rec.offset.x;
        sample.offset[1] = rec.offset.y;
        sample.offset[2] = rec.offset.z;
        sample.offsetLength = rec.offsetLength;
        sample.worldPosition[0] = rec.worldPos.x;
        sample.worldPosition[1] = rec.worldPos.y;
        sample.worldPosition[2] = rec.worldPos.z;
        sample.storedMeta = rec.storedMeta;
        sample.storedValid = rec.storedValid != 0u;
        sample.storedDeadBackface = rec.storedDeadBackface != 0u;
        sample.backfaceCount = rec.backfaceCount;
        sample.frontfaceCount = rec.frontfaceCount;
        sample.missCount = rec.missCount;
        sample.replayValid = rec.replayValid != 0u;
        sample.validityMatch = rec.validityMatch != 0u;
        sample.clearance[0] = rec.clearancePosX;
        sample.clearance[1] = rec.clearanceNegX;
        sample.clearance[2] = rec.clearancePosY;
        sample.clearance[3] = rec.clearanceNegY;
        sample.clearance[4] = rec.clearancePosZ;
        sample.clearance[5] = rec.clearanceNegZ;
        sample.clearanceOpenMask = rec.clearanceOpenMask;
        sample.minClearance = rec.minClearance;
        sample.minClearanceOpen = rec.minClearanceOpen != 0u;
        if (includeRays && rays)
        {
            for (uint32_t r = 0; r < kClassifyRayInstances; ++r)
            {
                const BakedGIProbeGeometryRay& src = rays[i * kClassifyRayInstances + r];
                sample.rays[r].dir[0] = src.dir.x;
                sample.rays[r].dir[1] = src.dir.y;
                sample.rays[r].dir[2] = src.dir.z;
                sample.rays[r].hitT = src.hitT;
                sample.rays[r].status = src.status;
                sample.rays[r].instance = src.instance;
                sample.rays[r].primitive = src.primitive;
            }
        }
        out.push_back(sample);
    }

    if (includeRays)
        m_ProbeGeometryRayReadback->Unmap(0, nullptr);
    m_ProbeGeometryReadback->Unmap(0, nullptr);
    return true;
}

namespace
{
    bool EnsureProbeOffsetEvalBuffers(ID3D12Device* device, GPUBuffer& offsets, GPUBuffer& upload,
                                      GPUBuffer& output, Microsoft::WRL::ComPtr<ID3D12Resource>& readback)
    {
        if (!device)
            return false;
        if (offsets.resource && upload.resource && output.resource && readback)
            return true;

        const uint32_t evalCap = BakedGI::kMaxProbeOffsetCandidates + 1u;
        if (!CreateStructuredBuffer(offsets, sizeof(float) * 4, evalCap,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                                    "SB_BakedGIProbeOffsetEval") ||
            !CreateBuffer(upload, (UINT64)evalCap * sizeof(float) * 4,
                          D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false,
                          "UB_BakedGIProbeOffsetEval") ||
            !CreateStructuredBuffer(output, sizeof(BakedGIProbeOffsetEvalRecord), evalCap,
                                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    "SB_BakedGIProbeOffsetEvalOut"))
        {
            std::cerr << "[BakedGI] Failed to create the probe-offset eval buffers" << std::endl;
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(
            (UINT64)evalCap * sizeof(BakedGIProbeOffsetEvalRecord));
        if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&readback))))
        {
            std::cerr << "[BakedGI] Failed to create the probe-offset eval readback buffer" << std::endl;
            return false;
        }
        GraphicsHelper::SetObjectName(readback.Get(), "RB_BakedGIProbeOffsetEval");
        return true;
    }
}

bool BakedGI::RecordProbeOffsetEvalReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                            ID3D12RootSignature* rootSignature,
                                            D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                            D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                                            D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                                            D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                                            D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                                            D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                                            uint32_t probeIndex,
                                            const float* offsets, uint32_t evalCount,
                                            const float* receiverPosition,
                                            const float* receiverNormal)
{
    if (!device || !cmdList || !rootSignature || !m_ProbeOffsetEvalPSO || !m_Valid)
        return false;
    if (!offsets || evalCount == 0u || evalCount > (kMaxProbeOffsetCandidates + 1u))
        return false;
    if (probeIndex >= m_ProbeCount)
        return false;
    if (tlasAddress == 0 || materialsAddress == 0 || drawNodesAddress == 0 ||
        indicesAddress == 0 || verticesAddress == 0)
        return false;

    if (!EnsureProbeOffsetEvalBuffers(device, m_ProbeOffsetEvalOffsets, m_ProbeOffsetEvalUpload,
                                      m_ProbeOffsetEvalOut, m_ProbeOffsetEvalReadback))
        return false;
    if (!m_ProbeOffsetEvalUpload.cpuPtr || m_ProbeOffsetEvalOffsets.srvIndex < 0 ||
        m_ProbeOffsetEvalOut.uavIndex < 0)
        return false;

    DirectX::XMFLOAT4 packed[kMaxProbeOffsetCandidates + 1u] = {};
    for (uint32_t i = 0; i < evalCount; ++i)
    {
        packed[i].x = offsets[i * 3u + 0u];
        packed[i].y = offsets[i * 3u + 1u];
        packed[i].z = offsets[i * 3u + 2u];
        packed[i].w = 0.0f;
    }
    const UINT64 offsetBytes = (UINT64)evalCount * sizeof(DirectX::XMFLOAT4);
    memcpy(m_ProbeOffsetEvalUpload.cpuPtr, packed, (size_t)offsetBytes);
    m_ProbeOffsetEvalOffsets.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList->CopyBufferRegion(m_ProbeOffsetEvalOffsets.resource.Get(), 0,
                              m_ProbeOffsetEvalUpload.resource.Get(), 0, offsetBytes);
    m_ProbeOffsetEvalOffsets.Transition(cmdList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    m_ProbeOffsetEvalOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    NearbyProbe identity;
    if (!DescribeProbe(probeIndex, identity))
        return false;

    BakedGIProbeOffsetEvalParams p = {};
    p.evalCount = evalCount;
    p.offsetSRVIdx = (uint32_t)m_ProbeOffsetEvalOffsets.srvIndex;
    p.outUAVIdx = (uint32_t)m_ProbeOffsetEvalOut.uavIndex;
    p.skySampleCount = kProbeOffsetSkySamples;
    p.latticeX = m_GridMin.x + (float)identity.cellX * m_Spacing;
    p.latticeY = m_GridMin.y + (float)identity.cellY * m_Spacing;
    p.latticeZ = m_GridMin.z + (float)identity.cellZ * m_Spacing;
    p.spacing = m_Spacing;
    p.currentX = identity.world.x;
    p.currentY = identity.world.y;
    p.currentZ = identity.world.z;
    if (receiverPosition && receiverNormal)
    {
        p.hasReceiver = 1u;
        p.recX = receiverPosition[0];
        p.recY = receiverPosition[1];
        p.recZ = receiverPosition[2];
        p.nX = receiverNormal[0];
        p.nY = receiverNormal[1];
        p.nZ = receiverNormal[2];
    }

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRootShaderResourceView(1, materialsAddress);
    cmdList->SetComputeRootShaderResourceView(2, drawNodesAddress);
    cmdList->SetComputeRootShaderResourceView(3, tlasAddress);
    cmdList->SetComputeRootShaderResourceView(4, indicesAddress);
    cmdList->SetComputeRootShaderResourceView(5, verticesAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(BakedGIProbeOffsetEvalParams) / 4, &p, 0);
    cmdList->SetPipelineState(m_ProbeOffsetEvalPSO.Get());
    cmdList->Dispatch((evalCount + 63u) / 64u, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_ProbeOffsetEvalOut.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_ProbeOffsetEvalOut.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_ProbeOffsetEvalReadback.Get(), 0, m_ProbeOffsetEvalOut.resource.Get(), 0,
                              (UINT64)evalCount * sizeof(BakedGIProbeOffsetEvalRecord));
    m_ProbeOffsetEvalOut.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return true;
}

bool BakedGI::ReadProbeOffsetEvalReadback(uint32_t evalCount, std::vector<ProbeOffsetEvalSample>& out) const
{
    out.clear();
    if (!m_ProbeOffsetEvalReadback || evalCount == 0u ||
        evalCount > (kMaxProbeOffsetCandidates + 1u))
        return false;

    BakedGIProbeOffsetEvalRecord* recs = nullptr;
    if (FAILED(m_ProbeOffsetEvalReadback->Map(0, nullptr, reinterpret_cast<void**>(&recs))))
        return false;

    out.reserve(evalCount);
    for (uint32_t i = 0; i < evalCount; ++i)
    {
        const BakedGIProbeOffsetEvalRecord& rec = recs[i];
        ProbeOffsetEvalSample sample;
        sample.offset[0] = rec.offset.x;
        sample.offset[1] = rec.offset.y;
        sample.offset[2] = rec.offset.z;
        sample.offsetLength = rec.offsetLength;
        sample.worldPosition[0] = rec.worldPos.x;
        sample.worldPosition[1] = rec.worldPos.y;
        sample.worldPosition[2] = rec.worldPos.z;
        sample.distanceMoved = rec.distanceMoved;
        sample.replayValid = rec.replayValid != 0u;
        sample.backfaceCount = rec.backfaceCount;
        sample.frontfaceCount = rec.frontfaceCount;
        sample.missCount = rec.missCount;
        sample.clearance[0] = rec.clearancePosX;
        sample.clearance[1] = rec.clearanceNegX;
        sample.clearance[2] = rec.clearancePosY;
        sample.clearance[3] = rec.clearanceNegY;
        sample.clearance[4] = rec.clearancePosZ;
        sample.clearance[5] = rec.clearanceNegZ;
        sample.clearanceOpenMask = rec.clearanceOpenMask;
        sample.minClearance = rec.minClearance;
        sample.minClearanceOpen = rec.minClearanceOpen != 0u;
        sample.segmentHit = rec.segmentHit != 0u;
        sample.segmentHitT = rec.segmentHitT;
        sample.segmentHitBackface = rec.segmentHitBackface != 0u;
        sample.segmentHitNormal[0] = rec.segmentHitNormal.x;
        sample.segmentHitNormal[1] = rec.segmentHitNormal.y;
        sample.segmentHitNormal[2] = rec.segmentHitNormal.z;
        sample.skySampleCount = rec.skySampleCount;
        sample.skyOpenCount = rec.skyOpenCount;
        sample.skyOpenFraction = rec.skyOpenFraction;
        sample.hasReceiver = rec.hasReceiver != 0u;
        sample.receiverDistance = rec.receiverDistance;
        sample.receiverFacing = rec.receiverFacing;
        sample.receiverVisible = rec.receiverVisible != 0u;
        out.push_back(sample);
    }
    m_ProbeOffsetEvalReadback->Unmap(0, nullptr);
    return true;
}
