#pragma once

#include "Graphics/GraphicsTypes.h"

#include <unordered_map>
#include <vector>

class Model;

// =============================================================================
// BakedGI — probe-based baked GI: uniform probe grid + runtime transport bake.
//
// Exclusive indirect-GI source (either this or ReSTIR GI, never both). The
// bake computes, per probe and per delta direction (16 fibonacci-hemisphere
// dirs), the INDIRECT-ONLY directional-irradiance SH9 response to a unit
// delta light (multi-bounce via a series-expansion ping-pong with exact direct
// light at every trace hit — the retrace-sun discipline). The DIRECT sky
// visibility the fold needs is a separate per-probe SH9 field, projected by the
// same visibility pass that builds the depth moments. Per frame, a cheap update
// pass folds the live sky (cubemap quadrature) and sun (direction-kernel
// interpolation) into a lit-probe buffer. The deferred pass fetches it with a
// DDGI-style weighted blend: trilinear x backface x Chebyshev occlusion from
// per-probe octahedral depth-moment maps (step 3), with the unified self-shadow
// bias. See docs/task017-baked-gi-probe-system-design.md.
// =============================================================================
class BakedGI
{
public:
    static constexpr uint32_t kDirections      = 16; // delta/sky-quadrature directions
    // float4s for each (probe, direction) record: 9 SH9 RGB and nothing else.
    static constexpr uint32_t kResponseFloat4s = 9;  // float4s per SUN record (RGB SH9)
    static constexpr uint32_t kResponseFloats  = 9;  // SCALARS per SKY record (mono SH9,
                                                     // the GoW factorization: 36 B vs 144 B)

    // ---- Equinox hour states: the sun direction set ----
    //
    // The sun is one number: the hour of TRUE SOLAR TIME, where hour 12 is
    // solar noon. The date is fixed at the equinox, so the sun path is a great
    // circle and the arc above the horizon is exactly 180 degrees. Seventeen
    // states cover that arc at 0.75 h (11.25 degree) intervals.
    //
    // An ODD count is required. State 8 is noon. With an even count no state falls
    // at noon, so the scene's authored sun becomes a blend of two bakes instead of
    // one.
    //
    // MUST match BAKED_GI_SUN_STATES and the two spacing constants in
    // BakedGI.hlsli.
    static constexpr uint32_t kSunStates       = 17;
    static constexpr float    kSunStateHour0   = 6.0f;  // state 0 sits at sunrise
    static constexpr float    kSunStateStepHours = 0.75f; // 17 states over 12 hours

    // The scene's authored sun, VERTICAL COMPONENT. This is the source of truth
    // for the latitude, not a transcribed number: at the equinox the noon
    // elevation is 90 - latitude, so this cosine IS cos(latitude), and
    // SunDirectionAtHour derives the latitude from it with acos.
    //
    // Kept in DOUBLE on purpose. acos(0.906106471) = 25.0272791670 degrees, and
    // rounding that to the six decimals the design note prints (25.027279) moves
    // state 8 by 3.5e-9 — above the 1e-9 the authored sun is held to. The double
    // keeps the round trip exact: the state-8 direction is bit-identical to the
    // authored float3.
    static constexpr double   kEquinoxSunY     = 0.906106471;

    // The same latitude in degrees, for display and for the tooltips.
    // Informational only: no math reads this, because the rounded value is not
    // accurate enough to reproduce the authored sun. See kEquinoxSunY.
    static constexpr double   kEquinoxLatitudeDeg = 25.027279;

    static constexpr uint32_t kLitFloat4s     = 9;  // per probe: 9 SH9 RGB
    static constexpr uint32_t kBakeIterations  = 3;  // series-expansion bounces
    static constexpr uint32_t kMaxProbeCount   = 128 * 1024;
    static constexpr uint32_t kMaxDim          = 256; // per-axis grid cap
    static constexpr uint32_t kVisStride       = 18 * 18; // padded (M1, M2) moment texels per probe
    static constexpr uint32_t kVisDispatchX    = 4096;    // visibility-bake dispatch X tile
                                                           // (must match BAKED_GI_VIS_DISPATCH_X)

    // ---- Per-bake-term capture (debug view "Efb Contribution") ----
    // A response ball is a per-probe SH9, so it has the LIT buffer's shape and
    // reuses kLitFloat4s. The capture stores one ball for EACH term
    // (kBakeIterations) but only kBakeIterations - 1 extra transport tables: the
    // LAST term's table IS m_Response[m_FinalResponse], so it is never duplicated.
    static constexpr uint32_t kEfbBallFloat4s    = kLitFloat4s;
    static constexpr uint32_t kIterSnapshotCount = kBakeIterations - 1;
    // "No response ball" sentinel for bakedGIEfbIterSRVIndex and
    // bakedGIEfbBaseSRVIndex. 0 is a legal descriptor index, so it cannot mean
    // "none": the debug view early-outs on this value. The shader spells it
    // BAKED_GI_EFB_NO_SRV (BakedGI_Debug.hlsl) and its comment names this one.
    static constexpr uint32_t kEfbBallNoSRV = 0xFFFFFFFFu;
    // "Fold all 16 directions" for FrameConstants::bakedGIEfbDir. The view's
    // single-direction mode publishes an index in 0..kDirections-1 instead, so the
    // shader's test is "is this a direction index?" and every other value — this
    // one included — means the folded ball. Deliberately NOT 0: direction 0 is a
    // real direction, and a default of 0 would silently un-average it.
    static constexpr uint32_t kEfbDirAll = 0xFFFFFFFFu;

    // ---- RNG seed index (BakedGIBakeParams::seedDir) ----
    // The bake's RNG seed depends on an index, so two passes over the same probe
    // with different indices gather DIFFERENT directions. The sun pass now seeds
    // from the hour STATE, so two adjacent states never share rays: sharing them
    // would make the blend inherit a correlated error instead of averaging two
    // independent draws.
    //
    // This value means "use the thread's own direction", which is what the binned
    // sky transport uses. The shaders spell it with a literal, because they cannot
    // see this file.
    static constexpr uint32_t kSunSeedOwnDir = 0xFFFFFFFFu;

    // ---- Ray-debug tool (debug only, on demand) ----
    // Rays the BAKE traces for each direction. 64 -> 256 on 2026-10-26.
    //
    // Reason: at 64, one bin of probe 7669 held 74.7 percent of the sun red DC,
    // and that bin's whole direct term was ONE gather ray. A 64-ray estimate of
    // the full 4*PI sphere cannot resolve a distant source: the ray stands for
    // 4*PI/64 = 0.196 sr, and the cloth subtends far less. Measured: removing
    // that single ray dropped the probe's sun red from 148.9 to about 79.1.
    //
    // Cost is bake time only. The payload is the same size and the update pass
    // reads the same bytes, so neither memory nor frame time changes.
    // MUST match GATHER_RAYS in BakedGI_Bake.hlsl and BAKE_RAYS in
    // BakedGI_RayDebug.hlsl.
    static constexpr uint32_t kBakeGatherRays = 256;
    // Independent rotations of the 256-ray fibonacci set. Separate dispatches
    // accumulate an exact linear mean, so 8 batches give 2048 rays per record.
    // MUST match GATHER_BATCHES in BakedGI_Bake.hlsl and BAKE_BATCHES in
    // BakedGI_RayDebug.hlsl.
    static constexpr uint32_t kBakeGatherBatches = 8;
    // Ray RECORD slots written for each direction, and the Ray Fan's instance
    // count. Deliberately NOT kBakeGatherRays: this value sizes the debug
    // buffer, and the view cannot show 256 boxes legibly anyway. The debug pass
    // replays every batch and writes only the rays that matter.
    static constexpr uint32_t kDebugGatherRays = 64;
    // float4s for each ray record. rec4 and rec5 carry the hit's IDENTITY
    // (normal, world position, instance index, primitive index), so naming the
    // surface behind a coloured ray needs no offline EvalResponseIndirect replay
    // and no normal inferred from NdotD alone. rec6 and rec7 carry the SECONDARY
    // visibility ray (endpoint or direction, status, distance, instance,
    // primitive), so a white Vhit can be checked instead of trusted.
    // BAKED_GI_RAY_RECORD_F4 (SharedTypes.h) is the ONE definition, and both
    // shader files read it too, so the writer, the viewer and this readback cannot
    // drift.
    static constexpr uint32_t kRayRecordF4   = BAKED_GI_RAY_RECORD_F4; // 8 float4 = 128 B
    static constexpr uint64_t kRayRecordBytes = (uint64_t)kRayRecordF4 * 16u;

    // Float4 index of each record field the CPU readback names. The readout used
    // to spell these as `rec + 8`, `rec + 16`, `rec + 20`; one table here means a
    // stride or field change has one place to land, and a reader can see which
    // float4 it is looking at.
    static constexpr uint32_t kRayRecF4GatherDir  = 0u; // (gdir.xyz, hit distance)
    static constexpr uint32_t kRayRecF4Albedo     = 1u; // (diffAlbedo.rgb, NdotD)
    static constexpr uint32_t kRayRecF4L          = 2u; // (L.rgb, Vhit)
    static constexpr uint32_t kRayRecF4Efb        = 3u; // (Efb.rgb, packed status + 4 * ray)
    static constexpr uint32_t kRayRecF4HitNormal  = 4u; // (hit normal.xyz, instance; -1 = none)
    static constexpr uint32_t kRayRecF4HitPos     = 5u; // (hit world pos.xyz, primitive; -1 = none)
    static constexpr uint32_t kRayRecF4Shadow     = 6u; // (payload.xyz, secondary status)
    static constexpr uint32_t kRayRecF4ShadowInfo = 7u; // (distance, instance, primitive, 0)
    // The re-accumulated table sits after the records in the same buffer, so one
    // UAV serves both outputs. Layout: [records][table], both float4.
    // The record stride is the DEBUG count, which keeps the readback at its
    // current size; the full gather count would add 302,592 B.
    static constexpr uint32_t kRayDebugTableBase = kDirections * kDebugGatherRays * kRayRecordF4;
    static constexpr uint32_t kRayDebugBufF4s    = kRayDebugTableBase + kDirections * kResponseFloat4s;
    static constexpr uint64_t kRayDebugBufBytes  = (uint64_t)kRayDebugBufF4s * 16;
    // The STORED-TABLE region of the readback: a capacity, sized for the
    // largest copy. The re-accumulated table region above keeps the debug
    // buffer's float4 layout (mono values land in channel 0); the stored copy
    // preserves the SOURCE table's own layout — the MONOCHROME sky slice (9
    // floats per record, kRayDebugSkyTableBytes) or ONE RGB sun record (144 B).
    static constexpr uint64_t kRayDebugTableBytes = (uint64_t)kDirections * kResponseFloat4s * 16;
    static constexpr uint64_t kRayDebugSkyTableBytes = (uint64_t)kDirections * kResponseFloats * 4;
    static constexpr uint64_t kRayDebugStoredOff = kRayDebugBufBytes; // stored table copy follows the debug buffer
    static constexpr uint64_t kRayDebugReadbackBytes = kRayDebugBufBytes + kRayDebugTableBytes;

    // ---- Cage Trace (bakedGIDebugView == 9) ----
    // The view's geometry is a FIXED set of thin boxes, so the instance count is
    // a constant: 1 pick->biased segment + 8 biased->cage-probe segments + 8 cage
    // markers + 2 endpoint markers (pick, biased) + 12 cell edges. Must match
    // BAKED_GI_CAGE_INSTANCES (BakedGI_Debug.hlsl, which owns the layout).
    static constexpr uint32_t kCageInstances = 31u;
    // Vertices for each instance: kCubeTris in BakedGI_Debug.hlsl (12 triangles).
    static constexpr uint32_t kCageVertsPerInstance = 36u;

    // ---- Classify Rays (bakedGIDebugView == 13) ----
    // One thin box for each of the 32 classification rays. Must match
    // BAKED_GI_CLASSIFY_RAYS (BakedGI.hlsli) and BAKED_GI_DEBUG_CLASSIFY
    // (BakedGI_Debug.hlsl).
    static constexpr uint32_t kClassifyRayInstances = 32u;

    void CreatePipelines(ID3D12Device* device, ID3D12RootSignature* rootSignature);

    // Records the full bake (grid setup, buffer (re)creation, series
    // iterations) into cmdList. The caller closes/executes/waits — the
    // Renderer::BakeGIProbes wrapper follows the BuildAccelerationStructures
    // reset/record/ExecuteCommandList pattern, so buffers are never in flight
    // when released.
    // How RecordBake initializes the CPU offset shadow after the grid is known.
    // LoadFromDisk is the startup path. PreserveInMemory keeps the current
    // shadow when the grid is unchanged. Zero starts from the lattice.
    enum class ProbeOffsetBakeMode : uint32_t
    {
        Zero = 0,
        PreserveInMemory = 1,
        LoadFromDisk = 2,
    };

    bool RecordBake(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                    ID3D12RootSignature* rootSignature, Model* model,
                    D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                    D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                    D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                    D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                    D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                    D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                    float spacing,
                    ProbeOffsetBakeMode offsetMode = ProbeOffsetBakeMode::LoadFromDisk);

    // Rebake one probe. Every other probe is left unchanged. Starts the
    // 3-iteration ping-pong in the buffer that already holds the converged
    // term, so that buffer holds the converged term again when the call returns.
    // Requires a completed bake and probeIndex < probe count.
    bool RecordPartialRebake(ID3D12GraphicsCommandList* cmdList,
                             ID3D12RootSignature* rootSignature,
                             D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                             D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                             uint32_t probeIndex);

    // Per-frame: fold the live sun/sky state into the lit-probe buffer.
    // hour selects the two baked sun states that bracket it. The sky term reads
    // the 16-record quadrature table and does not depend on the hour.
    // singleProbeIndex kSingleProbeNone folds the whole grid. Any other value
    // folds that one probe and leaves every other lit record unchanged.
    void RecordUpdate(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSignature,
                      D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                      const DirectX::XMFLOAT3& sunIrradiance, float hour,
                      uint32_t singleProbeIndex = 0xFFFFFFFFu);

    bool              IsValid() const { return m_Valid; }
    float             GetSpacing() const { return m_Spacing; }
    uint32_t          GetProbeCount() const { return m_ProbeCount; }
    DirectX::XMFLOAT3 GetGridMin() const { return m_GridMin; }
    uint32_t          GetDimX() const { return m_DimX; }
    uint32_t          GetDimY() const { return m_DimY; }
    uint32_t          GetDimZ() const { return m_DimZ; }

    // Sphere bound on a probe offset, in units of spacing. Strictly inside
    // DDGI's half-spacing sphere so two neighbors cannot cross.
    static constexpr float    kProbeOffsetLimit = 0.45f;
    static constexpr uint32_t kProbeOffsetNoSRV = 0xFFFFFFFFu;
    static constexpr uint32_t kSingleProbeNone  = 0xFFFFFFFFu;

    // Camera-region selection. The list is for discovery and the Active Region
    // view. A rebake names one probe index and does not read this list.
    // kActiveFrustumMarginSpacings expands the optional frustum so a visible
    // pixel's 8-corner cage stays inside the set. The radius test still applies.
    static constexpr uint32_t kMaxActiveProbes = 4096u;
    static constexpr uint32_t kActiveProbeNoSRV = 0xFFFFFFFFu;
    static constexpr float    kActiveFrustumMarginSpacings = 1.5f;
    // Placement index labels. Closest in-radius probes, valid and dead.
    // 256 * 5 digits stays well under DEBUG_TEXT_MAX_CHARS.
    static constexpr uint32_t kMaxProbeIndexLabels = 256u;
    static constexpr uint32_t kProbeIndexLabelNoSRV = 0xFFFFFFFFu;

    struct ProbeRegionQuery {
        DirectX::XMFLOAT3 center;
        float radius = 0.0f;
        bool  useFrustum = false;
        DirectX::XMFLOAT4X4 view; // world to view (RH, camera looks down -Z)
        float tanHalfFovX = 0.0f;
        float tanHalfFovY = 0.0f;
        float nearZ = 0.0f;
        float frustumMargin = 0.0f; // world units
    };

    struct ProbeRegionHit
    {
        uint32_t index = 0;
        float    distanceSq = 0.0f;
    };

    // Closest probes matching `query`, nearest first. Writes at most maxCount
    // hits. Does not touch the Active Region list or the Placement label list.
    // A non-finite centre or radius, a radius <= 0, or maxCount == 0 writes 0 hits.
    uint32_t          QueryProbesInRegion(const ProbeRegionQuery& query, uint32_t maxCount,
                                          std::vector<ProbeRegionHit>& out) const;

    // Rebuilds the sorted probe-index list. Returns the count kept.
    // A non-finite centre or radius, or a radius <= 0, clears the list.
    uint32_t          SelectProbesInRegion(const ProbeRegionQuery& query);
    uint32_t          GetActiveProbeCount() const { return (uint32_t)m_ActiveProbesCPU.size(); }
    uint32_t          GetActiveProbeSRVIndex() const;
    void              RecordActiveProbeUpload(ID3D12GraphicsCommandList* cmdList);

    // Closest probes inside `radius` of `center`, valid and dead, capped at
    // kMaxProbeIndexLabels. A non-finite centre or radius, or a radius <= 0,
    // clears the list.
    uint32_t          CollectProbeIndexLabels(const DirectX::XMFLOAT3& center, float radius);
    void              ClearProbeIndexLabels();
    uint32_t          GetProbeIndexLabelCount() const { return (uint32_t)m_ProbeIndexLabelsCPU.size(); }
    uint32_t          GetProbeIndexLabelSRVIndex() const;
    void              RecordProbeIndexLabelUpload(ID3D12GraphicsCommandList* cmdList);
    void              RecordProbeIndexLabels(ID3D12GraphicsCommandList* cmdList,
                                             ID3D12RootSignature* rootSignature,
                                             D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                             uint32_t dataUAVIdx, uint32_t glyphSRVIdx, float fontSize,
                                             uint32_t backbufferWidth, uint32_t backbufferHeight);

    // One nearby-probe row for MCP and other CPU readers. Does not touch the
    // Placement label list.
    struct NearbyProbe
    {
        uint32_t          index = 0;
        uint32_t          cellX = 0;
        uint32_t          cellY = 0;
        uint32_t          cellZ = 0;
        DirectX::XMFLOAT3 offset = { 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 world  = { 0.0f, 0.0f, 0.0f };
        float             distance = 0.0f;
        bool              valid = false;
    };

    // Closest probes matching `query`, valid and dead, nearest first.
    // Writes at most maxCount rows. Returns how many it wrote. A non-finite
    // centre or radius, a radius <= 0, or maxCount == 0 writes 0 rows.
    // When query.useFrustum is set, the same expanded-frustum test as Active
    // Region still applies after the radius test.
    uint32_t          QueryProbesNearPoint(const ProbeRegionQuery& query,
                                           uint32_t maxCount, std::vector<NearbyProbe>& out) const;
    // Sphere-only convenience: centre `point`, radius `radius`, no frustum.
    uint32_t          QueryProbesNearPoint(const DirectX::XMFLOAT3& point, float radius,
                                           uint32_t maxCount, std::vector<NearbyProbe>& out) const;

    // Identity row for one in-range probe. Distance is 0. Returns false when
    // the grid is unbaked or the index is past the probe count.
    bool              DescribeProbe(uint32_t index, NearbyProbe& out) const;

    static constexpr uint32_t kMaxProbeIrradianceReads = 256u;

    struct ProbeIrradianceSample
    {
        uint32_t index = 0;
        bool     valid = false;
        float    litTotalDC[3] = {};
        float    litSkyDC[3] = {};
        float    litSunDC[3] = {};
        float    skyAmbientDC[3] = {};
        float    irradianceLum = 0.0f;
        float    skyVisOpenMean = 0.0f;
    };

    // On-demand lighting readback. Records a compute pass that copies DC
    // lighting for `count` probes into a readback buffer. The caller executes
    // the list and waits, then calls ReadProbeIrradianceReadback.
    bool RecordProbeIrradianceReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                       ID3D12RootSignature* rootSignature,
                                       D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                       const uint32_t* probeIndices, uint32_t count,
                                       uint32_t skyMatrixSRVIndex);
    bool ReadProbeIrradianceReadback(uint32_t count, std::vector<ProbeIrradianceSample>& out) const;

    static constexpr uint32_t kMaxProbeDirectionalReads = 256u;

    struct ProbeDirectionalSample
    {
        uint32_t index = 0;
        bool     valid = false;
        float    skyBounce[3] = {};
        float    skyBounceLum = 0.0f;
        float    sunBounce[3] = {};
        float    sunBounceLum = 0.0f;
        float    skyAmbient[3] = {};
        float    skyAmbientLum = 0.0f;
        float    total[3] = {};
        float    totalLum = 0.0f;
        float    totalClamped[3] = {};
        float    totalClampedLum = 0.0f;
        float    skyVisOpenMean = 0.0f;
        float    skyVis[16] = {};
        float    skyAmbientBin[16][3] = {};
    };

    // On-demand directional lighting readback. Evaluates sky bounce, sun
    // bounce, and sky ambient SH9 at `worldNormal`. The caller executes the
    // list and waits, then calls ReadProbeDirectionalReadback.
    bool RecordProbeDirectionalReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                        ID3D12RootSignature* rootSignature,
                                        D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                        const uint32_t* probeIndices, uint32_t count,
                                        const float worldNormal[3],
                                        uint32_t skyMatrixSRVIndex);
    bool ReadProbeDirectionalReadback(uint32_t count, std::vector<ProbeDirectionalSample>& out) const;

    struct ReceiverSample
    {
        float    biasedPosition[3] = {};
        uint32_t cell[3] = {};
        uint32_t probeIndex[8] = {};
        uint32_t tier = 0;
        float    irradiance[3] = {};
        float    irradianceLum = 0.0f;
    };

    // On-demand production fetch at one world-space receiver. The caller
    // executes the list and waits, then calls ReadReceiverReadback.
    bool RecordReceiverReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                ID3D12RootSignature* rootSignature,
                                D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                const float worldPosition[3], const float worldNormal[3],
                                const float viewDirection[3]);
    bool ReadReceiverReadback(ReceiverSample& out) const;

    struct ReceiverWeightRow
    {
        uint32_t probeIndex = 0;
        uint32_t cell[3] = {};
        bool     valid = false;
        bool     sampledMoments = false;
        float    worldPosition[3] = {};
        float    offset[3] = {};
        float    dist = 0.0f;
        float    trilinear = 0.0f;
        float    wTri = 0.0f;
        float    backface = 0.0f;
        float    wBF = 0.0f;
        float    momentMean = 0.0f;
        float    momentMeanSq = 0.0f;
        float    variance = 0.0f;
        float    chebyshev = 0.0f;
        float    wFull = 0.0f;
        float    selectedWeight = 0.0f;
        float    normalizedWeight = 0.0f;
        float    signedIrradiance[3] = {};
    };

    struct ReceiverWeightsSample
    {
        float    biasedPosition[3] = {};
        uint32_t cell[3] = {};
        uint32_t tier = 0;
        uint32_t visCheck = 0;
        float    sumTri = 0.0f;
        float    sumBF = 0.0f;
        float    sumFull = 0.0f;
        float    wsum = 0.0f;
        float    irradiance[3] = {};
        float    irradianceLum = 0.0f;
        float    irradianceUnclamped[3] = {};
        ReceiverWeightRow rows[8] = {};
    };

    bool RecordReceiverWeightsReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                       ID3D12RootSignature* rootSignature,
                                       D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                       const float worldPosition[3], const float worldNormal[3],
                                       const float viewDirection[3]);
    bool ReadReceiverWeightsReadback(ReceiverWeightsSample& out) const;

    static constexpr uint32_t kMaxProbeGeometryReads = 256u;
    static constexpr uint32_t kMaxProbeGeometryRayReads = 8u;

    struct ProbeGeometryRay
    {
        float    dir[3] = {};
        float    hitT = -1.0f;
        uint32_t status = 0;
        uint32_t instance = 0;
        uint32_t primitive = 0;
    };

    struct ProbeGeometrySample
    {
        uint32_t index = 0;
        uint32_t cell[3] = {};
        float    latticePosition[3] = {};
        float    offset[3] = {};
        float    offsetLength = 0.0f;
        float    worldPosition[3] = {};
        uint32_t storedMeta = 0;
        bool     storedValid = false;
        bool     storedDeadBackface = false;
        uint32_t backfaceCount = 0;
        uint32_t frontfaceCount = 0;
        uint32_t missCount = 0;
        bool     replayValid = false;
        bool     validityMatch = false;
        float    clearance[6] = {};
        uint32_t clearanceOpenMask = 0;
        float    minClearance = 0.0f;
        bool     minClearanceOpen = false;
        ProbeGeometryRay rays[32] = {};
    };

    bool RecordProbeGeometryReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                                     ID3D12RootSignature* rootSignature,
                                     D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                                     D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                                     D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                                     D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                                     D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                                     D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                                     const uint32_t* probeIndices, uint32_t count,
                                     bool includeRays);
    bool ReadProbeGeometryReadback(uint32_t count, bool includeRays,
                                   std::vector<ProbeGeometrySample>& out) const;

    static constexpr uint32_t kMaxProbeOffsetCandidates = 64u;
    static constexpr uint32_t kProbeOffsetSkySamples = 16u;

    struct ProbeOffsetEvalSample
    {
        float    offset[3] = {};
        float    offsetLength = 0.0f;
        float    worldPosition[3] = {};
        float    distanceMoved = 0.0f;
        bool     replayValid = false;
        uint32_t backfaceCount = 0;
        uint32_t frontfaceCount = 0;
        uint32_t missCount = 0;
        float    clearance[6] = {};
        uint32_t clearanceOpenMask = 0;
        float    minClearance = 0.0f;
        bool     minClearanceOpen = false;
        bool     segmentHit = false;
        float    segmentHitT = -1.0f;
        bool     segmentHitBackface = false;
        float    segmentHitNormal[3] = {};
        uint32_t skySampleCount = 0;
        uint32_t skyOpenCount = 0;
        float    skyOpenFraction = 0.0f;
        bool     hasReceiver = false;
        float    receiverDistance = 0.0f;
        float    receiverFacing = 0.0f;
        bool     receiverVisible = false;
    };

    // On-demand hypothetical offset evaluation. Slot 0 of `offsets` is the
    // live baseline; later slots are candidate lattice offsets. The caller
    // executes the list and waits, then calls ReadProbeOffsetEvalReadback.
    bool RecordProbeOffsetEvalReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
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
                                       const float* receiverNormal);
    bool ReadProbeOffsetEvalReadback(uint32_t evalCount, std::vector<ProbeOffsetEvalSample>& out) const;

    // CPU shadow. RecordProbeOffsetUpload copies it to the GPU buffer.
    // Returns false when probe is out of range, no buffer exists, or a
    // component is not finite. A request longer than the sphere is scaled
    // onto it; wasClamped reports that. applied receives the stored value.
    bool              SetProbeOffset(uint32_t probe, const DirectX::XMFLOAT3& requested,
                                     DirectX::XMFLOAT3* applied = nullptr,
                                     bool* wasClamped = nullptr);
    DirectX::XMFLOAT3 GetProbeOffset(uint32_t probe) const;
    uint32_t          GetProbeOffsetSRVIndex() const;
    bool              HasProbeOffsets() const { return m_ProbeOffsets.resource != nullptr; }
    void              RecordProbeOffsetUpload(ID3D12GraphicsCommandList* cmdList);
    bool              HasUnsavedProbeOffsets() const { return m_ProbeOffsetsUnsaved; }
    uint32_t          CountNonZeroProbeOffsets() const;

    // Sparse authored offsets: <exeDir>/Probes/<stem>_s<spacing>.probes.json.
    // Load requires a matching grid and applies each entry through SetProbeOffset.
    // Save writes only non-zero offsets. Neither call bakes.
    bool              LoadProbeLayout(const std::string& modelPath);
    bool              SaveProbeLayout(const std::string& modelPath);

    // MCP restore baseline: the offset a probe had before the first MCP set
    // since the last bake, load, or save. Remember is a no-op when the probe
    // already has a baseline. Collect writes sorted probe indices.
    void              RememberProbeOffsetForRestore(uint32_t probe);
    bool              GetProbeOffsetRestore(uint32_t probe, DirectX::XMFLOAT3& out) const;
    bool              HasProbeOffsetRestore(uint32_t probe) const;
    void              ForgetProbeOffsetRestore(uint32_t probe);
    void              ClearProbeOffsetRestore();
    uint32_t          CollectProbeOffsetRestores(std::vector<uint32_t>& out) const;
    uint32_t          GetLitSRVIndex() const { return (uint32_t)m_LitProbes.srvIndex; }
    uint32_t          GetLitSkySRVIndex() const { return (uint32_t)m_LitProbesSky.srvIndex; }
    uint32_t          GetLitSunSRVIndex() const { return (uint32_t)m_LitProbesSun.srvIndex; }
    uint32_t          GetMetaSRVIndex() const { return (uint32_t)m_Meta.srvIndex; }
    uint32_t          GetVisibilitySRVIndex() const { return (uint32_t)m_Visibility.srvIndex; }
    uint32_t          GetResponseSRVIndex() const { return (uint32_t)m_Response[m_FinalResponse].srvIndex; }

    // Per-probe SUN response table: kSunStates x kResponseFloat4s float4 for each
    // probe, indexed by hour state. RecordBake always fills it. Separate from the
    // 16-direction sky table on purpose — see BakedGIBakeParams::isSunPass.
    // Returns 0 when the buffer could not be created.
    uint32_t          GetSunResponseSRVIndex() const
    {
        return m_SunResponseValid ? (uint32_t)m_SunResponse[m_FinalSunResponse].srvIndex : 0u;
    }

    // ---------------------------------------------------------------------
    // SKY AMBIENT (option A): the occluded direct sky is FETCH-SIDE, always on.
    //
    // The fold no longer folds a per-probe V term into Lit — the capture
    // reconciliation proved the folded ambient over-reports ground truth by
    // 3-45x, because the cage delivers edge probes' ambient onto covered
    // receivers and the fetch cannot gate what is already folded in. Instead:
    //   - the visibility bake stores the OPEN FRACTION of each of the 16 fold
    //     bins (about 32 of the 1024 rays per bin; zero extra rays);
    //   - the sky pass writes a probe-independent ambient matrix
    //     M[i][lm] = (2pi/16) x L_sky(W_i) x A_l x Y_lm(W_i) when the sky rebakes;
    //   - the FETCH blends the cage members' bins with the SAME trilinear x
    //     backface x Chebyshev weights that gate the bounce, then folds the
    //     blend through M. A walled-off member now contributes neither its
    //     bounce nor its sky — the ambient inherits the leak gating.
    //
    // There is NO MODE: the ambient is unconditional (the human's decision,
    // 2026-11-06 — the on/off diagnostic toggle went with it). The gate is
    // DATA PRESENCE alone: the fetch adds the ambient when both SRVs are
    // non-sentinel (bins resident AND the first fold wrote the matrix), and
    // the image is bounce-only for the sentinel-guarded frames before that.
    //
    // The raw SH9 sky-visibility FIELD is RETIRED (2026-11-06): the V debug
    // view that read it went with it, so the field had no consumer left.
    // Bins: 16 floats = 64 B for each probe = 726 KB at 11,616 probes,
    // 8.0 MB at the kMaxProbeCount cap. Matrix: 16x9 float4, once.
    // ---------------------------------------------------------------------
    static constexpr uint32_t kSkyVisBinsPerProbe = 16; // one open fraction for each fold bin
    static constexpr uint32_t kSkyAmbientMatrixFloat4s = 16u * 9u; // the fold's M[i][lm], RGB

    // "No data" sentinels for the FrameConstants fields. 0 is a legal
    // descriptor index, so it cannot mean "none": the fetch early-outs on the
    // sentinel before it declares the SRV.
    static constexpr uint32_t kSkyVisBinsNoSRV = 0xFFFFFFFFu;
    static constexpr uint32_t kSkyAmbientMatrixNoSRV = 0xFFFFFFFFu;

    // True when the resident bake carries per-bin visibility. False before any
    // bake, and after a bake whose visibility dispatch did not run.
    bool              HasSkyVisBins() const { return m_SkyVisBinsValid; }
    // The SRV index of the per-bin visibility, or kSkyVisBinsNoSRV.
    uint32_t          GetSkyVisBinsSRVIndex() const
    {
        return m_SkyVisBinsValid ? (uint32_t)m_SkyVisBins.srvIndex : kSkyVisBinsNoSRV;
    }
    // Bytes the bin buffer costs for the current grid. 0 before a bake.
    uint64_t          GetSkyVisBinsBytes() const
    {
        return m_SkyVisBinsValid ? (uint64_t)m_ProbeCount * kSkyVisBinsPerProbe * sizeof(float) : 0ull;
    }

    // Raw getters above serve ray debug and Efb. Only the runtime fold uses
    // these two update getters; both hand the raw finals to the fold.
    uint32_t          GetUpdateResponseSRVIndex() const
    {
        return GetResponseSRVIndex();
    }
    uint32_t          GetUpdateSunResponseSRVIndex() const
    {
        return GetSunResponseSRVIndex();
    }
    bool              HasSunResponse() const { return m_SunResponseValid; }
    // True only when the resident sun table can serve THIS hour.
    //
    // The table holds every hour state, so the only way it can fail to serve an
    // hour is that no bake has produced it. The state directions are fixed by the
    // equinox formula and are unit length by construction, so no live sun vector
    // can invalidate them.
    //
    // Kept as a query rather than a bare HasSunResponse so the callers that ask
    // "is the sun term available for the frame I am about to draw" keep one
    // expression, and a future partial-coverage table has a place to say so.
    bool              HasSunResponseFor(float hour) const;
    // ---------------------------------------------------------------------
    // WHICH BAKED DELTA SOURCE a ray-debug dump replays.
    //
    // The bake stores TWO response tables for each probe. The sky table has
    // kDirections (16) records, one for each fibonacci quadrature direction. The sun
    // table has kSunStates (17) records, one for each equinox hour state. The two
    // have different strides, so the same integer means a different record in each
    // one, and a replay must name the table it reads.
    //
    //   Sun  the shipped replay. ONE hour state of the sun table, traced toward
    //        that state's own direction, seeded from the state index. This was the
    //        only path before the source split.
    //   Sky  the SKY quadrature, ALL 16 fibonacci directions in one dispatch, each
    //        traced toward BakedGIDeltaDirection(d) and seeded from d — the
    //        expressions the sky transport bake itself uses. One dump therefore
    //        fills all 16 record groups, and the panel's bin browser can show any
    //        of them with no further dump.
    //
    // One value, not four: the source decides the table, the stride, the record
    // index, the delta direction and the RNG seed TOGETHER.
    //
    // The numeric values are the shader's BAKED_GI_RAYDEBUG_SOURCE_SUN / _SKY
    // (BakedGI.hlsli) and BakedGIRayDebugParams::source (SharedTypes.h). Do not
    // renumber: 0 must stay the shipped sun behaviour.
    // ---------------------------------------------------------------------
    enum class RayDebugSource : uint32_t
    {
        Sun = 0u,
        Sky = 1u,
    };

    // The same spelling for a log line or a UI label. One helper, so the text and
    // the number cannot drift.
    static const char* RayDebugSourceName(RayDebugSource source)
    {
        return (source == RayDebugSource::Sky) ? "SKY" : "SUN";
    }

    // "No direction recorded" for the sky bin and for the fan's record group.
    // 0xFFFFFFFF, because every index in 0..kDirections-1 is a real direction.
    static constexpr uint32_t kRayDebugNoDir = 0xFFFFFFFFu;

    // The fibonacci sky-quadrature direction set, mirrored from
    // BakedGIDeltaDirection (BakedGI.hlsli:33-39). The replay passes the bin index
    // to the shader and the shader computes the direction, so this mirror is not on
    // the trace path. It exists to PRINT the direction the shader traces, and to
    // hold the formula to the reference values that the assert below checks.
    static DirectX::XMFLOAT3 DeltaDirection(uint32_t i);

    // True when DeltaDirection reproduces the shader's own folded constants for
    // direction 0 and direction 12. RecordRayDebug asserts it, so a formula drift
    // fails the dump loudly instead of printing a direction the shader never used.
    static bool VerifyDeltaDirectionMirror();

    // Ray-debug buffer (records + re-accumulated table). The Ray Fan view reads
    // the records. The buffer exists only after a dump.
    bool              HasRayDebugBuffer() const { return m_RayDebugBuf.resource != nullptr; }
    uint32_t          GetRayDebugSRVIndex() const { return (uint32_t)m_RayDebugBuf.srvIndex; }
    // The probe the last dump recorded, already clamped into the grid. The fan
    // takes its probe from here, not from the UI field, so the fan and the text
    // always describe one probe.
    uint32_t          GetRayDebugProbe() const { return m_RayDebugProbe; }
    // The delta source the last dump REPLAYED, and the sky bin ON DISPLAY. These
    // name the records that are in the buffer now. The UI source selection is not
    // an input to them: a changed source applies to the next dump, and until then
    // the labels keep naming the source the bytes came from.
    //
    // The sky bin is different, and that is why it has a setter below. A SKY dump
    // records EVERY bin, so the bin is a view choice on resident records, not a
    // property of the dump.
    RayDebugSource    GetRayDebugSource() const { return m_RayDebugSource; }
    uint32_t          GetRayDebugSkyDirection() const { return m_RayDebugSkyDirection; }
    // Shows another sky bin of the records already in the buffer. CPU state only:
    // no dispatch, no readback, no wait, and no bake. Returns false when the call
    // would describe records that do not exist — no SKY dump has run, or the bin is
    // out of range — and leaves the displayed bin unchanged in that case.
    bool              SetRayDebugSkyDirection(uint32_t dir);
    // The hour state the last SUN dump replayed. Read by the labels so a label can
    // not name a state the records were not traced from.
    uint32_t          GetRayDebugSunState() const { return m_RayDebugSunState; }
    // The record GROUP the fan and the labels must read: the
    // DISPLAYED bin group for a SKY dump, group 0 for a SUN dump (the sun table
    // holds one record for each probe, so the dump writes one group).
    // kRayDebugNoDir when nothing is recorded, and the shader's direction guard
    // rejects that value.
    uint32_t          GetRayDebugDir() const
    {
        if (m_RayDebugSource != RayDebugSource::Sky)
            return 0u;
        return (m_RayDebugSkyDirection < kDirections) ? m_RayDebugSkyDirection : kRayDebugNoDir;
    }
    // True only when the meta bit was READ and the dump's probe is invalid, so
    // the Ray Fan dims the L, Efb and regime channels. The verdict is bound to
    // the probe it describes, and RecordRayDebug clears it on every dump, so it
    // can never describe another probe or a stale verdict. A valid probe and an
    // unknown one both return false: dimming claims that the probe is degenerate.
    bool              GetRayDebugKnownInvalid() const
    {
        return (m_RayDebugValidProbe == m_RayDebugProbe) && !m_RayDebugValid;
    }
    // The dump leaves the buffer in UNORDERED_ACCESS, so the read side moves it
    // to a shader-read state before the fan draws. Call this before that draw.
    void              TransitionRayDebugForRead(ID3D12GraphicsCommandList* cmdList);

    // ---- Ray-debug feedback-dominated gather rays ----
    //
    // ONE entry for each gather ray of a direction whose DIRECT term loses to the
    // feedback at its hit — "direct < Efb". Built from the dump readback for
    // LogRayDebugReadout step 2c. Cage Trace no longer reads this pool.
    //
    // It exists on the CPU at all because a dump already copies the records to a
    // readback buffer, so the readout numbers are the dump's own numbers rather
    // than a second, drifting computation.
    //
    // Its entries are read from the records of ONE group: the sun table's group 0
    // for a SUN dump, and the displayed fibonacci bin's own group for a SKY dump
    // (GetRayDebugDir). A SKY dump writes ALL 16 groups, so every sky bin has a
    // filled pool. A SUN dump writes group 0 only, so groups 1..15 hold a fresh
    // zeroed buffer and their lists are empty by construction, not by a failed
    // rule.
    struct RayCandidate
    {
        uint32_t ray;       // the RECORD index inside that direction's fan (0..kDebugGatherRays-1)
        uint32_t sourceRay; // flattened source: batch * kBakeGatherRays + ray
        float    score;     // luminance(diffAlbedo * Efb) — the shader's own ranking key
        float    efbLum;    // the feedback term's luminance at the hit
        float    directLum; // the direct term's luminance at the hit, always < efbLum here
        float    albedoLum; // the hit's diffuse albedo luminance — the ray that carries a
                            // large Efb into a dark surface contributes almost nothing
    };

    // "No override" for FrameConstants::bakedGIRayDebugRay: the shader keeps its
    // own argmax. 0xFFFFFFFF, because a ray index of 0 is a real ray.
    static constexpr uint32_t kNoRayPick = 0xFFFFFFFFu;

    // The pool of one delta direction, or an empty list when no dump has been
    // read out yet (or the direction is out of range). Ascending by RAY INDEX,
    // not by score: the combo's rows must stay put while the user steps through
    // the pool, and a score order would re-sort under the cursor on the next
    // dump. The dump's printed table is the score-ordered one.
    const std::vector<RayCandidate>& GetRayCandidates(uint32_t dir) const;
    // 0 until a dump's readout has filled the pool. The UI reports "no dump" on
    // this rather than on an empty direction, which is a different fact: an empty
    // pool means the direction really has no feedback-dominated ray.
    uint32_t          GetRayCandidateDirs() const { return m_RayCandidateDirs; }

    // ---------------------------------------------------------------------
    // Per-bake-term response balls — the "Efb Contribution" view.
    //
    // The bake snapshots every term's transport table and folds each one into a
    // per-probe SH9 ball (BakedGI_IterFold.hlsl). The view shows
    // ball[selected] - ball[0]: since the gather is linear in Efb and Efb never
    // changes a ray direction, the shadow-ray gate or an alpha-mask draw, the
    // term-k table is exactly R^0 + G(Efb_k), so that difference IS the
    // contribution of the series-feedback term by term k. Term 0 has feedback
    // gated off (BakedGI_Bake.hlsl:236), so selecting it subtracts a ball from
    // itself and the view is black — by construction, not by failure.
    //
    // FRESHNESS. The balls are written by the bake and describe the grid it ran
    // on. HasEfbBalls() is false before a bake and when the capture buffers
    // could not be created, so the view declines to draw rather than
    // differencing two absent balls.
    // ---------------------------------------------------------------------
    bool     HasEfbBalls() const { return m_EfbBallsValid; }
    // term is 0 .. kBakeIterations-1 (the UI's "Iteration" 1..3 minus 1).
    // Returns kEfbBallNoSRV when no bake has folded the terms, or when term is
    // at or past kBakeIterations: the view then has nothing to read, and the
    // sentinel is how it knows.
    uint32_t GetEfbBallSRVIndex(uint32_t term) const
    {
        return (m_EfbBallsValid && term < kBakeIterations)
             ? (uint32_t)m_EfbBall[term].srvIndex : kEfbBallNoSRV;
    }
    // The fold leaves the balls in UNORDERED_ACCESS. Call this before the view
    // draws, so the vertex shader reads a shader-read state (the same placement
    // rule as TransitionRayDebugForRead: the read site owns its read barrier,
    // and GPUResource::Transition makes it a no-op on every later frame).
    // It also moves the two TRANSPORT tables the single-direction mode reads.
    void     TransitionEfbBallsForRead(ID3D12GraphicsCommandList* cmdList);

    // The transport TABLE of a bake term — the fold pass's own input, exposed so
    // the "un-averaged" mode of the Efb view can read ONE direction without
    // folding (a single direction cannot be recovered from a 16-direction sum).
    // term is 0 .. kBakeIterations-1 (the UI's "Iteration" 1..3 minus 1). The LAST
    // term's table IS the live response buffer; the earlier ones are the bake's
    // snapshots. Same sentinel and the same reason as GetEfbBallSRVIndex: no bake
    // has captured the terms, so the view must not index a descriptor that does
    // not exist. When the capture buffers were not created, m_EfbBallsValid
    // stays false, so this returns the sentinel there too.
    uint32_t GetEfbTermSRVIndex(uint32_t term) const
    {
        if (!m_EfbBallsValid || term >= kBakeIterations)
            return kEfbBallNoSRV;
        return (term + 1u < kBakeIterations)
             ? (uint32_t)m_ResponseIter[term].srvIndex
             : (uint32_t)m_Response[m_FinalResponse].srvIndex;
    }

    ID3D12PipelineState* GetDebugPSO() const { return m_DebugPSO.Get(); }
    // The depth-less variant for the X-RAY cage trace: same shaders, DSV bound
    // but the test disabled, so the whole trace chain stays visible.
    ID3D12PipelineState* GetDebugXrayPSO() const { return m_DebugXrayPSO.Get(); }
    // The overlay->backbuffer composite: fullscreen, alpha-blended (the
    // overlay clears to alpha 0, so empty regions show the scene through).
    ID3D12PipelineState* GetDebugCompositePSO() const { return m_DebugCompositePSO.Get(); }
    ID3D12PipelineState* GetLeakDebugPSO() const { return m_LeakDebugPSO.Get(); }

    // Post-bake stats logging. Scene bounds / grid dims are logged inside
    // RecordBake; these two cover the GPU-side probe validity:
    //   1. RecordMetaReadback — appends a meta -> readback copy to the bake
    //      command list (call after RecordBake, before executing).
    //   2. LogBakeStats — maps the readback (GPU idle) and logs the valid /
    //      invalid probe coverage.
    bool RecordMetaReadback(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList);
    void LogBakeStats() const;

    // ---------------------------------------------------------------------
    // Ray-debug tool. DEBUG ONLY, on demand, off the normal frame path.
    //
    // RecordRayDebug re-traces the gather rays of ONE probe and appends a copy of
    // the stored records it replays. It also appends the two copies to a readback
    // buffer. The caller executes the list and waits (the BakeGIProbes pattern),
    // then calls LogRayDebugReadout on the idle GPU.
    //
    // ONE source at a time, from the two baked delta sources declared above, but a
    // different NUMBER of records: a SUN dump replays one hour state and writes
    // record group 0. A SKY dump replays EVERY fibonacci bin, so one dispatch fills
    // all 16 groups and the panel can then show any bin with no second dump. Every
    // record, label and self-check names its source, so a reader can not take a sky
    // record for a sun record or the reverse.
    // ---------------------------------------------------------------------
    bool RecordRayDebug(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                        ID3D12RootSignature* rootSignature,
                        D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                        D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                        D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                        D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                        D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                        D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                        uint32_t probeIndex,
                        // Which table to replay. Required, no default: a forgotten
                        // argument must be a compile error, because the two sources
                        // read different tables with different strides.
                        RayDebugSource source,
                        // The sky bin to SHOW when the dump finishes, 0..kDirections-1.
                        // Read only when source is Sky, and clamped here. It does not
                        // limit what is traced: a SKY dump records all kDirections
                        // bins, so this is the initial display bin, not a filter.
                        uint32_t skyDirection,
                        // SUN source only: the hour state to replay,
                        // 0..kSunStates-1. The direction and the RNG seed both
                        // follow from it, exactly as the bake derives them. A
                        // different state here replays a different bake and the
                        // self-check reports MISMATCH — which is a true report, not
                        // a defect to route around.
                        uint32_t sunState = 8u);
    // Names the delta source the fan draws. Pass nullptr for a scene with no sun.
    // Do not add a default value: a forgotten argument would print "no sun" while
    // the fan draws a real one, and the log and the picture would disagree.
    void LogRayDebugReadout() const;

    // ---------------------------------------------------------------------
    // PHOTON MAP — first-bounce sun deposits. DEBUG-FIRST.
    //
    // The transport bake does NOT read the photon grid yet. The map exists so
    // the "Photon Map" debug view can show where the sun's first-bounce flux
    // lands for ONE hour state, before any decision to replace the gather's
    // direct term with a photon gather.
    //
    // Emission: one grid of parallel rays along the hour state's direction,
    // stratified over a quad that covers the scene's projected bounds. The
    // first frontface hit of each ray is sunlit BY CONSTRUCTION (no shadow
    // ray), and deposits Phi = diffuseAlbedo * quadArea / N under the
    // unit-delta convention (BakedGI_PhotonEmit.hlsl).
    //
    // A map describes ONE hour state of ONE bake's grid. RecordBake voids it;
    // baking a new state replaces it. Lifecycle rule (defect 2): VOID FIRST,
    // PUBLISH LAST. RecordPhotonEmit voids the published state BEFORE it
    // recreates the buffers, and re-publishes only on success, so a failed
    // press leaves the no-map sentinel over the new buffers — never the
    // previous generation's totals. A failed bake means NO map.
    // ---------------------------------------------------------------------
    // Deposit capacity for each probe cell, and float4s per deposit. The
    // shader's BAKED_GI_PHOTON_CAP / BAKED_GI_PHOTON_F4 (BakedGI.hlsli) are
    // the mirrors; the record layout (position, power, n.s, sun distance,
    // normal) is documented there.
    static constexpr uint32_t kPhotonCap = 64;
    static constexpr uint32_t kPhotonF4  = 3;
    // "No photon map" sentinel for FrameConstants::bakedGIPhotonSRVIndex. 0 is
    // a legal descriptor index, so it cannot mean "none": the view early-outs
    // on this value before it declares the SRV. Same rule as kEfbBallNoSRV.
    static constexpr uint32_t kPhotonNoSRV = 0xFFFFFFFFu;
    // "No index list" sentinel for FrameConstants::bakedGIPhotonIdxSRVIndex,
    // the same rule and the same value as kPhotonNoSRV under a name of its
    // own: the list is DERIVED data (LogPhotonStats builds it from the count
    // readback), so it can be absent while the deposits exist — a failed
    // readout, a zero-deposit bake — and the view must decline to draw then.
    // The shader spells it BAKED_GI_PHOTON_IDX_NO_SRV (BakedGI_Debug.hlsl).
    static constexpr uint32_t kPhotonIdxNoSRV = 0xFFFFFFFFu;

    // Records the emit dispatch for one hour state into cmdList, on a list the
    // caller executes and waits on (the BakeGIProbes pattern). Requires a
    // valid resident bake: the deposit grid keys on the probe grid. raysPerAxis
    // is clamped to [16, 4096] and squared internally.
    //
    // VOID FIRST, PUBLISH LAST: the buffers are recreated on every call, so
    // the published state is voided before the first creation and re-published
    // only on success. Every failure return prints one console line with the
    // reason, because the log is the only cross-check a capture cannot give.
    bool RecordPhotonEmit(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                          ID3D12RootSignature* rootSignature, Model* model,
                          D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                          D3D12_GPU_VIRTUAL_ADDRESS tlasAddress,
                          D3D12_GPU_VIRTUAL_ADDRESS materialsAddress,
                          D3D12_GPU_VIRTUAL_ADDRESS drawNodesAddress,
                          D3D12_GPU_VIRTUAL_ADDRESS indicesAddress,
                          D3D12_GPU_VIRTUAL_ADDRESS verticesAddress,
                          uint32_t sunState, uint32_t raysPerAxis);
    // Maps the count readback (GPU idle after the caller's wait) and logs the
    // coverage: stored / cap-dropped / out-of-grid / cells covered. Fills the
    // getters' numbers and builds the view's index list; call once after the
    // emit list completed. The device creates the list buffer, the same way
    // RecordMetaReadback takes one.
    void LogPhotonStats(ID3D12Device* device);

    // The resident map. False before the first emit and after every re-bake.
    bool     HasPhotonMap() const { return m_PhotonValid; }
    uint32_t GetPhotonSRVIndex() const { return (uint32_t)m_Photons.srvIndex; }
    // Deposited photons (min(count, cap) summed). The view's instance count.
    uint32_t GetPhotonTotal() const { return m_PhotonTotal; }
    // The hour state the resident map was baked for, so a label cannot name
    // another state.
    uint32_t GetPhotonSunState() const { return m_PhotonSunState; }
    // rays / quadArea. A deposit's power times this is its diffuse albedo.
    float    GetPhotonFluxScale() const { return m_PhotonFluxScale; }
    // Photons the cell cap dropped plus rays whose hit left the grid.
    uint32_t GetPhotonDropped() const { return m_PhotonDropped; }
    // Grid cells holding at least one deposit.
    uint32_t GetPhotonCellsCovered() const { return m_PhotonCells; }
    // The dense index list the view walks (instance -> stored deposit record),
    // or kPhotonIdxNoSRV when no list describes the resident map: before the
    // first emit, after every emit that LogPhotonStats has not read out yet,
    // after a re-bake (the getter tests m_PhotonValid too, so a voided map
    // cannot publish a live list index), and when the readout or the buffer
    // creation failed. The list is one generation's DERIVED data, never a
    // second source of truth: the entries are the counts the readout read.
    uint32_t GetPhotonIdxSRVIndex() const
    {
        return (m_PhotonValid && m_PhotonIdxValid) ? (uint32_t)m_PhotonIndices.srvIndex
                                                   : kPhotonIdxNoSRV;
    }
    // The emit leaves the deposit buffer in UNORDERED_ACCESS, so the read side
    // moves it to a shader-read state before the view draws (the same
    // placement rule as TransitionRayDebugForRead).
    void     TransitionPhotonForRead(ID3D12GraphicsCommandList* cmdList);

    // Ray Fan colour channel that swaps the geometry: it draws the 16 fibonacci
    // sky-quadrature directions of the fan's probe, plus one marker box for the
    // sun's direction at the current hour, instead of the 64 gather rays. It
    // reads no record, so it needs no dump.
    // Must match BAKED_GI_RAYFAN_CH_DELTADIRS (BakedGI_Debug.hlsl) and the
    // "DeltaDirections" entry of the Ray Fan Channel combo (Application.cpp).
    // One value with three consumers is why it is named here rather than written
    // as 7u three times.
    static constexpr uint32_t kRayFanChannelDeltaDirs = 7u;

    // Instances the DeltaDirections channel draws: kDirections bin boxes plus ONE
    // marker box for the real sun (FrameConstants::bakedGISunDir). The 17th
    // instance is a MARKER, not a 17th basis direction — kDirections stays 16,
    // because its value divides the fibonacci lattice, so raising it would move
    // every existing bin.
    //
    // BAKED_GI_RAYFAN_DELTADIRS_INSTANCES (BakedGI_Debug.hlsl, which owns the
    // instance layout) is the authority and this is its mirror. The renderer
    // takes its draw count from here, the shader takes its instance layout from
    // there, and both derive the count from the same basis count, so the draw
    // call cannot disagree with the geometry. Same shape as kCageInstances.
    static constexpr uint32_t kRayFanDeltaDirInstances = kDirections + 1u;

    // Ray Fan colour channel that draws the SECONDARY visibility ray of each
    // shaded gather ray instead of the gather ray: one segment from the hit toward
    // the active delta direction W, CYAN when open (Vhit 1) and RED when blocked
    // (Vhit 0, ending at the recorded first RT hit). It READS records, so it needs
    // a dump. Its instance count is the record count, the same as every other
    // record channel.
    // Must match BAKED_GI_RAYFAN_CH_VHITRAY (BakedGI_Debug.hlsl) and the "VHit
    // Ray" entry of the Ray Fan Channel combo (Application.cpp). Appended AFTER
    // DeltaDirections on purpose: the renderer's instance-count branch tests 7, and
    // renumbering would change a shipped draw path.
    static constexpr uint32_t kRayFanChannelVHitRay = 8u;

    // Channels 0..8 are the whole set, and their numbers are fixed: the renderer's
    // instance-count branches test them.

    // ---------------------------------------------------------------------
    // Sun fold: the ONE definition of the hour -> two-state blend.
    //
    // The shader owns the formula (BakedGISunDirectionAtHour, BakedGI.hlsli) and
    // BakedGI_Update.hlsl owns the fold. These two functions are the CPU mirror,
    // and every CPU consumer goes through them: the bake's state directions, the
    // ray-debug replay direction, and the frame constants the debug views read.
    //
    // A drift between the shader and this mirror puts the bake and the fold on
    // different arcs, and nothing reports it: the image stays plausible. The
    // known-good reference values sit beside the definitions.
    // ---------------------------------------------------------------------

    // The equinox sun direction at an hour of TRUE SOLAR TIME. Unit length by
    // construction, so there is no normalize and no NaN case.
    // Reference, hour 12 at kEquinoxLatitudeDeg: (0, 0.906106471, 0.423049718).
    static DirectX::XMFLOAT3 SunDirectionAtHour(float hour);
    // The same call at the hour of a state index: hour = kSunStateHour0 +
    // kSunStateStepHours * state. This is the bake's direction for that state.
    static DirectX::XMFLOAT3 SunDirectionAtHourCPU(uint32_t state);

    // The two states that bracket an hour, and the linear blend weight between
    // them. i0 is clamped to 0..kSunStates-2, so i0 + 1 is always a real state.
    // t = 0 at state i0, 1 at state i0 + 1. Below hour 6 and above hour 18 this
    // returns a ZERO t at the end pair and sunE is already near zero, so the term
    // fades out without a branch.
    struct SunHourBlend
    {
        uint32_t i0 = 0u;   // first bracketing state
        float    t  = 0.0f; // blend weight toward i0 + 1
        float    u  = 0.0f; // unclamped state coordinate; < 0 before sunrise
        bool     inDaylight = false; // hour inside [6, 18]
    };
    static SunHourBlend SunBlendForHour(float hour);

    ID3D12PipelineState* GetRayDebugPSO() const { return m_RayDebugPSO.Get(); }

    // Why a probe's meta word could not be read. Two causes are common and they
    // need different messages and different fixes: no readback buffer (the bake
    // has not run), or an index at or past the probe count (the grid shrank).
    enum class ProbeMetaStatus { Ok, NoReadback, ProbeOutOfRange, MapFailed };

private:
    // (Re)creates the probe buffers for the current grid
    // (dims/spacing/probeCount members), including the per-probe sun response
    // pair. There is no variant that skips the sun: the fold always has two
    // hour states to interpolate.
    bool CreateProbeBuffers();
    // Scales offset onto the kProbeOffsetLimit sphere. Returns true when it moved.
    bool ClampProbeOffset(DirectX::XMFLOAT3& offset) const;
    // Debug-only outputs of the bake: the per-term transport snapshots
    // (m_ResponseIter, kIterSnapshotCount tables) and the folded per-probe
    // response balls (m_EfbBall, kBakeIterations). Created on the DISPATCH path
    // only — the cache-load path has one table and never folds. Returns false
    // without voiding the bake: the capture is a debug aid, so RecordBake logs
    // the failure, leaves m_EfbBallsValid false and finishes.
    bool CreateIterationBuffers();
    // Copies the term table just written by the bake dispatch at m_Response[src]
    // into the snapshot for that term. Adds the transition pair the
    // record-copy-record pattern needs, exactly as the ray-debug dump's stored
    // table copy does.
    void SnapshotResponseTable(ID3D12GraphicsCommandList* cmdList, uint32_t src, uint32_t snapshot);

    // Ping-pong transport table: probeCount x kDirections x kResponseFloat4s float4s.
    GPUBuffer m_Response[2];
    // Sun hour-state series. Ping-pong for the same reason as m_Response: each
    // iteration's feedback reads the previous one. Stride is kSunStates records
    // per probe, so 17 x 144 B = 2448 B per probe per buffer.
    GPUBuffer m_SunResponse[2];
    bool      m_SunResponseValid = false;
    uint32_t  m_FinalSunResponse = 0;
    GPUBuffer m_LitProbes;    // per-frame lit SH9 RGB, TOTAL (runtime fetch source)
    GPUBuffer m_LitProbesSky; // per-frame lit SH9 RGB, sky-sourced split (debug)
    GPUBuffer m_LitProbesSun; // per-frame lit SH9 RGB, sun-sourced split (debug)
    GPUBuffer m_Meta;      // per-probe validity (bit 0)
    GPUBuffer m_Visibility; // per-probe octahedral 16x16 depth moments (padded 18x18, float2 (M1, M2))
    GPUBuffer m_ProbeOffsets;       // float4 xyz per probe, lattice + this = world position
    GPUBuffer m_ProbeOffsetUpload;  // upload heap, persistently mapped
    std::vector<DirectX::XMFLOAT4> m_ProbeOffsetsCPU;
    bool      m_ProbeOffsetsDirty = false;
    bool      m_ProbeOffsetsUnsaved = false;
    std::unordered_map<uint32_t, DirectX::XMFLOAT3> m_ProbeOffsetRestore;

    // Sorted probe indices for the camera region. Capacity is kMaxActiveProbes,
    // created with the probe buffers. The debug view binary-searches it.
    GPUBuffer m_ActiveProbes;
    GPUBuffer m_ActiveProbeUpload;
    std::vector<uint32_t> m_ActiveProbesCPU;
    bool      m_ActiveProbesDirty = false;
    GPUBuffer m_ProbeIndexLabels;
    GPUBuffer m_ProbeIndexLabelUpload;
    std::vector<uint32_t> m_ProbeIndexLabelsCPU;
    bool      m_ProbeIndexLabelsDirty = false;
    // Per-bin sky visibility (option A): the open-ray fraction of each of the
    // 16 fold bins, 16 floats for each probe. Written by the visibility
    // dispatch (groupshared counters over the same 1024 rays), so it shares
    // the moments' lifecycle. (The raw SH9 sky-visibility field that
    // once lived here is retired — 2026-11-06.)
    GPUBuffer m_SkyVisBins;
    bool      m_SkyVisBinsValid = false;
    // (The ambient-mode SELECTION that lived here is gone — 2026-11-06: the
    // ambient is unconditional, gated by data presence alone.)

    // Per-bake-term capture, debug-only (see HasEfbBalls). m_ResponseIter holds
    // terms 0..kBakeIterations-2 — the LAST term's table is m_Response
    // [m_FinalResponse] and is not duplicated, so the pair together covers every
    // term. m_EfbBall holds the folded response ball of each term.
    GPUBuffer m_ResponseIter[kIterSnapshotCount];
    GPUBuffer m_EfbBall[kBakeIterations];
    bool      m_EfbBallsValid = false;

    uint32_t  m_FinalResponse = 0; // response buffer holding the completed bake
    bool      m_Valid = false;
    float     m_Spacing = 1.0f;
    uint32_t  m_DimX = 0, m_DimY = 0, m_DimZ = 0, m_ProbeCount = 0;
    DirectX::XMFLOAT3 m_GridMin = { 0.0f, 0.0f, 0.0f };
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_BakePSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_VisBakePSO; // step-3 depth-moment visibility bake
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_UpdatePSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_DebugPSO; // RTV R8G8B8A8 (internal-res overlay), depth test+write vs the GBuffer-depth copy
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_DebugXrayPSO; // same, DepthEnable FALSE (the cage trace)
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_DebugCompositePSO; // overlay->backbuffer, alpha-blended
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_LeakDebugPSO; // fullscreen leak map (post-composite, alpha-blended)
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_RayDebugPSO;  // on-demand ray-debug re-trace (compute)
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IterFoldPSO;  // per-term response-ball fold (compute, debug)
    Microsoft::WRL::ComPtr<ID3D12Resource> m_MetaReadback; // per-bake validity stats readback
    Microsoft::WRL::ComPtr<ID3D12Resource> m_RayDebugReadback; // CPU: debug buffer | stored table
    GPUBuffer m_RayDebugBuf;                                   // GPU: records + re-accumulated table
    uint32_t m_RayDebugProbe = 0;
    // The readout compares against the SUN table, and it runs separately and later
    // than the dump. It gates on m_RayDebugSource directly: a bake cannot
    // interleave with a dump plus its readout, so the flag cannot change in
    // between and a second copy of it would only be a value to keep in sync.
    //
    // Which source the dump replayed, so the record, the readout and the fan all
    // describe one table. Set on every dump, INCLUDING on the paths that fail
    // after this point, so the member always names the buffer's semantics.
    RayDebugSource m_RayDebugSource = RayDebugSource::Sun;
    // The sky bin ON DISPLAY. A SKY dump records every bin, so this is a view
    // choice: SetRayDebugSkyDirection moves it with CPU state only, and
    // RecordRayDebug sets it to the bin the caller asked for so the display does
    // not jump after a re-dump. kRayDebugNoDir before the first SKY dump, so a
    // label cannot claim a bin that no record describes.
    uint32_t m_RayDebugSkyDirection = kRayDebugNoDir;
    // Which hour state the last SUN dump replayed, so the readout compares against
    // the right record of the sun table.
    uint32_t m_RayDebugSunState = 0u;
    // Written by LogRayDebugReadout, which is const, so these members are
    // mutable. m_RayDebugValid is true when the meta bit was read and the probe
    // is valid, and also when there is no verdict. RecordRayDebug clears the
    // pairing on every dump, so a verdict exists only for a completed readout.
    mutable bool     m_RayDebugValid      = true;
    // The probe whose readout produced m_RayDebugValid. UINT32_MAX means "no
    // verdict for the current dump". The getter trusts the flag only when this
    // matches m_RayDebugProbe, so a failed Map on the debug readback, or a dump
    // that never reached the readout, resolves to "do not dim".
    mutable uint32_t m_RayDebugValidProbe = UINT32_MAX;
    // The Cage Trace picker's pool, one list for each delta direction. Written by
    // LogRayDebugReadout (const, hence mutable) and CLEARED by RecordRayDebug, so
    // the pool always describes the records that are in the buffer right now.
    // m_RayCandidateDirs is the number of directions the last readout filled, and
    // it is what tells the UI "no dump has been read out" apart from "this
    // direction has no feedback-dominated ray".
    mutable std::vector<RayCandidate> m_RayCandidates[kDirections];
    mutable uint32_t m_RayCandidateDirs = 0u;

    // Photon map (first-bounce sun deposits, debug-first). The buffers are
    // (re)created by every RecordPhotonEmit; CreateStructuredBuffer reuses the
    // descriptor slots, the same property the ray-debug dump relies on. The
    // readback holds probeCount + 1 counters (the extra slot is the out-of-grid
    // count). Lifecycle: RecordBake voids the map (the grid it keys on is
    // gone); RecordPhotonEmit voids the published state before it recreates
    // the buffers and re-publishes only on success, so no failure return can
    // leave the previous generation's numbers over a new, empty buffer.
    GPUBuffer m_Photons;      // probeCount * kPhotonCap * kPhotonF4 float4s
    GPUBuffer m_PhotonCounts; // probeCount + 1 uints (append counters)
    // The view's instance -> record list, m_PhotonTotal uints on an UPLOAD
    // heap with a persistent Map (the SB_RtxdiNeighborOffsets pattern). The
    // deposits are sparse, so without this list a dense view walk reaches only
    // the first cells of the grid. Filled once per bake by LogPhotonStats on a
    // synced GPU; voided by every emit (m_PhotonIdxValid) and by every re-bake
    // (m_PhotonValid, which the getter also tests).
    GPUBuffer m_PhotonIndices;
    bool     m_PhotonIdxValid = false;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_PhotonCountReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_PhotonEmitPSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeIndexLabelPSO; // Placement nearby index labels
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeIrradiancePSO; // MCP lighting readback
    GPUBuffer m_ProbeIrradianceIndices;
    GPUBuffer m_ProbeIrradianceIndexUpload;
    GPUBuffer m_ProbeIrradianceOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ProbeIrradianceReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ReceiverPSO; // MCP receiver readback
    GPUBuffer m_ReceiverOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ReceiverReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ReceiverWeightsPSO; // MCP cage-weight dump
    GPUBuffer m_ReceiverWeightsOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ReceiverWeightsReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeGeometryPSO; // MCP geometry readback
    GPUBuffer m_ProbeGeometryIndices;
    GPUBuffer m_ProbeGeometryIndexUpload;
    GPUBuffer m_ProbeGeometryOut;
    GPUBuffer m_ProbeGeometryRayOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ProbeGeometryReadback;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ProbeGeometryRayReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeDirectionalPSO; // MCP directional irradiance
    GPUBuffer m_ProbeDirectionalIndices;
    GPUBuffer m_ProbeDirectionalIndexUpload;
    GPUBuffer m_ProbeDirectionalOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ProbeDirectionalReadback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeOffsetEvalPSO; // MCP offset evaluation
    GPUBuffer m_ProbeOffsetEvalOffsets;
    GPUBuffer m_ProbeOffsetEvalUpload;
    GPUBuffer m_ProbeOffsetEvalOut;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_ProbeOffsetEvalReadback;
    bool     m_PhotonValid = false;
    uint32_t m_PhotonTotal = 0;      // Σ min(count, cap) — set by LogPhotonStats
    uint32_t m_PhotonSunState = 0;
    float    m_PhotonFluxScale = 1.0f;
    uint32_t m_PhotonDropped = 0;    // cap-clamped + out-of-grid
    uint32_t m_PhotonCells = 0;      // cells with at least one deposit

    // Reads one probe's meta word out of the bake's meta readback. Returns Ok
    // and writes metaWord on success. The two failures are named so the readout
    // can print them differently: NoReadback (the bake has not run) and
    // ProbeOutOfRange (the probe index is past the current probe count). The
    // ray-debug readout uses the meta bit to tell an invalid probe from a
    // drifted stream, and it must read the bit rather than test the stored row
    // for zero: a zero row is not a validity test (see LogRayDebugReadout).
    ProbeMetaStatus ReadProbeMeta(uint32_t probe, uint32_t& metaWord) const;
};
