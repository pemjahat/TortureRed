// BakedGI_ProbeGeometry.hlsl
// MCP probe geometry: live classification replay and six-axis clearance.
// One thread per requested probe. No bake, no offset write, no meta write.

#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants> FrameCB : register(b0);
#include "BakedGI.hlsli"

ConstantBuffer<BakedGIProbeGeometryParams> Params : register(b2);

static const uint kStatusMiss = 0u;
static const uint kStatusFrontface = 1u;
static const uint kStatusBackface = 2u;

void TraceClassifyRay(float3 probePos, float3 dir,
                      out uint status, out float hitT,
                      out uint instance, out uint primitive)
{
    status = kStatusMiss;
    hitT = -1.0f;
    instance = 0u;
    primitive = 0u;

    RayDesc ray;
    ray.Origin    = probePos + dir * 0.001f;
    ray.Direction = dir;
    ray.TMin      = 0.001f;
    ray.TMax      = 1e4f;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_Scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
    while (q.Proceed()) { /* non-opaque candidates do not block */ }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return;

    Surface surf;
    ResolveHitSurface(ray, q.CommittedRayT(), q.CommittedInstanceIndex(),
                      q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(), surf);
    hitT = q.CommittedRayT();
    instance = q.CommittedInstanceIndex();
    primitive = q.CommittedPrimitiveIndex();
    status = (dot(surf.normal, dir) >= 0.0f) ? kStatusBackface : kStatusFrontface;
}

bool TraceClearanceRay(float3 probePos, float3 dir, uint probe, uint axis, out float distanceM)
{
    distanceM = 0.0f;

    RNG rng;
    rng.state = pcg_hash(probe * 7919u + axis * 61u + 0x51ed270bu);
    rng.inc = 1;

    RayDesc ray;
    ray.Origin    = probePos + dir * 0.001f;
    ray.Direction = dir;
    ray.TMin      = 0.001f;
    ray.TMax      = 1e4f;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) { PROCESS_ALPHA_MASK(q, rng); }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return false;

    distanceM = 0.001f + q.CommittedRayT();
    return true;
}

[numthreads(64, 1, 1)]
void ProbeGeometryCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x >= Params.probeCount)
        return;

    StructuredBuffer<uint> indices = ResourceDescriptorHeap[Params.indexSRVIdx];
    const uint probe = indices[dispatchThreadID.x];
    const uint3 dims = uint3(Params.dimX, Params.dimY, Params.dimZ);
    const uint3 cell = uint3(probe % dims.x, (probe / dims.x) % dims.y, probe / (dims.x * dims.y));
    const float3 gridMin = float3(Params.gridMinX, Params.gridMinY, Params.gridMinZ);
    const float3 latticePos = gridMin + float3(cell) * Params.spacing;
    const float3 worldPos = BakedGIProbeWorldPos(probe, cell, gridMin, Params.spacing,
                                                 Params.probeOffsetSRVIdx);
    const float3 offset = worldPos - latticePos;

    StructuredBuffer<uint> meta = ResourceDescriptorHeap[Params.metaSRVIdx];
    const uint storedMeta = meta[probe];

    uint backfaceCount = 0u;
    uint frontfaceCount = 0u;
    uint missCount = 0u;

    // Always bind a real ray UAV. A conditionally assigned RWStructuredBuffer
    // makes CreateComputePipelineState fail, and RenderDoc then drops the bake.
    RWStructuredBuffer<BakedGIProbeGeometryRay> rayOut = ResourceDescriptorHeap[Params.rayOutUAVIdx];
    const bool writeRays = (Params.includeRays != 0u);

    [loop]
    for (uint r = 0u; r < BAKED_GI_CLASSIFY_RAYS; ++r)
    {
        const float3 dir = BakedGIClassifyDirection(r, BAKED_GI_CLASSIFY_RAYS);
        uint status;
        float hitT;
        uint instance;
        uint primitive;
        TraceClassifyRay(worldPos, dir, status, hitT, instance, primitive);

        if (status == kStatusMiss)
            ++missCount;
        else if (status == kStatusBackface)
            ++backfaceCount;
        else
            ++frontfaceCount;

        if (writeRays)
        {
            BakedGIProbeGeometryRay rec = (BakedGIProbeGeometryRay)0;
            rec.dir = dir;
            rec.hitT = hitT;
            rec.status = status;
            rec.instance = instance;
            rec.primitive = primitive;
            rayOut[dispatchThreadID.x * BAKED_GI_CLASSIFY_RAYS + r] = rec;
        }
    }

    const uint deadThreshold = BAKED_GI_CLASSIFY_RAYS / 4u;
    const uint replayValid = (backfaceCount >= deadThreshold) ? 0u : 1u;
    const uint storedValid = ((storedMeta & BAKED_GI_META_VALID) != 0u) ? 1u : 0u;
    const uint storedDead = ((storedMeta & BAKED_GI_META_DEAD_BACKFACE) != 0u) ? 1u : 0u;

    const float3 axisDir[6] = {
        float3( 1.0f,  0.0f,  0.0f),
        float3(-1.0f,  0.0f,  0.0f),
        float3( 0.0f,  1.0f,  0.0f),
        float3( 0.0f, -1.0f,  0.0f),
        float3( 0.0f,  0.0f,  1.0f),
        float3( 0.0f,  0.0f, -1.0f)
    };
    float clearance[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    uint openMask = 0u;
    float minClearance = 0.0f;
    uint blockedCount = 0u;
    [unroll]
    for (uint a = 0u; a < 6u; ++a)
    {
        float distanceM;
        if (TraceClearanceRay(worldPos, axisDir[a], probe, a, distanceM))
        {
            clearance[a] = distanceM;
            if (blockedCount == 0u || distanceM < minClearance)
                minClearance = distanceM;
            ++blockedCount;
        }
        else
        {
            openMask |= (1u << a);
        }
    }

    BakedGIProbeGeometryRecord rec = (BakedGIProbeGeometryRecord)0;
    rec.index = probe;
    rec.cellX = cell.x;
    rec.cellY = cell.y;
    rec.cellZ = cell.z;
    rec.latticePos = latticePos;
    rec.offset = offset;
    rec.offsetLength = length(offset);
    rec.worldPos = worldPos;
    rec.storedMeta = storedMeta;
    rec.storedValid = storedValid;
    rec.storedDeadBackface = storedDead;
    rec.backfaceCount = backfaceCount;
    rec.frontfaceCount = frontfaceCount;
    rec.missCount = missCount;
    rec.replayValid = replayValid;
    rec.validityMatch = (replayValid == storedValid) ? 1u : 0u;
    rec.clearancePosX = clearance[0];
    rec.clearanceNegX = clearance[1];
    rec.clearancePosY = clearance[2];
    rec.clearanceNegY = clearance[3];
    rec.clearancePosZ = clearance[4];
    rec.clearanceNegZ = clearance[5];
    rec.clearanceOpenMask = openMask;
    rec.minClearance = minClearance;
    rec.minClearanceOpen = (blockedCount == 0u) ? 1u : 0u;

    RWStructuredBuffer<BakedGIProbeGeometryRecord> outRecs = ResourceDescriptorHeap[Params.outUAVIdx];
    outRecs[dispatchThreadID.x] = rec;
}
