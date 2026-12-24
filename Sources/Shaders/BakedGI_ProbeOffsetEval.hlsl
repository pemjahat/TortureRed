// BakedGI_ProbeOffsetEval.hlsl
// MCP probe-offset evaluation: classify, measure clearance, estimate sky
// exposure, and optionally test a picked receiver at hypothetical positions.
// One thread per evaluated position. No bake, no offset write, no meta write.

#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants> FrameCB : register(b0);
#include "BakedGI.hlsli"

ConstantBuffer<BakedGIProbeOffsetEvalParams> Params : register(b2);

static const uint kStatusMiss = 0u;
static const uint kStatusFrontface = 1u;
static const uint kStatusBackface = 2u;

void TraceClassifyRay(float3 probePos, float3 dir,
                      out uint status, out float hitT)
{
    status = kStatusMiss;
    hitT = -1.0f;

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
    status = (dot(surf.normal, dir) >= 0.0f) ? kStatusBackface : kStatusFrontface;
}

bool TraceClosestHit(float3 origin, float3 dir, float tMax, uint seed,
                     out float hitT, out float3 hitNormal)
{
    hitT = -1.0f;
    hitNormal = float3(0.0f, 0.0f, 0.0f);

    RNG rng;
    rng.state = pcg_hash(seed);
    rng.inc = 1;

    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 0.001f;
    ray.TMax      = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) { PROCESS_ALPHA_MASK(q, rng); }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return false;

    Surface surf;
    ResolveHitSurface(ray, q.CommittedRayT(), q.CommittedInstanceIndex(),
                      q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(), surf);
    hitT = q.CommittedRayT();
    hitNormal = surf.normal;
    return true;
}

bool TraceClearanceRay(float3 probePos, float3 dir, uint evalIndex, uint axis, out float distanceM)
{
    distanceM = 0.0f;
    float hitT;
    float3 hitNormal;
    if (!TraceClosestHit(probePos + dir * 0.001f, dir, 1e4f,
                         evalIndex * 7919u + axis * 61u + 0x51ed270bu,
                         hitT, hitNormal))
        return false;
    distanceM = 0.001f + hitT;
    return true;
}

[numthreads(64, 1, 1)]
void ProbeOffsetEvalCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x >= Params.evalCount)
        return;

    StructuredBuffer<float4> offsets = ResourceDescriptorHeap[Params.offsetSRVIdx];
    RWStructuredBuffer<BakedGIProbeOffsetEvalRecord> outRecs = ResourceDescriptorHeap[Params.outUAVIdx];

    const float3 latticePos = float3(Params.latticeX, Params.latticeY, Params.latticeZ);
    const float3 currentPos = float3(Params.currentX, Params.currentY, Params.currentZ);
    const float3 offset = offsets[dispatchThreadID.x].xyz;
    const float3 worldPos = latticePos + offset;

    uint backfaceCount = 0u;
    uint frontfaceCount = 0u;
    uint missCount = 0u;
    [loop]
    for (uint r = 0u; r < BAKED_GI_CLASSIFY_RAYS; ++r)
    {
        const float3 dir = BakedGIClassifyDirection(r, BAKED_GI_CLASSIFY_RAYS);
        uint status;
        float hitT;
        TraceClassifyRay(worldPos, dir, status, hitT);
        if (status == kStatusMiss)
            ++missCount;
        else if (status == kStatusBackface)
            ++backfaceCount;
        else
            ++frontfaceCount;
    }

    const uint deadThreshold = BAKED_GI_CLASSIFY_RAYS / 4u;
    const uint replayValid = (backfaceCount >= deadThreshold) ? 0u : 1u;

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
        if (TraceClearanceRay(worldPos, axisDir[a], dispatchThreadID.x, a, distanceM))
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

    uint segmentHit = 0u;
    float segmentHitT = -1.0f;
    uint segmentHitBackface = 0u;
    float3 segmentHitNormal = float3(0.0f, 0.0f, 0.0f);
    const float3 move = worldPos - currentPos;
    const float moveLen = length(move);
    if (dispatchThreadID.x != 0u && moveLen > 1e-5f)
    {
        const float3 dir = move / moveLen;
        float hitT;
        float3 hitNormal;
        if (TraceClosestHit(currentPos + dir * 0.001f, dir, max(moveLen - 0.002f, 0.001f),
                            dispatchThreadID.x * 104729u + 0x9e3779b9u,
                            hitT, hitNormal))
        {
            segmentHit = 1u;
            segmentHitT = 0.001f + hitT;
            segmentHitNormal = hitNormal;
            segmentHitBackface = (dot(hitNormal, dir) >= 0.0f) ? 1u : 0u;
        }
    }

    uint skyOpenCount = 0u;
    const uint skySampleCount = max(Params.skySampleCount, 1u);
    [loop]
    for (uint s = 0u; s < skySampleCount; ++s)
    {
        const float3 dir = BakedGIDeltaDirection(s);
        float hitT;
        float3 hitNormal;
        if (!TraceClosestHit(worldPos + dir * 0.001f, dir, 1e4f,
                             dispatchThreadID.x * 224737u + s * 17u + 0x85ebca6bu,
                             hitT, hitNormal))
            ++skyOpenCount;
    }

    BakedGIProbeOffsetEvalRecord rec = (BakedGIProbeOffsetEvalRecord)0;
    rec.offset = offset;
    rec.offsetLength = length(offset);
    rec.worldPos = worldPos;
    rec.distanceMoved = moveLen;
    rec.replayValid = replayValid;
    rec.backfaceCount = backfaceCount;
    rec.frontfaceCount = frontfaceCount;
    rec.missCount = missCount;
    rec.clearancePosX = clearance[0];
    rec.clearanceNegX = clearance[1];
    rec.clearancePosY = clearance[2];
    rec.clearanceNegY = clearance[3];
    rec.clearancePosZ = clearance[4];
    rec.clearanceNegZ = clearance[5];
    rec.clearanceOpenMask = openMask;
    rec.minClearance = minClearance;
    rec.minClearanceOpen = (blockedCount == 0u) ? 1u : 0u;
    rec.segmentHit = segmentHit;
    rec.segmentHitT = segmentHitT;
    rec.segmentHitBackface = segmentHitBackface;
    rec.segmentHitNormal = segmentHitNormal;
    rec.skySampleCount = skySampleCount;
    rec.skyOpenCount = skyOpenCount;
    rec.skyOpenFraction = (float)skyOpenCount / (float)skySampleCount;
    rec.hasReceiver = Params.hasReceiver;

    if (Params.hasReceiver != 0u)
    {
        const float3 receiverPos = float3(Params.recX, Params.recY, Params.recZ);
        const float3 receiverN = float3(Params.nX, Params.nY, Params.nZ);
        const float3 toProbe = worldPos - receiverPos;
        const float dist = length(toProbe);
        rec.receiverDistance = dist;
        rec.receiverFacing = (dist < 1e-4f) ? 1.0f : saturate(dot(receiverN, toProbe / dist));
        rec.receiverVisible = 0u;
        if (dist > 1e-4f)
        {
            const float3 dir = toProbe / dist;
            float hitT;
            float3 hitNormal;
            rec.receiverVisible = TraceClosestHit(receiverPos + dir * 0.001f, dir,
                                                  max(dist - 0.002f, 0.001f),
                                                  dispatchThreadID.x * 196613u + 0x27d4eb2du,
                                                  hitT, hitNormal) ? 0u : 1u;
        }
        else
        {
            rec.receiverVisible = 1u;
        }
    }

    outRecs[dispatchThreadID.x] = rec;
}
