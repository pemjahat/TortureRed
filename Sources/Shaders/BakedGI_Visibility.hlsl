// =============================================================================
// BakedGI_Visibility.hlsl — step-3 visibility bake: per-probe octahedral
// depth-moment maps.
//
// One thread group per probe (16x16 threads = one interior texel each). Each
// texel traces 4 distance-only rays jittered within its cone — alpha-tested
// geometry occludes (same rule as the transport bake's V_i rays) — and stores
// (M1, M2) = (mean, mean-squared) hit distance, the two-moment shadow
// representation the runtime query feeds into the one-sided Chebyshev bound
// (BakedGI.hlsli). Variance from partially covered texels (window frames,
// foliage) is what softens the leak rejection into a penumbra.
//
// The padded 18x18 layout (one-texel border duplicating the seam-wrapped
// neighbor — BakedGIWrapVisTexel) makes the query's manual bilinear
// continuous across the octahedral fold.
//
// The same rays also fill the PER-BIN sky-visibility buffer (option A): each
// upper-hemisphere ray is assigned to its nearest of the 16 fold-bin directions
// (BakedGIDeltaDirection), and each bin stores its OPEN FRACTION — about 32
// rays per bin. The bin mean is the quadrature-correct V for the fold's 16-bin
// scheme, and the runtime FETCH blends it with the receiver's cage weights, so
// the sky ambient inherits the Chebyshev/backface leak gating. Groupshared
// counters accumulate the open/total ray counts per bin; the counts are order
// independent, so the atomics keep the pass deterministic.
//
// (History: this pass once also projected a raw SH9 sky-visibility field for
// the fold's per-probe V term. Option A removed that term — the ambient is
// fetch-side now — and the field retired with it, 2026-11-06.)
//
// Pure geometry — no lighting, no TOD dependence, baked once alongside the
// transport bake (dispatched from BakedGI::RecordBake on the same list).
// =============================================================================
#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants>    FrameCB : register(b0);
ConstantBuffer<BakedGIVisParams>  Vis     : register(b2);

// BakedGI.hlsli references FrameCB — include after the declarations above.
#include "BakedGI.hlsli"

#define VIS_RAYS_PER_TEXEL 4

groupshared float2 g_Moments[BAKED_GI_VIS_RES][BAKED_GI_VIS_RES];

// Per-bin sky-visibility ray counts (option A): open and total for each of
// the 16 fold bins, accumulated with InterlockedAdd straight from the ray
// loop. 2 * 16 * 4 B = 128 B of groupshared.
groupshared uint g_BinOpen[BAKED_GI_DIRECTIONS];
groupshared uint g_BinTotal[BAKED_GI_DIRECTIONS];

[numthreads(BAKED_GI_VIS_RES, BAKED_GI_VIS_RES, 1)]
void main(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    // Dispatch tiles probes across (x = BAKED_GI_VIS_DISPATCH_X, y): the X
    // dispatch cap is 65535 groups and the probe cap is 131072.
    // A single-probe rebake dispatches one group and names that probe here.
    uint probe = gid.y * BAKED_GI_VIS_DISPATCH_X + gid.x;
    if (Vis.singleProbeIndex != 0xFFFFFFFFu)
        probe = Vis.singleProbeIndex;
    if (probe >= Vis.probeCount)
        return; // group-uniform: safe before the groupshared barrier

    uint3 dims = uint3(Vis.dimX, Vis.dimY, Vis.dimZ);
    uint3 cell = uint3(probe % dims.x, (probe / dims.x) % dims.y, probe / (dims.x * dims.y));
    float3 gridMin  = float3(Vis.gridMinX, Vis.gridMinY, Vis.gridMinZ);
    float3 probePos = BakedGIProbeWorldPos(probe, cell, gridMin, Vis.spacing, Vis.probeOffsetSRVIdx);

    // --- Probe classification — one lane.
    //
    // 32 fixed full-sphere fibonacci rays. A backface hit (the surface normal
    // points along the ray) means the probe is on the far side of one-sided
    // geometry. The probe dies when at least 8 of the 32 rays are backfaces.
    // A miss is not a backface, so a probe in open air stays valid. No offset
    // is written here — a dead probe stays on its lattice point.
    if (gt.x == 0u && gt.y == 0u)
    {
        RWStructuredBuffer<uint> metaOut = ResourceDescriptorHeap[Vis.metaUAVIdx];

        uint numBackfaces = 0;

        [loop]
        for (uint r = 0; r < BAKED_GI_CLASSIFY_RAYS; ++r)
        {
            float3 dir = BakedGIClassifyDirection(r, BAKED_GI_CLASSIFY_RAYS);

            RayDesc ray;
            ray.Origin    = probePos + dir * 0.001f;
            ray.Direction = dir;
            ray.TMin      = 0.001f;
            ray.TMax      = 1e4f;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(g_Scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
            while (q.Proceed()) { /* non-opaque candidates do not block */ }

            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
                continue;

            // Same convention as the transport gather: normal pointing along
            // the ray is the far side of one-sided geometry.
            Surface surf;
            ResolveHitSurface(ray, q.CommittedRayT(), q.CommittedInstanceIndex(),
                              q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(), surf);
            if (dot(surf.normal, dir) >= 0.0f)
                ++numBackfaces;
        }

        const bool deadBackface = numBackfaces >= (BAKED_GI_CLASSIFY_RAYS / 4u); // >= 25% of 32 = 8

        uint m = 0u;
        if (!deadBackface)
            m |= BAKED_GI_META_VALID;
        else
            m |= BAKED_GI_META_DEAD_BACKFACE;
        metaOut[probe] = m;
    }

    // --- Interior texel moments: 4 jittered distance-only rays ---
    //
    // The bin counters must read zero before ANY thread's first InterlockedAdd,
    // so zero them here (16 lanes, one bin each) and barrier. The classification
    // block above touches no groupshared, so this barrier is the first the
    // group needs.
    if (gt.y == 0u && gt.x < BAKED_GI_DIRECTIONS)
    {
        g_BinOpen[gt.x]  = 0u;
        g_BinTotal[gt.x] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    RNG rng;
    rng.state = pcg_hash(probe * 7919u + gt.y * 61u + gt.x * 13u + 0x9e3779b9u);
    rng.inc   = 1;

    static const float2 kJitter[VIS_RAYS_PER_TEXEL] =
    {
        float2(-0.25f, -0.25f), float2(0.25f, -0.25f),
        float2(-0.25f,  0.25f), float2(0.25f,  0.25f)
    };

    float m1 = 0.0f, m2 = 0.0f;
    [loop]
    for (uint r = 0; r < VIS_RAYS_PER_TEXEL; ++r)
    {
        float2 uv  = ((float2(gt.xy) + 0.5f) + kJitter[r]) / (float)BAKED_GI_VIS_RES;
        float3 dir = BakedGIDecodeOcta(uv);

        RayDesc ray;
        ray.Origin    = probePos + dir * 0.001f;
        ray.Direction = dir;
        ray.TMin      = 0.001f;
        ray.TMax      = 1e4f;
        RayQuery<RAY_FLAG_NONE> q;
        // For chebyshev, first hit and end search is not suitable, because need to traverse and find closest
        // Hit and end search good for shadow test (it matter for find if ray blocked)
        q.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed()) { PROCESS_ALPHA_MASK(q, rng); }

        // Misses and hits beyond the sky distance are indistinguishable to a
        // receiver that is always within ~1.5 spacings of its cage probes.
        // skyDist = 2 x spacing (DDGI convention): a large constant (e.g. 100)
        // makes sky texels' M2 (10000) poison any bilinear mix they touch —
        // a 0.5% sky weight on a seam texel explodes the variance and the
        // Chebyshev bound passes the probe (jagged seam leak, ProbeGI3.rdc).
        const float skyDist = BAKED_GI_SKY_DISTANCE_SPACINGS * Vis.spacing;
        const bool  blocked = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
        float d = blocked ? min(q.CommittedRayT(), skyDist) : skyDist;
        m1 += d;
        m2 += d * d;

        // Sky visibility of the SAME ray, as a binary value with the cone V_i
        // rule: any committed triangle blocks. The scene holds triangle geometry
        // only, so this equals the cone test's `COMMITTED_NOTHING` here. The
        // moment distance clamp above takes no part in this decision, and no
        // second traversal happens.
        const float vis = blocked ? 0.0f : 1.0f;

        // Per-bin accumulation (option A): an UPPER ray lands in the fold bin
        // whose direction is closest to it (max dot). ~512 of the 1024 rays are
        // upper, so each bin gets ~32 samples; the stored fraction resolves a
        // sub-bin aperture to 1/32 steps. Lower rays carry no fold-bin sky.
        if (dir.y > 0.0f)
        {
            uint bestBin = 0u;
            float bestDot = -2.0f;
            [unroll]
            for (uint b = 0u; b < BAKED_GI_DIRECTIONS; ++b)
            {
                const float d = dot(dir, BakedGIDeltaDirection(b));
                if (d > bestDot) { bestDot = d; bestBin = b; }
            }
            InterlockedAdd(g_BinTotal[bestBin], 1u);
            if (vis > 0.0f)
                InterlockedAdd(g_BinOpen[bestBin], 1u);
        }
    }
    g_Moments[gt.y][gt.x] = float2(m1, m2) / (float)VIS_RAYS_PER_TEXEL;

    GroupMemoryBarrierWithGroupSync();

    // --- Padded write: 324 slots cooperatively over 256 threads; border
    // texels are the seam-wrapped interior copies (see BakedGIWrapVisTexel).
    RWStructuredBuffer<float2> visOut = ResourceDescriptorHeap[Vis.visUAVIdx];
    const uint probeBase = probe * BAKED_GI_VIS_STRIDE;
    [loop]
    for (uint i = gt.y * BAKED_GI_VIS_RES + gt.x; i < BAKED_GI_VIS_STRIDE;
         i += BAKED_GI_VIS_RES * BAKED_GI_VIS_RES)
    {
        int2 c  = int2((int)(i % BAKED_GI_VIS_PAD) - 1, (int)(i / BAKED_GI_VIS_PAD) - 1); // [-1,16]
        int2 ic = BakedGIWrapVisTexel(c);
        visOut[probeBase + i] = g_Moments[ic.y][ic.x];
    }

    // --- Per-bin sky visibility (option A): one lane for each of the 16 bins ---
    //
    // Lane (0, i) owns bin i. The counters are final after the barrier above
    // (every InterlockedAdd happened before it), so a plain read is race-free.
    // A bin that drew no upper ray (possible only by extreme sampling luck at
    // this ray count) reports zero rather than dividing by nothing.
    RWStructuredBuffer<float> skyVisBinsOut = ResourceDescriptorHeap[Vis.skyVisBinsUAVIdx];
    if (gt.x == 0u && gt.y < BAKED_GI_DIRECTIONS)
    {
        const uint total = g_BinTotal[gt.y];
        const float fraction = (total > 0u) ? (float)g_BinOpen[gt.y] / (float)total : 0.0f;
        skyVisBinsOut[probe * BAKED_GI_DIRECTIONS + gt.y] = fraction;
    }
}
