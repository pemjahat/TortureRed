// =============================================================================
// BakedGI_RayDebug.hlsl — on-demand re-trace of one probe's gather rays.
//
// DEBUG ONLY. This pass never runs in a normal frame. It re-runs the transport
// bake for ONE probe and writes evidence for the human.
//
// TWO RAY COUNTS, on purpose:
//   BAKE_RAYS  = 256 — what the bake traces for each direction. The replay must
//                      use the same count or the self-check compares unlike
//                      quantities.
//   DEBUG_RAYS = 64  — the record slots kept for each direction. The record
//                      buffer must not grow: see BakedGI::kRayDebugTableBase.
//
// WHAT THE 64 SLOTS HOLD. Not the first 64 rays. A ray carries a direct term
// only when NdotD * Vhit > 0 (BakedGI_Bake.hlsl:269), and those are the rays
// worth drawing, so they go FIRST, in ascending ray order. The rest of the slots
// hold the other rays at an even stride: the gather directions are uniform over
// the sphere and in random order, so every n-th one is a uniform subsample and
// the angular coverage of the sphere survives. If more than DEBUG_RAYS rays
// qualify, the ones with the largest NdotD * Vhit win and no context ray is
// kept. Every slot is always written: one branch of each case fills them all.
//
// TWO PASSES over the 256 rays. Pass 1 learns which rays qualify. Pass 2 writes
// the chosen records and accumulates the SH9 the self-check needs. The doubling
// is deliberate. The one-pass alternative holds 256 candidate records in
// groupshared (24 KB) and compacts them at the end; that is more code, and more
// ways to be silently wrong, in a pass whose whole job is to be trustworthy.
//
// REPRODUCTION RULE. Both passes must reproduce the bake's RNG stream EXACTLY.
// The stream is sequential (pcg state, next_float), so the direction of ray r
// depends on rays 0..r-1 and their shadow rays. Nothing draws from the stream
// before the gather loop. Each
// pass therefore starts at the same seed, in the same order, with the same ray
// flags, and draws for nothing else. Efb draws no random numbers, so pass 1
// skips EvalResponseIndirect and the two streams still agree. Lane 0 of each
// group does all the work.
//
// GUIDED STREAM. The replay targets the FINAL transport iteration, and that
// iteration is a GUIDED batch set (iterations > 0 are guided; the C++ asserts
// kBakeIterations >= 2). Per batch, the replay rebuilds the guide from
// respPrev with BakedGIGuideBuild — the same function, the same record slot,
// the same table content the bake read — then each guided ray draws three
// floats through BakedGIGuideSample at the top of its loop iteration, before
// its traversal, exactly as the bake does. The first
// BAKED_GI_GUIDE_UNIFORM_RAYS rays of a batch are the uniform fibonacci
// stratum and draw nothing. Iteration 0 is uniform and not replayed here: the
// self-check compares the FINAL table only.
//
// VERSION GATE. The bake and the replay ship in one binary, so a resident
// table always matches this sampler. The persisted path is the Probes/ cache,
// and the guided sampler bumps kProbeCacheVersion, so an old file is REJECTED
// at load. If any other path ever leaves a stale table resident, the
// self-check reports MISMATCH loudly — that is the gate working, not a
// defect to silence.
//
// ONE DELTA SOURCE at a time, chosen by RayDbg.source. The bake writes two tables
// for each probe: the sky quadrature (16 fibonacci bins, stride
// BAKED_GI_DIRECTIONS) and the sun hour states (17 states, stride
// BAKED_GI_SUN_STATES). The source selects the table, the stride, the record
// index, the delta direction AND the seed together, because each of those follows
// from the other two. The group that does the work is the record index itself, so
// a reader of the raw buffer sees the index its label reports:
//   SUN  group 0 only. The sun table has one record for each probe, so one group
//        traces it; the direction is the state's own, from RayDbg.sunDir.
//   SKY  EVERY group. Group d traces bin d, toward BakedGIDeltaDirection(d), and
//        its feedback reads the sky table's record d. One dump therefore fills
//        all 16 record groups, and the UI can then show any bin without a
//        second dump. The price is 16 traced directions instead of 1, which is
//        a real cost for one debug click and zero cost per frame.
//
// The gather loop stays rolled ([loop]). An unrolled RayQuery loop makes the
// driver's PSO compilation appear to hang (see RENDERCORE-MEMORY.md), and at 256
// rays it would be four times worse than the 64 it was measured at.
// =============================================================================
#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants>        FrameCB : register(b0);
ConstantBuffer<BakedGIRayDebugParams> RayDbg  : register(b2);

// BakedGI.hlsli references FrameCB — include after the declarations above.
#include "BakedGI.hlsli"

#define BAKE_RAYS   256u // must match GATHER_RAYS in BakedGI_Bake.hlsl
#define BAKE_BATCHES 8u  // must match GATHER_BATCHES in BakedGI_Bake.hlsl
#define TOTAL_BAKE_RAYS (BAKE_RAYS * BAKE_BATCHES)
#define DEBUG_RAYS  64u  // record slots for each direction; BakedGI::kDebugGatherRays
// The mixture's alpha is structural (alpha = 1/4): see BakedGI_Bake.hlsl.
#if (BAKE_RAYS != 4 * BAKED_GI_GUIDE_UNIFORM_RAYS)
#error "guided replay: the uniform stratum must be exactly 1/4 of a batch (alpha = 0.25)"
#endif

// Ray-record layout, in float4s for each ray. The re-accumulated table starts
// at BakedGI::kRayDebugTableBase, which the C++ side and BakedGI_Debug.hlsl
// both derive from DEBUG_RAYS — so this stride must stay DEBUG_RAYS, not
// BAKE_RAYS, or the table would land 302,592 B past the end of the buffer.
//   rec0 = (gather direction.xyz, hit distance)   rec1 = (diffuse albedo.rgb, NdotD)
//   rec2 = (L.rgb, Vhit)                          rec3 = (Efb.rgb, packed)
//   rec4 = (hit normal.xyz, instance index)       rec5 = (hit world pos.xyz, primitive index)
//   rec6 = (secondary ray payload.xyz, secondary status)
//   rec7 = (secondary distance, secondary instance, secondary primitive, 0)
// rec4/rec5 are the hit's identity. w = -1 marks "no surface", NOT 0: instance 0
// is a legal instance and a dump must not confuse the two. They are stored as
// plain FLOATS, not asfloat bit patterns, so a float-typed buffer dump prints an
// index as a number; instance counts are far below the 2^24 exact-integer limit.
//
// rec6/rec7 are the SECONDARY visibility ray of that hit: the shadow ray the bake
// fires from the hit toward the active delta direction W. The payload depends on
// the status in rec6.w (SharedTypes.h owns the whole layout and the three status
// values):
//   NONE     rec6.xyz = 0, rec7 = (-1, -1, -1, 0)
//   OPEN     rec6.xyz = W, rec7 = (-1, -1, -1, 0)     Vhit = 1
//   BLOCKED  rec6.xyz = the first committed hit position
//            rec7 = (distance, instance, primitive, 0) Vhit = 0
//
// Why the payload exists: a white Vhit is otherwise unverifiable. The record said
// "nothing blocked this ray" and carried no endpoint, so a floor that draws white
// could not be told apart from a ray that leaves the RT scene. With rec6/rec7 the
// viewer draws the segment and the reader sees WHERE the open ray goes.
//
// rec3.w packs  status + 4 * sourceRayIndex. BakedGI.hlsli owns the description
// and the decode (BakedGIRayRecStatus / BakedGIRayRecSourceRay).
// BAKED_GI_RAY_RECORD_F4 (SharedTypes.h) is the ONE stride definition: this file,
// BakedGI_Debug.hlsl and BakedGI::kRayRecordF4 all read it.
#define RAY_RECORDS_BASE   0u
#define RAY_RECORD_F4      BAKED_GI_RAY_RECORD_F4
#define RAY_DEBUG_TABLE_BASE (BAKED_GI_DIRECTIONS * DEBUG_RAYS * RAY_RECORD_F4)

// Selection state for ONE direction's group. Only lane 0 touches these, so they
// need no barrier: groupshared is simply a scratch block that a lone lane would
// otherwise spill into local memory. Eight batches use 16,384 B per group.
groupshared float g_q[TOTAL_BAKE_RAYS];    // NdotD * Vhit; 0 = no direct term
groupshared int   g_slot[TOTAL_BAKE_RAYS]; // record slot; -1 = not written

// ---------------------------------------------------------------------------
// Trilinear evaluation of a previous iteration's response table.
//
// COPIED VERBATIM from BakedGI_Bake.hlsl. Keep the two copies in step. The bake
// is the reference. This copy exists so the debug pass can reproduce the
// feedback term (Efb) of the final iteration without a change to the bake.
// ---------------------------------------------------------------------------
// stride/idx, exactly as BakedGI_Bake.hlsl's copy takes them: the SUN source reads
// the sun table with BAKED_GI_SUN_STATES and the dispatch's sunState, and the SKY
// source reads the sky table with BAKED_GI_DIRECTIONS and this group's own bin. A
// hardcoded 16 (or 17) here would read the wrong record and the self-check would
// report a MISMATCH that is purely an addressing difference.
float3 EvalResponseIndirect(StructuredBuffer<float4> resp, StructuredBuffer<float2> vis,
                            uint stride, uint idx,
                            float3 worldPos, float3 n, uint3 dims, float3 gridMin, float spacing,
                            uint offsetSRVIdx)
{
    // xq drives the trilinear CELL and the Chebyshev DISTANCE only; the
    // backface plane comes from the unpushed hit. Mirrors BakedGI_Bake.hlsl.
    float3 xq = worldPos + n * (0.1f * spacing);

    float3 t = clamp((xq - gridMin) / spacing,
                     float3(0.0f, 0.0f, 0.0f), dims - 1.0f);
    int3 base = int3(min(floor(t), max(dims - 2.0f, float3(0.0f, 0.0f, 0.0f))));
    float3 f  = t - base;

    float3 e[9] = (float3[9])0;
    float  wsum = 0.0f;
    [unroll]
    for (uint k = 0; k < 8; ++k)
    {
        int3 off = int3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        float3 w3 = lerp(float3(1.0f, 1.0f, 1.0f) - f, f, off);
        float w = w3.x * w3.y * w3.z;

        uint flat = BakedGIFlatten(base + off, dims);
        float3 p  = BakedGIProbeWorldPos(flat, uint3(base + off), gridMin, spacing, offsetSRVIdx);

        float3 toProbe = p - xq;
        float  dist    = length(toProbe);
        float  wFull;
        if (dist < 1e-4f)
        {
            wFull = w;
        }
        else
        {
            float3 dirv = toProbe / dist;
            float3 toHit = p - worldPos;
            float  dHit  = length(toHit);
            float  back  = (dHit < 1e-4f) ? 1.0f : saturate(dot(n, toHit / dHit));
            if (back <= 0.0f)
                continue;
            float2 m = BakedGISampleMoments(vis, flat, -dirv);
            wFull = w * back * BakedGIChebyshev(m, dist);
        }

        uint slot = (flat * stride + idx) * BAKED_GI_RESPONSE_F4;
        [unroll]
        for (uint lm = 0; lm < 9; ++lm)
            e[lm] += resp[slot + lm].rgb * wFull;
        wsum += wFull;
    }
    if (wsum < 1e-6f)
        return float3(0.0f, 0.0f, 0.0f);

    float basis[9];
    EvalSH9Basis(n, basis);
    float3 E = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (uint lm2 = 0; lm2 < 9; ++lm2)
        E += (e[lm2] / wsum) * basis[lm2];
    return max(E, float3(0.0f, 0.0f, 0.0f));
}

// The MONOCHROME sky table's spelling — COPIED VERBATIM from
// BakedGI_Bake.hlsl's mono function. Keep the copies in step; the bake is the
// reference. The SKY source reads this one, the SUN source reads the RGB one
// above: the anti-drift rule now covers a pair of formats, one per table.
float EvalResponseIndirectMono(StructuredBuffer<float> resp, StructuredBuffer<float2> vis,
                               uint stride, uint idx,
                               float3 worldPos, float3 n, uint3 dims, float3 gridMin, float spacing,
                               uint offsetSRVIdx)
{
    float3 xq = worldPos + n * (0.1f * spacing);

    float3 t = clamp((xq - gridMin) / spacing,
                     float3(0.0f, 0.0f, 0.0f), dims - 1.0f);
    int3 base = int3(min(floor(t), max(dims - 2.0f, float3(0.0f, 0.0f, 0.0f))));
    float3 f  = t - base;

    float e[9] = (float[9])0;
    float wsum = 0.0f;
    [unroll]
    for (uint k = 0; k < 8; ++k)
    {
        int3 off = int3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        float3 w3 = lerp(float3(1.0f, 1.0f, 1.0f) - f, f, off);
        float w = w3.x * w3.y * w3.z;

        uint flat = BakedGIFlatten(base + off, dims);
        float3 p  = BakedGIProbeWorldPos(flat, uint3(base + off), gridMin, spacing, offsetSRVIdx);

        float3 toProbe = p - xq;
        float  dist    = length(toProbe);
        float  wFull;
        if (dist < 1e-4f)
        {
            wFull = w;
        }
        else
        {
            float3 dirv = toProbe / dist;
            float3 toHit = p - worldPos;
            float  dHit  = length(toHit);
            float  back  = (dHit < 1e-4f) ? 1.0f : saturate(dot(n, toHit / dHit));
            if (back <= 0.0f)
                continue;
            float2 m = BakedGISampleMoments(vis, flat, -dirv);
            wFull = w * back * BakedGIChebyshev(m, dist);
        }

        uint slot = (flat * stride + idx) * BAKED_GI_RESPONSE_F;
        [unroll]
        for (uint lm = 0; lm < 9; ++lm)
            e[lm] += resp[slot + lm] * wFull;
        wsum += wFull;
    }
    if (wsum < 1e-6f)
        return 0.0f;

    float basis[9];
    EvalSH9Basis(n, basis);
    float E = 0.0f;
    [unroll]
    for (uint lm2 = 0; lm2 < 9; ++lm2)
        E += (e[lm2] / wsum) * basis[lm2];
    return max(E, 0.0f);
}

// ---------------------------------------------------------------------------
// One gather ray of the bake, replayed. Every RNG draw the bake makes for this
// ray happens inside here and nowhere else, so both passes consume the stream
// identically and cannot drift from the bake or from each other.
//
// Efb is NOT computed here: it draws nothing, so pass 1 can skip it.
// ---------------------------------------------------------------------------
struct RayProbe
{
    float3 gdir;     // the sampled gather direction
    float  t;        // committed distance; 1e4f on a miss
    float3 albedo;   // diffuse albedo at the hit, zero on a miss
    float3 normal;   // hit normal, zero on a miss
    float3 worldPos; // hit position, zero on a miss
    float  instance; // hit instance index; -1 on a miss
    float  prim;     // hit primitive index; -1 on a miss
    float  NdotD;    // max(0, dot(hit normal, wDelta))
    float  Vhit;     // 1 when the shadow ray from the hit commits nothing
    float  status;   // 0 = miss, 1 = backface reject, 2 = shaded
    float  q;        // NdotD * Vhit: the direct term's weight, 0 when it has none

    // The SECONDARY ray — the shadow ray that produces Vhit. rec6 and rec7 carry
    // these four fields. shadowXyz means one thing per status:
    //   NONE     zero
    //   OPEN     W, the unit active delta direction the ray was traced toward
    //   BLOCKED  the world position of the first committed hit
    float3 shadowXyz;
    float  shadowStatus; // BAKED_GI_RAY_SHADOW_NONE / _OPEN / _BLOCKED
    float  shadowDist;   // BLOCKED: committed ray T from the pushed origin. Else -1
    float  shadowInst;   // BLOCKED: committed instance index. Else -1
    float  shadowPrim;   // BLOCKED: committed primitive index. Else -1
};

RayProbe ProbeRay(inout RNG rng, float3 probePos, float3 wDelta, float3 gdir)
{
    RayProbe p;
    p.gdir     = gdir;
    p.t        = 1e4f;
    p.albedo   = float3(0.0f, 0.0f, 0.0f);
    p.normal   = float3(0.0f, 0.0f, 0.0f);
    p.worldPos = float3(0.0f, 0.0f, 0.0f);
    p.instance = -1.0f;
    p.prim     = -1.0f;
    p.NdotD    = 0.0f;
    p.Vhit     = 0.0f;
    p.status   = 0.0f;
    p.q        = 0.0f;
    p.shadowXyz    = float3(0.0f, 0.0f, 0.0f);
    p.shadowStatus = (float)BAKED_GI_RAY_SHADOW_NONE;
    p.shadowDist   = -1.0f;
    p.shadowInst   = -1.0f;
    p.shadowPrim   = -1.0f;

    // The caller supplies the rotated fibonacci direction. Only alpha-mask
    // traversal consumes the batch RNG, exactly as in BakedGI_Bake.hlsl.
    RayDesc gRay;
    gRay.Origin    = probePos;
    gRay.Direction = p.gdir;
    gRay.TMin      = 0.001f;
    gRay.TMax      = 1e4f;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFF, gRay);
    while (q.Proceed()) { PROCESS_ALPHA_MASK(q, rng); }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return p; // sky miss: status 0

    Surface surf;
    ResolveHitSurface(gRay, q.CommittedRayT(), q.CommittedInstanceIndex(),
                      q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(), surf);

    p.t        = q.CommittedRayT();
    p.albedo   = surf.albedo * (1.0f - surf.metallic);
    p.normal   = surf.normal;
    p.worldPos = surf.worldPos;
    p.instance = (float)q.CommittedInstanceIndex();
    p.prim     = (float)q.CommittedPrimitiveIndex();
    // The identity is filled for a BACKFACE REJECT as well as for a shaded hit:
    // the reject names a real surface too, and that surface is often the one
    // being hunted. NdotD/Vhit/q stay zero on a reject, because the bake skips it.
    p.status   = 1.0f;

    // Backface rejection, the bake's rule: a normal pointing along the gather ray
    // is the far side of single-sided geometry.
    if (dot(surf.normal, p.gdir) >= 0.0f)
        return p; // status 1

    p.NdotD = max(0.0f, dot(surf.normal, wDelta));
    if (p.NdotD > 0.0f)
    {
        RayDesc sRay;
        sRay.Origin    = surf.worldPos + surf.normal * 0.001f;
        sRay.Direction = wDelta;
        sRay.TMin      = 0.001f;
        sRay.TMax      = 1e4f;
        RayQuery<RAY_FLAG_NONE> sq;
        sq.TraceRayInline(g_Scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sRay);
        while (sq.Proceed()) { PROCESS_ALPHA_MASK(sq, rng); }

        // Vhit is computed from the SAME committed status this branch always used.
        // The record reads below only RE-READ that result, so the Vhit value the
        // direct term L uses cannot change.
        const bool open = (sq.CommittedStatus() == COMMITTED_NOTHING);
        p.Vhit = open ? 1.0f : 0.0f;

        if (open)
        {
            // Nothing was hit, so the payload is the direction the fan must draw.
            // W is unit by construction in both sources (the sun branch divides by
            // sunLen, and BakedGIDeltaDirection normalizes), so the viewer can
            // multiply it by a length cap directly.
            p.shadowXyz    = wDelta;
            p.shadowStatus = (float)BAKED_GI_RAY_SHADOW_OPEN;
        }
        else
        {
            // The first committed hit. The position is the ray endpoint, which is
            // the same expression ResolveHitSurface uses (ray.Origin + Direction *
            // T), so the red line ends on the surface that stopped the ray. No
            // vertex fetch: this is a debug pass and the exact point is already
            // determined by the ray.
            p.shadowXyz    = sRay.Origin + sRay.Direction * sq.CommittedRayT();
            p.shadowStatus = (float)BAKED_GI_RAY_SHADOW_BLOCKED;
            p.shadowDist   = sq.CommittedRayT();
            p.shadowInst   = (float)sq.CommittedInstanceIndex();
            p.shadowPrim   = (float)sq.CommittedPrimitiveIndex();
        }
    }
    p.status = 2.0f;
    p.q      = p.NdotD * p.Vhit;
    return p;
}

// The eight float4 of one record, assembled in ONE place so the three status
// cases cannot disagree about a field. rec3.w packs the status and the SOURCE ray
// index (BakedGI.hlsli). rec6/rec7 carry the secondary ray; ProbeRay fills all
// five of their fields in the branch that matches rec6.w, so this macro only
// copies them and never decides a value.
//
// A macro writes it, because a UAV object cannot be passed to a function
// portably across shader compilers.
#define WRITE_RECORD(dbg, recBase, slot, srcRay, p, L, Efb)                        \
    {                                                                              \
        const uint b_ = (recBase) + (slot) * RAY_RECORD_F4;                         \
        (dbg)[b_ + 0u] = float4((p).gdir, (p).t);                                   \
        (dbg)[b_ + 1u] = float4((p).albedo, (p).NdotD);                             \
        (dbg)[b_ + 2u] = float4((L), (p).Vhit);                                     \
        (dbg)[b_ + 3u] = float4((Efb), (p).status + 4.0f * (float)(srcRay));        \
        (dbg)[b_ + 4u] = float4((p).normal, (p).instance);                          \
        (dbg)[b_ + 5u] = float4((p).worldPos, (p).prim);                            \
        (dbg)[b_ + 6u] = float4((p).shadowXyz, (p).shadowStatus);                   \
        (dbg)[b_ + 7u] = float4((p).shadowDist, (p).shadowInst, (p).shadowPrim, 0.0f); \
    }

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    // One group for each direction. Lane 0 replays the sequence, because the
    // RNG stream is sequential (see the header).
    if (dtid.x != 0u)
        return;

    const uint dir = dtid.y;
    if (dir >= BAKED_GI_DIRECTIONS)
        return;

    const uint3 dims    = uint3(RayDbg.dimX, RayDbg.dimY, RayDbg.dimZ);
    const float spacing = RayDbg.spacing;
    const float3 gridMin = float3(RayDbg.gridMinX, RayDbg.gridMinY, RayDbg.gridMinZ);
    const uint probe = RayDbg.probeIndex;

    const uint3 cell = uint3(probe % dims.x, (probe / dims.x) % dims.y, probe / (dims.x * dims.y));
    const float3 probePos = BakedGIProbeWorldPos(probe, cell, gridMin, spacing, RayDbg.probeOffsetSRVIdx);

    // -------------------------------------------------------------------------
    // WHICH DELTA SOURCE, and therefore which table, stride, record index,
    // direction and seed. Any value other than SKY reads as SUN, so a
    // zero-initialised parameter block keeps the shipped behaviour.
    // -------------------------------------------------------------------------
    const bool skySource = (RayDbg.source == BAKED_GI_RAYDEBUG_SOURCE_SKY);

    // The ONE group that works, and the record index it belongs to.
    //   SKY  every group works: group d IS bin d, so one dispatch fills all 16
    //        record groups and the re-accumulated table's 16 slots.
    //   SUN  group 0 only, as shipped. One hour state was traced, so the other
    //        groups must stay untouched.
    // The group index IS the record index, so the record block and the
    // re-accumulated table land at the index the UI names.
    if (!skySource && dtid.y != 0u)
        return;

    // Record addressing. SUN: one of the 17 sun hour states, in the sun table.
    // SKY: this group's own sky bin, in the sky table. The two tables have
    // different strides, so this pair must move together with wDelta below.
    const uint kRespStride = skySource ? BAKED_GI_DIRECTIONS : BAKED_GI_SUN_STATES;
    const uint kRespIdx    = skySource ? dir : RayDbg.sunState;

    // wDelta. SUN is BakedGI_Bake.hlsl's sun expression VERBATIM, including the +Y
    // fallback for a zero sun. A different fallback traces a different ray, and the
    // self-check would then report a MISMATCH with no visible cause. SKY is the
    // bake's sky-transport expression VERBATIM: the fibonacci bin's own direction,
    // with no normalize of a passed-in vector, because the bake normalizes nothing
    // there either. The bin is THIS GROUP's index, not a root constant: that is
    // what lets one dispatch fill all 16 groups.
    float3 wDelta;
    if (skySource)
    {
        wDelta = BakedGIDeltaDirection(dir);
    }
    else
    {
        const float3 sunDir = float3(RayDbg.sunDirX, RayDbg.sunDirY, RayDbg.sunDirZ);
        const float  sunLen = length(sunDir);
        wDelta = (sunLen > 1e-6f) ? (sunDir / sunLen) : float3(0.0f, 1.0f, 0.0f);
    }

    RWStructuredBuffer<float4> debug     = ResourceDescriptorHeap[RayDbg.rayRecUAVIdx];
    // ONE descriptor index, TWO formats (the bake's dual declaration): the sky
    // table is monochrome scalars, the sun table is RGB float4s. The source
    // picks the spelling; the other declaration is dead code.
    StructuredBuffer<float4>   respPrevRGB  = ResourceDescriptorHeap[RayDbg.responsePrevSRVIdx];
    StructuredBuffer<float>    respPrevMono = ResourceDescriptorHeap[RayDbg.responsePrevSRVIdx];
    StructuredBuffer<float2>   visMom   = ResourceDescriptorHeap[RayDbg.visSRVIdx];

    // Resolve the record seed exactly as the bake does. Each batch derives its
    // own stream and rotation from this value. Both passes reset the stream for
    // every batch, so alpha-mask traversal stays identical to the bake.
    const uint seedDir = skySource ? dir
                                   : ((RayDbg.seedDir == 0xFFFFFFFFu) ? dir : RayDbg.seedDir);
    RNG rng;
    rng.inc = 1;

    // -------------------------------------------------------------------------
    // PASS 1 — which rays carry a direct term?
    //
    // NdotD * Vhit is 0 for a miss, for a backface reject, and for any hit the
    // traced delta direction does not reach. Only a non-zero product puts anything
    // into the direct half of L, so those rays are the evidence. Keep the weight
    // for every ray and decide the slots once the whole direction is known.
    //
    // The final bake iteration is GUIDED, so this pass rebuilds the guide per
    // batch and draws the sampling floats exactly as the bake did. The build
    // reads respPrev but draws nothing, so the two passes stay aligned.
    // -------------------------------------------------------------------------

    // The guide reads the thread's OWN record in respPrev, the same slot
    // arithmetic the bake's final iteration used for both tables — including
    // the FORMAT: the sky record is 9 scalars, the sun record 9 float4s.
    const uint guideSlot = (probe * kRespStride + kRespIdx)
                         * (skySource ? BAKED_GI_RESPONSE_F : BAKED_GI_RESPONSE_F4);

    [loop]
    for (uint b1 = 0; b1 < BAKE_BATCHES; ++b1)
    {
        const uint batchSeed = BakedGIBatchSeed(probe, seedDir, b1);
        const float3x3 rotation = BakedGIBatchRotation(batchSeed);
        rng.state = batchSeed;
        BakedGIGuide guide;
        if (skySource)
            guide = BakedGIGuideBuild(respPrevMono, guideSlot);
        else
            guide = BakedGIGuideBuild(respPrevRGB, guideSlot);
        [loop]
        for (uint r1 = 0; r1 < BAKE_RAYS; ++r1)
        {
            float w1; // the guide's weight multiplier; unused in this pass
            float3 gdir;
            if (r1 < BAKED_GI_GUIDE_UNIFORM_RAYS)
                gdir = BakedGIRotatedFibonacci(r1, BAKED_GI_GUIDE_UNIFORM_RAYS, rotation);
            else
                gdir = BakedGIGuideSample(guide, rng, w1);
            const RayProbe p1 = ProbeRay(rng, probePos, wDelta, gdir);
            g_q[b1 * BAKE_RAYS + r1] = p1.q;
        }
    }

    uint nQual = 0u; // rays that carry a direct term
    uint nCtx  = 0u; // rays that do not
    [loop]
    for (uint r2 = 0; r2 < TOTAL_BAKE_RAYS; ++r2)
    {
        if (g_q[r2] > 0.0f) ++nQual; else ++nCtx;
        g_slot[r2] = -1;
    }

    // Slots fill from 0 upward. Two cases, and the case is visible in the output
    // rather than recorded: case 1 leaves every slot holding a qualifier, so no
    // context ray has a record.
    //   case 0: nQual <= DEBUG_RAYS — every qualifier keeps its ray order, and
    //           the free slots take context rays at an even stride.
    //   case 1: nQual >  DEBUG_RAYS — the DEBUG_RAYS largest weights win, in
    //           descending order, and no context ray is kept.
    uint used = 0u;
    if (nQual <= DEBUG_RAYS)
    {
        for (uint r3 = 0; r3 < TOTAL_BAKE_RAYS; ++r3)
            if (g_q[r3] > 0.0f)
                g_slot[r3] = (int)used++;

        const uint ctxSlots = DEBUG_RAYS - used;
        if (ctxSlots > 0u && nCtx > 0u)
        {
            // Even stride over the context rays. They appear in random order, so
            // every n-th one is a uniform subsample of the sphere and not a
            // contiguous wedge of it.
            //
            // The stride is a FLOOR division and the count is capped, not the
            // other way round. Ceil division under-delivers: with nCtx = 252 and
            // ctxSlots = 60 it gives stride 5, which yields only 51 rays, and
            // nine slots would be left holding the previous dump's records. With
            // floor, nCtx / stride >= ctxSlots always, so wrote reaches ctxSlots
            // and every slot is written. That property is what makes the "no
            // unused slot" invariant below true.
            const uint stride = max(1u, nCtx / ctxSlots);
            uint ctxIndex = 0u;
            uint wrote    = 0u;
            [loop]
            for (uint r4 = 0; r4 < TOTAL_BAKE_RAYS && wrote < ctxSlots; ++r4)
            {
                if (g_q[r4] > 0.0f)
                    continue; // a qualifier already has its slot
                if ((ctxIndex % stride) == 0u)
                {
                    g_slot[r4] = (int)used++;
                    ++wrote;
                }
                ++ctxIndex;
            }
        }
    }
    else
    {
        // Selection sort, DEBUG_RAYS times: each pass takes the largest weight
        // not yet taken. 64 x 256 comparisons in one lane, which is nothing
        // against the 256 ray traversals around it.
        for (uint pick = 0; pick < DEBUG_RAYS; ++pick)
        {
            int   bestRay = -1;
            float bestQ   = 0.0f;
            [loop]
            for (uint r5 = 0; r5 < TOTAL_BAKE_RAYS; ++r5)
            {
                if (g_slot[r5] >= 0 || g_q[r5] <= 0.0f)
                    continue;
                if (g_q[r5] > bestQ)
                {
                    bestQ   = g_q[r5];
                    bestRay = (int)r5;
                }
            }
            if (bestRay < 0)
                break;
            g_slot[(uint)bestRay] = (int)used++;
        }
    }

    // -------------------------------------------------------------------------
    // PASS 2 — write the chosen records and accumulate the full SH9.
    //
    // The accumulation covers ALL BAKE_RAYS, not the 64 written: the self-check
    // compares the re-accumulated table against the stored one, and the stored
    // one was built from every ray. Accumulating only the written records would
    // turn the MATCH line into a lie.
    //
    // The FORMAT follows the source, exactly as the bake's sky/sun passes:
    // a SKY dump accumulates the MONOCHROME scalar table (albedo collapsed to
    // luminance), a SUN dump accumulates RGB. The records' L/Efb fields carry
    // the mono value broadcast to rgb, so the Ray Fan's channels read grayscale
    // for a sky dump — an honest display of scalar data.
    // -------------------------------------------------------------------------
    float3 meanRGB[9]  = (float3[9])0;
    float  meanMono[9] = (float[9])0;
    const uint recBase = RAY_RECORDS_BASE + (dir * DEBUG_RAYS) * RAY_RECORD_F4;

    [loop]
    for (uint b = 0; b < BAKE_BATCHES; ++b)
    {
        const uint batchSeed = BakedGIBatchSeed(probe, seedDir, b);
        const float3x3 rotation = BakedGIBatchRotation(batchSeed);
        rng.state = batchSeed;
        BakedGIGuide guide;
        if (skySource)
            guide = BakedGIGuideBuild(respPrevMono, guideSlot);
        else
            guide = BakedGIGuideBuild(respPrevRGB, guideSlot);
        float3 accRGB[9]  = (float3[9])0;
        float  accMono[9] = (float[9])0;

        [loop]
        for (uint r = 0; r < BAKE_RAYS; ++r)
        {
            const uint sourceRay = b * BAKE_RAYS + r;
            float  rayWeight = 1.0f;
            float3 gdir;
            if (r < BAKED_GI_GUIDE_UNIFORM_RAYS)
                gdir = BakedGIRotatedFibonacci(r, BAKED_GI_GUIDE_UNIFORM_RAYS, rotation);
            else
                gdir = BakedGIGuideSample(guide, rng, rayWeight);
            const RayProbe p = ProbeRay(rng, probePos, wDelta, gdir);

            // Misses and backface rejects carry no L or Efb. A shaded hit uses
            // the same previous-iteration feedback table as the bake — in the
            // source's own format.
            float3 L   = float3(0.0f, 0.0f, 0.0f);
            float3 Efb = float3(0.0f, 0.0f, 0.0f);
            if (p.status > 1.5f)
            {
                if (skySource)
                {
                    const float efbM = EvalResponseIndirectMono(respPrevMono, visMom, kRespStride, kRespIdx,
                                                                p.worldPos, p.normal, dims, gridMin, spacing,
                                                                RayDbg.probeOffsetSRVIdx);
                    const float lM = Luminance(p.albedo) / PI * (p.NdotD * p.Vhit + efbM);
                    Efb = efbM.xxx;
                    L   = lM.xxx;

                    float basis[9];
                    EvalSH9Basis(p.gdir, basis);
                    [unroll]
                    for (uint lm = 0; lm < 9; ++lm)
                        accMono[lm] += basis[lm] * lM * rayWeight;
                }
                else
                {
                    const float3 efbRGB = EvalResponseIndirect(respPrevRGB, visMom, kRespStride, kRespIdx,
                                                               p.worldPos, p.normal, dims, gridMin, spacing,
                                                               RayDbg.probeOffsetSRVIdx);
                    const float3 lRGB = p.albedo / PI * (p.NdotD * p.Vhit + efbRGB);
                    Efb = efbRGB;
                    L   = lRGB;

                    float basis[9];
                    EvalSH9Basis(p.gdir, basis);
                    [unroll]
                    for (uint lm = 0; lm < 9; ++lm)
                        accRGB[lm] += basis[lm] * lRGB * rayWeight;
                }
            }

            const int sl = g_slot[sourceRay];
            if (sl >= 0)
                WRITE_RECORD(debug, recBase, (uint)sl, sourceRay, p, L, Efb);
        }

        // Match the bake's running mean in the same order and precision. The
        // mixture's per-ray weight is already inside acc (rayWeight), so this
        // shared norm is the same expression the bake uses.
        const float norm = (4.0f * PI / (float)BAKE_RAYS);
        const float batchWeight = 1.0f / (float)(b + 1u);
        [unroll]
        for (uint lm = 0; lm < 9; ++lm)
        {
            const float3 batchRGB  = accRGB[lm] * norm * BakedGIA_l(lm);
            const float  batchMono = accMono[lm] * norm * BakedGIA_l(lm);
            meanRGB[lm]  = (b == 0u) ? batchRGB  : lerp(meanRGB[lm], batchRGB, batchWeight);
            meanMono[lm] = (b == 0u) ? batchMono : lerp(meanMono[lm], batchMono, batchWeight);
        }
    }

    // The self-check compares the final linear mean against the stored record.
    // The re-accumulated table keeps the debug buffer's float4 layout; the mono
    // value lands in channel 0 and the CPU readout reads exactly that channel.
    const uint tBase = RAY_DEBUG_TABLE_BASE + dir * BAKED_GI_RESPONSE_F4;
    [unroll]
    for (uint lm2 = 0; lm2 < 9; ++lm2)
    {
        debug[tBase + lm2] = skySource
            ? float4(meanMono[lm2], 0.0f, 0.0f, 0.0f)
            : float4(meanRGB[lm2], 0.0f);
    }
}
