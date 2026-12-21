// =============================================================================
// Sky_BuildMatrix.hlsl — 16x9 sky ambient matrix from the live SkySH9.
//
// One thread for each of the 16 bake hemisphere directions. Thread i writes
//
//   M[i][lm] = (2pi/16) * L_sky(W_i) * A_l * Y_lm(W_i)
//
// L_sky is reconstructed from SkySH9, the same reconstruction the probe fold
// uses for sky bounce. The runtime fetch multiplies this block by the
// cage-blended per-bin visibility. The matrix is probe independent, so the
// sky pass writes it once when the sky rebakes.
// =============================================================================
#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants> FrameCB : register(b0);

// BakedGI.hlsli references FrameCB — include after the declaration above.
#include "BakedGI.hlsli"

[numthreads(BAKED_GI_DIRECTIONS, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    const uint bin = dtid.x;
    if (bin >= BAKED_GI_DIRECTIONS)
        return;

    StructuredBuffer<float4> skySH9 = ResourceDescriptorHeap[FrameCB.skySH9BufferIndex];
    RWStructuredBuffer<float4> skyMatrix = ResourceDescriptorHeap[FrameCB.skyMatrixUAVIdx];

    const float3 wi = BakedGIDeltaDirection(bin);
    float basis[9];
    EvalSH9Basis(wi, basis);

    // SkySH9 stores A_l * L_lm. Divide by A_l to recover radiance.
    float3 Lsky = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (uint skyLm = 0; skyLm < 9; ++skyLm)
        Lsky += skySH9[skyLm].rgb * basis[skyLm] / BakedGIA_l(skyLm);

    const float skyWeight = 2.0f * PI / (float)BAKED_GI_DIRECTIONS;
    [unroll]
    for (uint lm = 0; lm < 9; ++lm)
        skyMatrix[bin * 9u + lm] = float4(skyWeight * Lsky * BakedGIA_l(lm) * basis[lm], 0.0f);
}
