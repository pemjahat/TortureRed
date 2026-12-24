// BakedGI_ProbeDirectional.hlsl
// MCP directional irradiance: evaluate one probe's sky bounce, sun bounce,
// and sky ambient at a surface normal. One thread per requested probe.
// No ray query, no bake, no offset write.

#include "Common.hlsl"
#include "PBR.hlsl"

ConstantBuffer<BakedGIProbeDirectionalParams> Params : register(b2);

static const uint kLitSH9 = 9u;
static const uint kSkyVisBins = 16u;
static const uint kNoSRV = 0xFFFFFFFFu;

float Luminance(float3 rgb)
{
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

float3 EvalLitSH9(StructuredBuffer<float4> lit, uint probe, float basis[9])
{
    float3 E = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (uint lm = 0; lm < kLitSH9; ++lm)
        E += lit[probe * kLitSH9 + lm].rgb * basis[lm];
    return E;
}

[numthreads(64, 1, 1)]
void ProbeDirectionalCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x >= Params.probeCount)
        return;

    StructuredBuffer<uint> indices = ResourceDescriptorHeap[Params.indexSRVIdx];
    const uint probe = indices[dispatchThreadID.x];

    StructuredBuffer<uint>   meta   = ResourceDescriptorHeap[Params.metaSRVIdx];
    StructuredBuffer<float4> litSky = ResourceDescriptorHeap[Params.litSkySRVIdx];
    StructuredBuffer<float4> litSun = ResourceDescriptorHeap[Params.litSunSRVIdx];
    RWStructuredBuffer<BakedGIProbeDirectionalRecord> outRecs = ResourceDescriptorHeap[Params.outUAVIdx];

    const float3 N = normalize(float3(Params.nX, Params.nY, Params.nZ));
    float basis[9];
    EvalSH9Basis(N, basis);

    const float3 skyBounce = EvalLitSH9(litSky, probe, basis);
    const float3 sunBounce = EvalLitSH9(litSun, probe, basis);

    float3 skyAmbient = float3(0.0f, 0.0f, 0.0f);
    float visSum = 0.0f;
    BakedGIProbeDirectionalRecord rec = (BakedGIProbeDirectionalRecord)0;
    rec.index = probe;
    rec.valid = ((meta[probe] & 0x1u) != 0u) ? 1u : 0u;

    const bool hasSkyAmbient = (Params.visBinsSRVIdx != kNoSRV) &&
                               (Params.ambientMatrixSRVIdx != kNoSRV);
    if (hasSkyAmbient)
    {
        StructuredBuffer<float>  visBins   = ResourceDescriptorHeap[Params.visBinsSRVIdx];
        StructuredBuffer<float4> skyMatrix = ResourceDescriptorHeap[Params.ambientMatrixSRVIdx];
        [unroll]
        for (uint b = 0u; b < kSkyVisBins; ++b)
        {
            const float vis = visBins[probe * kSkyVisBins + b];
            visSum += vis;
            rec.skyVis[b] = vis;

            float3 binE = float3(0.0f, 0.0f, 0.0f);
            if (vis > 0.0f)
            {
                [unroll]
                for (uint lm = 0u; lm < kLitSH9; ++lm)
                    binE += skyMatrix[b * kLitSH9 + lm].rgb * vis * basis[lm];
            }
            rec.skyAmbientBin[b] = float4(binE, 0.0f);
            skyAmbient += binE;
        }
        rec.skyVisOpenMean = visSum / (float)kSkyVisBins;
    }

    const float3 total = skyBounce + sunBounce + skyAmbient;
    rec.skyBounce = skyBounce;
    rec.skyBounceLum = Luminance(skyBounce);
    rec.sunBounce = sunBounce;
    rec.sunBounceLum = Luminance(sunBounce);
    rec.skyAmbient = skyAmbient;
    rec.skyAmbientLum = Luminance(skyAmbient);
    rec.total = total;
    rec.totalLum = Luminance(total);
    rec.totalClamped = max(total, float3(0.0f, 0.0f, 0.0f));
    rec.totalClampedLum = Luminance(rec.totalClamped);

    outRecs[dispatchThreadID.x] = rec;
}
