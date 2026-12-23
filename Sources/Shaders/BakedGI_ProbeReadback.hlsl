// BakedGI_ProbeReadback.hlsl
// MCP irradiance read: copy live folded lighting for a short probe list.
// One thread per requested probe. No ray query, no bake, no offset write.

#include "Common.hlsl"

ConstantBuffer<BakedGIProbeIrradianceParams> Params : register(b2); // main root signature param 12

static const uint kLitSH9 = 9u;
static const uint kSkyVisBins = 16u;
static const uint kNoSRV = 0xFFFFFFFFu;

[numthreads(64, 1, 1)]
void ProbeIrradianceCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x >= Params.probeCount)
        return;

    StructuredBuffer<uint> indices = ResourceDescriptorHeap[Params.indexSRVIdx];
    const uint probe = indices[dispatchThreadID.x];

    StructuredBuffer<uint>   meta   = ResourceDescriptorHeap[Params.metaSRVIdx];
    StructuredBuffer<float4> lit    = ResourceDescriptorHeap[Params.litSRVIdx];
    StructuredBuffer<float4> litSky = ResourceDescriptorHeap[Params.litSkySRVIdx];
    StructuredBuffer<float4> litSun = ResourceDescriptorHeap[Params.litSunSRVIdx];
    RWStructuredBuffer<BakedGIProbeIrradianceRecord> outRecs = ResourceDescriptorHeap[Params.outUAVIdx];

    BakedGIProbeIrradianceRecord rec = (BakedGIProbeIrradianceRecord)0;
    rec.index = probe;
    rec.valid = ((meta[probe] & 0x1u) != 0u) ? 1u : 0u;
    rec.litTotalDC = lit[probe * kLitSH9 + 0u];
    rec.litSkyDC   = litSky[probe * kLitSH9 + 0u];
    rec.litSunDC   = litSun[probe * kLitSH9 + 0u];

    float3 ambient = float3(0.0f, 0.0f, 0.0f);
    float visSum = 0.0f;
    if (Params.visBinsSRVIdx != kNoSRV && Params.ambientMatrixSRVIdx != kNoSRV)
    {
        StructuredBuffer<float>  visBins   = ResourceDescriptorHeap[Params.visBinsSRVIdx];
        StructuredBuffer<float4> skyMatrix = ResourceDescriptorHeap[Params.ambientMatrixSRVIdx];
        [unroll]
        for (uint b = 0u; b < kSkyVisBins; ++b)
        {
            const float vis = visBins[probe * kSkyVisBins + b];
            visSum += vis;
            ambient += skyMatrix[b * kLitSH9 + 0u].rgb * vis;
        }
        rec.skyVisOpenMean = visSum / (float)kSkyVisBins;
    }
    rec.skyAmbientDC = float4(ambient, 0.0f);

    const float3 e = rec.litTotalDC.rgb + ambient;
    rec.irradianceLum = max(dot(e, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);

    outRecs[dispatchThreadID.x] = rec;
}
