// BakedGI_ReceiverReadback.hlsl
// MCP receiver read: evaluate production baked GI at one picked surface.
// One thread. No ray query, no bake, no offset write.

#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants> FrameCB : register(b0);
#include "BakedGI.hlsli"

ConstantBuffer<BakedGIReceiverParams> Params : register(b2);

[numthreads(1, 1, 1)]
void ReceiverCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWStructuredBuffer<BakedGIReceiverRecord> outRec = ResourceDescriptorHeap[Params.outUAVIdx];

    const float3 worldPos = float3(Params.posX, Params.posY, Params.posZ);
    const float3 N = normalize(float3(Params.nX, Params.nY, Params.nZ));
    const float3 V = normalize(float3(Params.vX, Params.vY, Params.vZ));

    const BakedGIReceiverEval eval = SampleBakedGIReceiverFrom(
        FrameCB.bakedGIProbeSRVIndex, worldPos, N, V);

    BakedGIReceiverRecord rec = (BakedGIReceiverRecord)0;
    rec.biasedPos = eval.biasedPos;
    rec.cellX = eval.cell.x;
    rec.cellY = eval.cell.y;
    rec.cellZ = eval.cell.z;
    rec.tier = eval.tier;
    rec.probe0 = eval.probeIndex[0];
    rec.probe1 = eval.probeIndex[1];
    rec.probe2 = eval.probeIndex[2];
    rec.probe3 = eval.probeIndex[3];
    rec.probe4 = eval.probeIndex[4];
    rec.probe5 = eval.probeIndex[5];
    rec.probe6 = eval.probeIndex[6];
    rec.probe7 = eval.probeIndex[7];
    rec.irradiance = eval.irradiance;
    rec.irradianceLum = max(dot(eval.irradiance, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
    outRec[0] = rec;
}

[numthreads(1, 1, 1)]
void ReceiverWeightsCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWStructuredBuffer<BakedGIReceiverWeightsRecord> outRec = ResourceDescriptorHeap[Params.outUAVIdx];

    const float3 worldPos = float3(Params.posX, Params.posY, Params.posZ);
    const float3 N = normalize(float3(Params.nX, Params.nY, Params.nZ));
    const float3 V = normalize(float3(Params.vX, Params.vY, Params.vZ));

    outRec[0] = SampleBakedGIReceiverWeightsFrom(
        FrameCB.bakedGIProbeSRVIndex, worldPos, N, V);
}
