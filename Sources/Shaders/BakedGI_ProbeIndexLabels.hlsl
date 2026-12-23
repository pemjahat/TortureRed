// BakedGI_ProbeIndexLabels.hlsl
// Placement debug view: print the probe index of each nearby probe.
//
// CPU already kept the closest in-radius probes (valid and dead). This
// producer projects each offset world position to the backbuffer and appends
// the digits through DebugTextRender.hlsli. The end-of-frame overlay
// rasterizes the glyphs. One thread per kept probe.

#include "CommonTracing.hlsl"

ConstantBuffer<FrameConstants> FrameCB : register(b0);
#include "BakedGI.hlsli"
#include "DebugTextRender.hlsli"

ConstantBuffer<BakedGIProbeIndexLabelParams> Params : register(b2); // main root signature param 12

[numthreads(64, 1, 1)]
void ProbeIndexLabelsCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x >= Params.LabelCount)
        return;

    StructuredBuffer<uint> labels = ResourceDescriptorHeap[Params.ProbeIndexSRVIdx];
    const uint probe = labels[dispatchThreadID.x];

    const uint3 dims = uint3(FrameCB.bakedGIDimX, FrameCB.bakedGIDimY, FrameCB.bakedGIDimZ);
    const uint probeCount = dims.x * dims.y * dims.z;
    if (probe >= probeCount)
        return;

    const uint layerSize = dims.x * dims.y;
    const uint3 cell = uint3(probe % dims.x, (probe / dims.x) % dims.y, probe / layerSize);
    const float3 gridMin = float3(FrameCB.bakedGIGridMinX, FrameCB.bakedGIGridMinY, FrameCB.bakedGIGridMinZ);
    const float3 world = BakedGIProbeWorldPos(probe, cell, gridMin, FrameCB.bakedGISpacing,
                                              FrameCB.bakedGIProbeOffsetSRVIndex);

    const float4 clip = mul(float4(world, 1.0f), FrameCB.viewProjUnjittered);
    if (clip.w <= 1e-5f)
        return;

    const float3 ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0f || ndc.x > 1.0f || ndc.y < -1.0f || ndc.y > 1.0f)
        return;

    float2 px = float2(ndc.x * 0.5f + 0.5f, -ndc.y * 0.5f + 0.5f)
              * float2(Params.BackbufferWidth, Params.BackbufferHeight);
    const float labelW = Params.FontSize * 4.0f;
    const float labelH = Params.FontSize * 1.25f;
    px.x = clamp(px.x, 0.0f, max(Params.BackbufferWidth - labelW, 0.0f));
    px.y = clamp(px.y - labelH, 0.0f, max(Params.BackbufferHeight - labelH, 0.0f));

    // Black digits stay readable on the Placement cubes, which already use
    // green for valid and red for dead backface.
    const float4 color = float4(0.0f, 0.0f, 0.0f, 1.0f);

    DebugRenderContext ctx;
    ctx.DataUAVIdx  = Params.DataUAVIdx;
    ctx.GlyphSRVIdx = Params.GlyphSRVIdx;
    ctx.FontSize    = Params.FontSize;
    ctx._pad        = 0;

    DebugTextWriter w = CreateDebugTextWriter(ctx, px, color, 1.0f);
    w.Int((int)probe);
}
