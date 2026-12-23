// Picking.hlsl
// On-demand resolve of one displayed-frame click from the G-buffer, plus the
// world-space wireframe sphere that marks the stored hit. Debug overlay only.

#include "Common.hlsl"
#include "DebugTextRender.hlsli"

ConstantBuffer<FrameConstants>       FrameCB : register(b0);
ConstantBuffer<PickingParams>        Pick    : register(b2);
ConstantBuffer<PickingSphereParams>  Sphere  : register(b2);

void WriteMiss(RWStructuredBuffer<PickingRecord> outRec)
{
    PickingRecord rec = (PickingRecord)0;
    rec.hit = 0u;
    rec.pixelX = Pick.pixelX;
    rec.pixelY = Pick.pixelY;
    outRec[0] = rec;
}

[numthreads(1, 1, 1)]
void PickCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWStructuredBuffer<PickingRecord> outRec = ResourceDescriptorHeap[Pick.outUAVIdx];

    const uint2 dims = uint2(FrameCB.screenWidth, FrameCB.screenHeight);
    if (Pick.pixelX >= dims.x || Pick.pixelY >= dims.y)
    {
        WriteMiss(outRec);
        return;
    }

    const uint2 pixel = uint2(Pick.pixelX, Pick.pixelY);
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[FrameCB.albedoIndex];
    Texture2D<float4> normalTex = ResourceDescriptorHeap[FrameCB.normalIndex];
    Texture2D<float4> materialTex = ResourceDescriptorHeap[FrameCB.materialIndex];
    Texture2D<float>  depthTex = ResourceDescriptorHeap[FrameCB.depthIndex];

    const float depth = depthTex.Load(int3(pixel, 0));
    if (depth <= 0.0f)
    {
        WriteMiss(outRec);
        return;
    }

    const float2 uv = ((float2)pixel + 0.5f) / (float2)dims;
    const float3 worldPos = ReconstructWorldPos(
        uv, depth, FrameCB.projectionInverse, FrameCB.viewInverse);
    float3 normal = normalTex.Load(int3(pixel, 0)).rgb * 2.0f - 1.0f;
    const float nLen = length(normal);
    normal = (nLen > 1e-6f) ? (normal / nLen) : float3(0.0f, 1.0f, 0.0f);

    const float4 albedo = albedoTex.Load(int3(pixel, 0));
    const float4 material = materialTex.Load(int3(pixel, 0));
    float3 viewDir = FrameCB.cameraPosition.xyz - worldPos;
    const float vLen = length(viewDir);
    viewDir = (vLen > 1e-6f) ? (viewDir / vLen) : float3(0.0f, 0.0f, 1.0f);

    PickingRecord rec = (PickingRecord)0;
    rec.hit = 1u;
    rec.pixelX = Pick.pixelX;
    rec.pixelY = Pick.pixelY;
    rec.worldPos = worldPos;
    rec.worldNormal = normal;
    rec.viewDir = viewDir;
    rec.albedo = albedo.rgb;
    rec.roughness = max(0.01f, material.r);
    rec.metallic = material.g;
    outRec[0] = rec;
}

float3 SpherePoint(float3 center, float radius, uint axis, float angle)
{
    const float c = cos(angle);
    const float s = sin(angle);
    if (axis == 0u)
        return center + radius * float3(0.0f, c, s);
    if (axis == 1u)
        return center + radius * float3(c, 0.0f, s);
    return center + radius * float3(c, s, 0.0f);
}

[numthreads(32, 1, 1)]
void SphereCS(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (Sphere.valid == 0u)
        return;

    const uint i = dispatchThreadID.x;
    if (i >= PICKING_SPHERE_SEGMENTS)
        return;

    DebugRenderContext ctx;
    ctx.DataUAVIdx = Sphere.dataUAVIdx;
    ctx.GlyphSRVIdx = 0u;
    ctx.FontSize = 0.0f;
    ctx._pad = 0u;

    const float3 center = float3(Sphere.centerX, Sphere.centerY, Sphere.centerZ);
    const float step = 6.28318530718f / (float)PICKING_SPHERE_SEGMENTS;
    const float a0 = step * (float)i;
    const float a1 = step * (float)(i + 1u);
    const float4 color = float4(1.0f, 0.85f, 0.15f, 1.0f);

    [unroll]
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        DebugAddLine(ctx,
                     SpherePoint(center, Sphere.radius, axis, a0),
                     SpherePoint(center, Sphere.radius, axis, a1),
                     color, false);
    }
}
