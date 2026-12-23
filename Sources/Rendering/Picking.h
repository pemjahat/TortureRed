#pragma once

#include "Graphics/GraphicsTypes.h"
#include "Shared/SharedTypes.h"

// One stored screen pick. Independent of GI, MCP, and the probe grid.
struct PickedSurface
{
    bool valid = false;
    uint32_t pixelX = 0;
    uint32_t pixelY = 0;
    float worldPosition[3] = {};
    float worldNormal[3] = {};
    float viewDirection[3] = {};
    float albedo[3] = {};
    float roughness = 0.0f;
    float metallic = 0.0f;
};

class Picking
{
public:
    static constexpr float kSphereRadius = 0.08f;

    bool CreateResources(ID3D12Device* device);
    void CreatePipelines(ID3D12Device* device, ID3D12RootSignature* rootSignature);

    // Resolve one click against the last displayed G-buffer. The caller runs
    // this on a synced GPU before BeginFrame. Returns false only on a GPU/setup
    // failure; a sky miss is a successful resolve that clears the stored surface.
    bool Resolve(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                 ID3D12RootSignature* rootSignature,
                 D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                 GBuffer& gbuffer, uint32_t pixelX, uint32_t pixelY);

    // Map the readback after the resolve list has executed and the GPU is idle.
    bool FinishResolve();

    void Clear();
    const PickedSurface& GetSurface() const { return m_Surface; }
    bool HasSurface() const { return m_Surface.valid; }

    // Emit the three world-space rings into the debug-text line buffer.
    void RecordSphere(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSignature,
                      D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress, uint32_t dataUAVIdx);

private:
    bool Readback();

    PickedSurface m_Surface;
    GPUBuffer m_Out;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_Readback;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_PickPSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_SpherePSO;
};
