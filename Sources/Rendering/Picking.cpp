#include "pch.h"

#include "Picking.h"
#include "Core/Utility.h"
#include "Graphics/GraphicsHelper.h"

#include <cstring>
#include <iostream>

bool Picking::CreateResources(ID3D12Device* device)
{
    if (!device)
        return false;

    if (!CreateStructuredBuffer(m_Out, sizeof(PickingRecord), 1,
                                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                "SB_PickingOut"))
    {
        std::cerr << "[Picking] Failed to create the pick output buffer" << std::endl;
        return false;
    }

    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(sizeof(PickingRecord));
    if (FAILED(device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&m_Readback))))
    {
        std::cerr << "[Picking] Failed to create the pick readback buffer" << std::endl;
        return false;
    }
    GraphicsHelper::SetObjectName(m_Readback.Get(), "RB_Picking");
    return true;
}

void Picking::CreatePipelines(ID3D12Device* device, ID3D12RootSignature* rootSignature)
{
    if (!device || !rootSignature)
        return;

    D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
    computeDesc.pRootSignature = rootSignature;

    auto pickCs = GraphicsHelper::CompileShader("Shaders/Picking.hlsl", "PickCS", "cs_6_6");
    if (!pickCs.empty())
    {
        computeDesc.CS = { pickCs.data(), pickCs.size() };
        device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_PickPSO));
    }
    else
    {
        std::cerr << "[Picking] PickCS compile failed" << std::endl;
    }

    auto sphereCs = GraphicsHelper::CompileShader("Shaders/Picking.hlsl", "SphereCS", "cs_6_6");
    if (!sphereCs.empty())
    {
        computeDesc.CS = { sphereCs.data(), sphereCs.size() };
        device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_SpherePSO));
    }
    else
    {
        std::cerr << "[Picking] SphereCS compile failed" << std::endl;
    }
}

void Picking::Clear()
{
    m_Surface = {};
}

bool Picking::Resolve(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList,
                      ID3D12RootSignature* rootSignature,
                      D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress,
                      GBuffer& gbuffer, uint32_t pixelX, uint32_t pixelY)
{
    if (!device || !cmdList || !rootSignature || !m_PickPSO || !m_Out.resource || m_Out.uavIndex < 0)
        return false;

    const D3D12_RESOURCE_STATES shaderRead =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    const D3D12_RESOURCE_STATES albedoState = gbuffer.albedo.state;
    const D3D12_RESOURCE_STATES normalState = gbuffer.normal.state;
    const D3D12_RESOURCE_STATES materialState = gbuffer.material.state;
    const D3D12_RESOURCE_STATES depthState = gbuffer.depth.state;

    gbuffer.albedo.Transition(cmdList, shaderRead);
    gbuffer.normal.Transition(cmdList, shaderRead);
    gbuffer.material.Transition(cmdList, shaderRead);
    gbuffer.depth.Transition(cmdList, shaderRead);

    m_Out.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    PickingParams params = {};
    params.pixelX = pixelX;
    params.pixelY = pixelY;
    params.outUAVIdx = (uint32_t)m_Out.uavIndex;

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(PickingParams) / 4, &params, 0);
    cmdList->SetPipelineState(m_PickPSO.Get());
    cmdList->Dispatch(1, 1, 1);

    D3D12_RESOURCE_BARRIER uav = CD3DX12_RESOURCE_BARRIER::UAV(m_Out.resource.Get());
    cmdList->ResourceBarrier(1, &uav);

    m_Out.Transition(cmdList, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList->CopyBufferRegion(m_Readback.Get(), 0, m_Out.resource.Get(), 0, sizeof(PickingRecord));
    m_Out.Transition(cmdList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    gbuffer.albedo.Transition(cmdList, albedoState);
    gbuffer.normal.Transition(cmdList, normalState);
    gbuffer.material.Transition(cmdList, materialState);
    gbuffer.depth.Transition(cmdList, depthState);

    return true;
}

bool Picking::FinishResolve()
{
    return Readback();
}

bool Picking::Readback()
{
    if (!m_Readback)
        return false;

    PickingRecord* rec = nullptr;
    if (FAILED(m_Readback->Map(0, nullptr, reinterpret_cast<void**>(&rec))))
        return false;

    if (rec->hit == 0u)
    {
        Clear();
        m_Readback->Unmap(0, nullptr);
        return true;
    }

    m_Surface.valid = true;
    m_Surface.pixelX = rec->pixelX;
    m_Surface.pixelY = rec->pixelY;
    m_Surface.worldPosition[0] = rec->worldPos.x;
    m_Surface.worldPosition[1] = rec->worldPos.y;
    m_Surface.worldPosition[2] = rec->worldPos.z;
    m_Surface.worldNormal[0] = rec->worldNormal.x;
    m_Surface.worldNormal[1] = rec->worldNormal.y;
    m_Surface.worldNormal[2] = rec->worldNormal.z;
    m_Surface.viewDirection[0] = rec->viewDir.x;
    m_Surface.viewDirection[1] = rec->viewDir.y;
    m_Surface.viewDirection[2] = rec->viewDir.z;
    m_Surface.albedo[0] = rec->albedo.x;
    m_Surface.albedo[1] = rec->albedo.y;
    m_Surface.albedo[2] = rec->albedo.z;
    m_Surface.roughness = rec->roughness;
    m_Surface.metallic = rec->metallic;
    m_Readback->Unmap(0, nullptr);
    return true;
}

void Picking::RecordSphere(ID3D12GraphicsCommandList* cmdList, ID3D12RootSignature* rootSignature,
                           D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress, uint32_t dataUAVIdx)
{
    if (!m_Surface.valid || !cmdList || !rootSignature || !m_SpherePSO)
        return;

    PickingSphereParams params = {};
    params.dataUAVIdx = dataUAVIdx;
    params.radius = kSphereRadius;
    params.centerX = m_Surface.worldPosition[0];
    params.centerY = m_Surface.worldPosition[1];
    params.centerZ = m_Surface.worldPosition[2];
    params.valid = 1u;

    cmdList->SetComputeRootSignature(rootSignature);
    cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
    cmdList->SetComputeRootConstantBufferView(0, frameCBAddress);
    cmdList->SetComputeRoot32BitConstants(12, sizeof(PickingSphereParams) / 4, &params, 0);
    cmdList->SetPipelineState(m_SpherePSO.Get());
    cmdList->Dispatch(1, 1, 1);

    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = nullptr;
    cmdList->ResourceBarrier(1, &uav);
}
