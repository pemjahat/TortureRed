#include "pch.h"

#include "Renderer.h"
#include "Core/Model.h"
#include "Core/Utility.h"
#include <dxcapi.h>
#include <array>
#include <cassert>
#include <cstring>

Renderer::Renderer()
    : m_FrameIndex(0)
    , m_FenceValue(0)
    , m_FenceEvent(nullptr)
{
}

Renderer::~Renderer()
{
    Shutdown();
}

bool Renderer::InitializeNrd()
{
    return m_Denoise.Initialize(m_Device.Get(), m_CommandQueue.Get(), m_InternalWidth, m_InternalHeight);
}

void Renderer::ShutdownNrd()
{
    m_Denoise.Shutdown();
}

void Renderer::CreateRasterIndirectGIResources()
{
#if 0
    // -----------------------------------------------------------------------
    // Spatial irradiance cache buffers
    // -----------------------------------------------------------------------
    constexpr UINT MAX_ENTRIES  = 32768;
    constexpr UINT TOTAL_CELLS  = 262144;    // 32^3 * 8 cascades

    // Helper lambdas for creating raw (ByteAddressBuffer) and structured UAV buffers

    // Raw (RWByteAddressBuffer) — CreateBuffer default UAV is already RAW
    CreateBuffer(m_IrCacheMetaBuf,     16ULL,               D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, true);
    CreateBuffer(m_IrCacheGridMetaBuf, TOTAL_CELLS * 4ULL,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, true);
    CreateBuffer(m_IrCacheLifeBuf,     MAX_ENTRIES * 4ULL,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, true);
    CreateBuffer(m_IrCacheTraceArgsBuf,12ULL,               D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, true);

    // Structured (RWStructuredBuffer<T>) — CreateStructuredBuffer writes a correct UAV
    CreateStructuredBuffer(m_IrCachePoolBuf,       sizeof(UINT),      MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateStructuredBuffer(m_IrCacheEntryCellBuf,  sizeof(UINT),      MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateStructuredBuffer(m_IrCacheIrradianceBuf, sizeof(Reservoir), MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateStructuredBuffer(m_IrCacheIndirectionBuf,sizeof(UINT),      MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Position voting buffers
    CreateStructuredBuffer(m_IrCachePosBuf,        sizeof(float) * 4, MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateStructuredBuffer(m_IrCacheRepropBuf,      sizeof(float) * 4, MAX_ENTRIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateBuffer(m_IrCacheRepropCountBuf,           MAX_ENTRIES * 4ULL, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, true);

    // Fill the IrCacheBindlessIndices struct (all UAV indices)
    m_IrCacheIndices.MetaBufIdx             = (UINT)m_IrCacheMetaBuf.uavIndex;
    m_IrCacheIndices.PoolBufIdx             = (UINT)m_IrCachePoolBuf.uavIndex;
    m_IrCacheIndices.GridMetaBufIdx         = (UINT)m_IrCacheGridMetaBuf.uavIndex;
    m_IrCacheIndices.EntryCellBufIdx        = (UINT)m_IrCacheEntryCellBuf.uavIndex;
    m_IrCacheIndices.IrradianceBufIdx       = (UINT)m_IrCacheIrradianceBuf.uavIndex;
    m_IrCacheIndices.LifeBufIdx             = (UINT)m_IrCacheLifeBuf.uavIndex;
    m_IrCacheIndices.IndirectionBufIdx      = (UINT)m_IrCacheIndirectionBuf.uavIndex;
    m_IrCacheIndices.TraceArgsBufIdx        = (UINT)m_IrCacheTraceArgsBuf.uavIndex;
    m_IrCacheIndices.PosBufIdx             = (UINT)m_IrCachePosBuf.uavIndex;
    m_IrCacheIndices.RepropBufIdx          = (UINT)m_IrCacheRepropBuf.uavIndex;
    m_IrCacheIndices.ReproposalCountBufIdx = (UINT)m_IrCacheRepropCountBuf.uavIndex;
#endif

    // ------- SHaRC + split diffuse/specular buffers -------
    m_RestirGI.CreateResources(m_InternalWidth, m_InternalHeight);

    CreateTexture(m_RasterHdrOutputTex, m_InternalWidth, m_InternalHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, 1, 1, "Tex_RasterHdrOutput");
    // NRD/Denoise resources
    m_Denoise.CreateResources(m_InternalWidth, m_InternalHeight);
    // Universal interchange textures: SSO writes, NrdPackNoise+Lighting read
    CreateTexture(m_FinalDiffuseTex, m_InternalWidth, m_InternalHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FinalDiffuse");
    CreateTexture(m_FinalSpecularTex, m_InternalWidth, m_InternalHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FinalSpecular");

    InitializeNrd();
}

void Renderer::CreateRasterIndirectGIPipelines()
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
    computeDesc.pRootSignature = m_RootSignature.Get();

    auto CompileAndCreate = [&](const char* file, Microsoft::WRL::ComPtr<ID3D12PipelineState>& pso)
    {
        auto cs = GraphicsHelper::CompileShader(file, "main", "cs_6_6");
        if (!cs.empty())
        {
            computeDesc.CS = { cs.data(), cs.size() };
            m_Device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&pso));
        }
    };

#if 0
    CompileAndCreate("Shaders/IrCache_Pool_Init.hlsl",      m_IrCachePoolInitPSO);
    CompileAndCreate("Shaders/IrCache_Prepare_Age.hlsl",    m_IrCachePrepareAgePSO);
    CompileAndCreate("Shaders/IrCache_Age.hlsl",            m_IrCacheAgePSO);
    CompileAndCreate("Shaders/IrCache_Prepare_Trace.hlsl",  m_IrCachePrepareTracePSO);
    CompileAndCreate("Shaders/IrCache_Update.hlsl",         m_IrCacheUpdatePSO);
#endif

    // ------- SHaRC + split diffuse/specular PSOs -------
    m_RestirGI.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    auto nrdStoreSSO_CS   = GraphicsHelper::CompileShader("Shaders/NrdStoreShadingOutput.hlsl",         "main", "cs_6_6");

    // NRD PSOs
    m_Denoise.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    if (!nrdStoreSSO_CS.empty()) {
        computeDesc.CS = { nrdStoreSSO_CS.data(), nrdStoreSSO_CS.size() };
        m_Device->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&m_NrdStoreShadingOutputPSO));
    }

    // Seed file timestamps for hot-reload after all PSOs are initially created.
    CreateSkyPipelines();
    CreateRestirDIPipelines();
    SetupShaderTimestamps();

#if 0
    // Command signature for ExecuteIndirect dispatch (used by IrCache_Update indirect pass)
    D3D12_INDIRECT_ARGUMENT_DESC dispatchArg = {};
    dispatchArg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC csSigDesc = {};
    csSigDesc.ByteStride       = sizeof(D3D12_DISPATCH_ARGUMENTS);
    csSigDesc.NumArgumentDescs = 1;
    csSigDesc.pArgumentDescs   = &dispatchArg;
    m_Device->CreateCommandSignature(&csSigDesc, nullptr, IID_PPV_ARGS(&m_DispatchCommandSignature));

    // Probe sphere debug PSO (graphics, depth-read-only, alpha blend)
    {
        auto vs = GraphicsHelper::CompileShader("Shaders/IrCache_DebugSpheres.hlsl", "VSMain", "vs_6_6");
        auto ps = GraphicsHelper::CompileShader("Shaders/IrCache_DebugSpheres.hlsl", "PSMain", "ps_6_6");
        if (!vs.empty() && !ps.empty())
        {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature                          = m_RootSignature.Get();
            desc.VS                                      = { vs.data(), vs.size() };
            desc.PS                                      = { ps.data(), ps.size() };
            desc.RasterizerState                         = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT);
            desc.RasterizerState.FrontCounterClockwise   = TRUE;
            desc.RasterizerState.CullMode                = D3D12_CULL_MODE_BACK;
            // Depth: test against scene geometry, never write
            desc.DepthStencilState                       = CD3DX12_DEPTH_STENCIL_DESC(D3D12_DEFAULT);
            desc.DepthStencilState.DepthEnable           = TRUE;
            desc.DepthStencilState.DepthWriteMask        = D3D12_DEPTH_WRITE_MASK_ZERO;
            desc.DepthStencilState.DepthFunc             = D3D12_COMPARISON_FUNC_GREATER_EQUAL; // Reverse-Z
            // Alpha blend
            desc.BlendState                              = CD3DX12_BLEND_DESC(D3D12_DEFAULT);
            desc.BlendState.RenderTarget[0].BlendEnable  = TRUE;
            desc.BlendState.RenderTarget[0].SrcBlend     = D3D12_BLEND_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].DestBlend    = D3D12_BLEND_INV_SRC_ALPHA;
            desc.BlendState.RenderTarget[0].BlendOp      = D3D12_BLEND_OP_ADD;
            desc.BlendState.RenderTarget[0].SrcBlendAlpha  = D3D12_BLEND_ONE;
            desc.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
            desc.BlendState.RenderTarget[0].BlendOpAlpha   = D3D12_BLEND_OP_ADD;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            desc.SampleMask                              = UINT_MAX;
            desc.PrimitiveTopologyType                   = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets                        = 1;
            desc.RTVFormats[0]                           = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.DSVFormat                               = DXGI_FORMAT_D32_FLOAT;
            desc.SampleDesc.Count                        = 1;
            m_Device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&m_ProbeSphereDebugPSO));
        }
    }
#endif
}

// =============================================================================
// ReSTIR DI — Direct Illumination via spatiotemporal reservoir resampling
// =============================================================================

void Renderer::CreateRestirDIResources()
{
    m_RestirDI.CreateResources(m_InternalWidth, m_InternalHeight);
}

void Renderer::CreateRestirDIPipelines()
{
    m_RestirDI.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

void Renderer::DispatchRestirDI(class Model* model, const FrameConstants& frame)
{
    if (!frame.enableRestirDI) return;

    m_RestirDI.Execute(m_CommandList.Get(), m_RootSignature.Get(), model, frame,
                        m_FrameCB.gpuAddress, m_AccelStructure.GetTLASGPUAddress(),
                        m_DeferredLighting.GetLightsBufferGPUAddress(), m_DeferredLighting.GetLightLUTBufferGPUAddress(),
                        m_FullScreenDebugTex, m_FinalDiffuseTex, m_FinalSpecularTex,
                        m_NrdStoreShadingOutputPSO.Get(),
                        m_InternalWidth, m_InternalHeight);

    const bool diDebugActive = frame.restirDIDebugMode != RESTIR_DI_DEBUG_OFF;

    // When GI is disabled but NRD is enabled, trigger the NRD denoise pass here.
    // (When GI is enabled, NRDDenoise is called from DispatchRestirGI.)
    if (frame.enableNrdRelax != 0u && !frame.enableRestirGI)
    {
        NRDDenoise(frame);
        // m_NrdWasActiveLastFrame is set inside NRDDenoise on success.
    }
    else if (frame.enableNrdRelax == 0u && !frame.enableRestirGI)
    {
        // NRD disabled and GI disabled: transition Final* to SRV for Lighting.hlsl
        GraphicsHelper::TransitionResource(m_CommandList.Get(), m_FinalDiffuseTex,  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        GraphicsHelper::TransitionResource(m_CommandList.Get(), m_FinalSpecularTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // DI debug: FullScreenDebugTex UAV → SRV (only when GI is off;
    // when GI is on, DispatchRestirGI handles the SRV transition).
    if (diDebugActive && !frame.enableRestirGI)
    {
        D3D12_RESOURCE_BARRIER b = CD3DX12_RESOURCE_BARRIER::UAV(m_FullScreenDebugTex.resource.Get());
        m_CommandList->ResourceBarrier(1, &b);
        GraphicsHelper::TransitionResource(m_CommandList.Get(), m_FullScreenDebugTex,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
}


// =============================================================================
// Shader Hot-Reload Implementation
// =============================================================================

// ---------------------------------------------------------------------------
// SetupShaderTimestamps
// Scans Sources/Shaders/ recursively and caches the last-write-time of every
// .hlsl file.  Called once after all PSOs are first created.
// ---------------------------------------------------------------------------
void Renderer::SetupShaderTimestamps()
{
    namespace fs = std::filesystem;
    m_ShaderTimestamps.clear();

    fs::path shaderDir = fs::path(SHADER_SOURCE_DIR);

    std::error_code ec;
    for (const auto& dirEntry : fs::recursive_directory_iterator(shaderDir, ec))
    {
        if (!ec && dirEntry.is_regular_file() && dirEntry.path().extension() == ".hlsl")
        {
            std::error_code ec2;
            auto canonical = fs::weakly_canonical(dirEntry.path(), ec2).string();
            if (!ec2)
            {
                std::error_code ec3;
                auto t = fs::last_write_time(dirEntry.path(), ec3);
                if (!ec3) m_ShaderTimestamps[canonical] = t;
            }
        }
    }
    if (ec) {
        std::cout << "[HotReload] Error scanning " << shaderDir.string()
                  << ": " << ec.message() << std::endl;
    }
    std::cout << "[HotReload] Watching " << m_ShaderTimestamps.size()
              << " shader files under " << shaderDir.string() << std::endl;
}

// ---------------------------------------------------------------------------
// CheckAndReloadShaders
// Call once per frame.  If any watched .hlsl changed, GPU-syncs once then
// rebuilds ALL PSOs (graphics + compute).  This handles include changes too.
// ---------------------------------------------------------------------------
void Renderer::CheckAndReloadShaders()
{
    namespace fs = std::filesystem;

    bool anyChanged = false;
    for (const auto& [path, prevTime] : m_ShaderTimestamps)
    {
        std::error_code ec;
        auto curTime = fs::last_write_time(path, ec);
        if (!ec && curTime != prevTime)
        {
            anyChanged = true;
            break;
        }
    }

    if (!anyChanged) return;

    WaitForPreviousFrame();
    GraphicsHelper::InvalidateShaderCache();

    std::cout << "[HotReload] Shader change detected - rebuilding all PSOs..." << std::endl;

    // CreatePipelineState rebuilds all graphics PSOs; it also calls
    // CreateRayTracingPipeline() internally when RT is supported.
    CreatePipelineState();

    CreateMeshletPipelines();

    // CreateRasterIndirectGIPipelines rebuilds all compute GI/SHaRC/ReSTIR PSOs
    // and calls SetupShaderTimestamps() at the end to refresh the timestamp map.
    CreateRasterIndirectGIPipelines();

    // Rebuild TAA PSOs
    CreateTaaPipelines();

    std::cout << "[HotReload] Done." << std::endl;
}


bool Renderer::Initialize(HWND hwnd)
{
    UINT dxgiFactoryFlags = 0;

    // Enable the debug layer (requires the Graphics Tools "optional feature").
    {
        Microsoft::WRL::ComPtr<ID3D12Debug> debugController;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController))))
        {
            debugController->EnableDebugLayer();
            dxgiFactoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
        }
    }

    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    CHECK_HR(CreateDXGIFactory2(dxgiFactoryFlags, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2 failed");

    // Create device
    Microsoft::WRL::ComPtr<IDXGIAdapter1> hardwareAdapter;
    GetHardwareAdapter(factory.Get(), &hardwareAdapter);

    CHECK_HR(D3D12CreateDevice(
        hardwareAdapter.Get(),
        D3D_FEATURE_LEVEL_11_0,
        IID_PPV_ARGS(&m_Device)
    ), "D3D12CreateDevice failed");

    // Pin GPU clocks for stable profiling/debugging timestamps. Requires Windows
    // Developer Mode or an elevated process; harmless warning otherwise.
    // Call once, right after device creation (per Microsoft docs).
    {
        HRESULT hrStable = m_Device->SetStablePowerState(TRUE);
        if (FAILED(hrStable))
            std::cerr << "[Renderer] SetStablePowerState failed (0x" << std::hex << hrStable << std::dec
                      << ") — enable Developer Mode or run elevated; GPU clocks will boost normally" << std::endl;
    }

    // QI to ID3D12Device2 for CreatePipelineState (pipeline state streams, required for Mesh Shader PSOs)
    CHECK_HR(m_Device->QueryInterface(IID_PPV_ARGS(&m_Device2)), "QueryInterface ID3D12Device2 failed");

    // Check for Ray Tracing support
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5 = {};
    if (SUCCEEDED(m_Device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options5, sizeof(options5))))
    {
        m_RayTracingSupported = (options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1);
    }
    std::cout << "Ray Tracing Supported: " << (m_RayTracingSupported ? "Yes" : "No") << std::endl;

    // Check for Mesh Shader support
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7 = {};
        if (SUCCEEDED(m_Device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &options7, sizeof(options7))))
        {
            m_MeshShaderSupported = (options7.MeshShaderTier >= D3D12_MESH_SHADER_TIER_1);
        }
    }
    std::cout << "Mesh Shader Supported: " << (m_MeshShaderSupported ? "Yes" : "No") << std::endl;

    // Create command queue
    D3D12_COMMAND_QUEUE_DESC queueDesc = {};
    queueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;

    CHECK_HR(m_Device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&m_CommandQueue)), "CreateCommandQueue failed");

    // Create copy queue
    D3D12_COMMAND_QUEUE_DESC copyQueueDesc = {};
    copyQueueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    copyQueueDesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    CHECK_HR(m_Device->CreateCommandQueue(&copyQueueDesc, IID_PPV_ARGS(&m_CopyQueue)), "CreateCommandQueue (copy) failed");

    // Create swap chain
    DXGI_SWAP_CHAIN_DESC1 swapChainDesc = {};
    swapChainDesc.BufferCount = 2;
    swapChainDesc.Width = WINDOW_WIDTH;
    swapChainDesc.Height = WINDOW_HEIGHT;
    swapChainDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    swapChainDesc.SampleDesc.Count = 1;

    Microsoft::WRL::ComPtr<IDXGISwapChain1> swapChain;
    CHECK_HR(factory->CreateSwapChainForHwnd(
        m_CommandQueue.Get(),
        hwnd,
        &swapChainDesc,
        nullptr,
        nullptr,
        &swapChain
    ), "CreateSwapChainForHwnd failed");

    CHECK_HR(swapChain.As(&m_SwapChain), "SwapChain As failed");

    m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();

    GraphicsHelper::Initialize(m_Device.Get());

    // Create render target view for each frame
    for (UINT n = 0; n < 2; n++)
    {
        CHECK_HR(m_SwapChain->GetBuffer(n, IID_PPV_ARGS(&m_RenderTargets[n])), "GetBuffer failed");
        m_Device->CreateRenderTargetView(m_RenderTargets[n].Get(), nullptr, GraphicsHelper::GetRTVCPUHandle(GraphicsHelper::AllocateRTV()));
    }

    // Create constant buffers
    if (!CreateBuffer(m_FrameCB, (sizeof(FrameConstants) + 255) & ~255, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false, "CB_FrameConstants"))
    {
        std::cerr << "Failed to create frame constant buffer" << std::endl;
        return false;
    }

    // Frozen snapshot bound to cull dispatches while freeze culling is enabled
    if (!CreateBuffer(m_CullFrameCB, (sizeof(FrameConstants) + 255) & ~255, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false, false, "CB_CullFrameConstants"))
    {
        std::cerr << "Failed to create cull frame constant buffer" << std::endl;
        return false;
    }

    // Create GBuffer — initially at WINDOW_WIDTH x WINDOW_HEIGHT.
    // Will be recreated at internal resolution by CreateInternalResolutionResources().
    CreateGBuffer(WINDOW_WIDTH, WINDOW_HEIGHT);

    // Create Shadow Map
    if (!m_Shadow.CreateResources())
    {
        return false;
    }

    // Create Path Tracer / ReSTIR GI / RTXDI resources
    if (m_RayTracingSupported)
    {
        if (!m_PathTracing.CreateResources(m_Device.Get(), m_RayTracingSupported, m_InternalWidth, m_InternalHeight))
        {
            std::cerr << "Failed to create path tracing resources" << std::endl;
            return false;
        }

        if (!CreateTexture(m_FullScreenDebugTex, WINDOW_WIDTH, WINDOW_HEIGHT, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FullScreenDebug"))
        {
            std::cerr << "Failed to create full-screen debug texture" << std::endl;
            return false;
        }
    }

    // Create command allocator
    CHECK_HR(m_Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_CommandAllocator)), "CreateCommandAllocator failed");

    // Create command list
    CHECK_HR(m_Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_CommandAllocator.Get(), nullptr, IID_PPV_ARGS(&m_CommandList)), "CreateCommandList failed");
    CHECK_HR(m_CommandList->Close(), "CommandList Close failed");

    // One DIRECT list per worker slot (Sky, DDGI), each with a 2-deep allocator.
    for (uint32_t slot = 0; slot < kWorkerSlotCount; ++slot)
    {
        WorkerCommandContext& worker = m_Workers[slot];
        for (uint32_t i = 0; i < 2u; ++i)
            CHECK_HR(m_Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&worker.allocators[i])), "CreateCommandAllocator (worker) failed");
        CHECK_HR(m_Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, worker.allocators[0].Get(), nullptr, IID_PPV_ARGS(&worker.cmdList)), "CreateCommandList (worker) failed");
        CHECK_HR(worker.cmdList->Close(), "Worker CommandList Close failed");
    }

    // Create fence
    CHECK_HR(m_Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_Fence)), "CreateFence failed");
    m_FenceValue = 1;

    m_FenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (m_FenceEvent == nullptr)
    {
        std::cerr << "CreateEvent failed" << std::endl;
        return false;
    }

    // Create root signature and pipeline state
    CreateRootSignature();
    CreatePipelineState();

    // Check for SM 6.8 support
    D3D12_FEATURE_DATA_SHADER_MODEL shaderModel = { D3D_SHADER_MODEL_6_8 };
    if (FAILED(m_Device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel))))
    {
        shaderModel.HighestShaderModel = (D3D_SHADER_MODEL)0; // Unknown
    }
    printf("Max supported shader model: %u.%u\n", (shaderModel.HighestShaderModel >> 4) & 0xF, shaderModel.HighestShaderModel & 0xF);

    if (shaderModel.HighestShaderModel < D3D_SHADER_MODEL_6_8)
    {
        printf("Shader Model 6.8 is NOT supported. Please ensure Agility SDK is loaded correctly.\n");
    }
    else
    {
        printf("Shader Model 6.8 is confirmed supported!\n");
    }

    std::cout << "Renderer initialized successfully!" << std::endl;

    // Meshlet pipeline resources and PSOs
    CreateMeshletResources();
    CreateMeshletPipelines();

    // GPU on-screen debug text renderer
    if (!m_DebugTextRenderer.Initialize(m_Device.Get(), m_CommandQueue.Get(), m_RootSignature.Get()))
    {
        std::cerr << "Failed to initialize debug text renderer" << std::endl;
        return false;
    }

    if (!m_Picking.CreateResources(m_Device.Get()))
    {
        std::cerr << "Failed to initialize picking resources" << std::endl;
        return false;
    }

    return true;
}

void Renderer::Shutdown()
{
    // Wait for the GPU to be done with all resources
    WaitForPreviousFrame();

    ShutdownNrd();

    GraphicsHelper::Shutdown();

    // Cleanup constant buffers
    if (m_FrameCB.resource && m_FrameCB.cpuPtr)
    {
        m_FrameCB.resource->Unmap(0, nullptr);
        m_FrameCB.cpuPtr = nullptr;
    }

    if (m_FenceEvent)
    {
        CloseHandle(m_FenceEvent);
        m_FenceEvent = nullptr;
    }

    m_AccelStructure.Reset();
}

void Renderer::Resize(uint32_t width, uint32_t height)
{
    // Implementation for window resize - would need to recreate swap chain and depth buffer
    // For now, just a placeholder
}

void Renderer::BeginFrame()
{
    // Record commands
    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");
    for (WorkerCommandContext& worker : m_Workers)
        worker.used = false;

    // Bind the command list to the microprofile GPU context so MICROPROFILE_SCOPEGPUI works
    MICROPROFILE_GPU_SET_CONTEXT(m_CommandList.Get(), MicroProfileGetGlobalGpuThreadLog());

    // Set descriptor heaps
    ID3D12DescriptorHeap* heaps[] = { GraphicsHelper::GetSRVHeap() };
    m_CommandList->SetDescriptorHeaps(_countof(heaps), heaps);

    // Set necessary state
    m_CommandList->SetGraphicsRootSignature(m_RootSignature.Get());

    // Set Frame constant buffer (viewProj)
    m_CommandList->SetGraphicsRootConstantBufferView(0, m_FrameCB.gpuAddress);

    // Bind TLAS for ray-traced shadows in pixel shader
    m_CommandList->SetGraphicsRootShaderResourceView(3, m_AccelStructure.GetTLASGPUAddress());

    // Bind Lights Buffer (t0, space2) - root parameter 9
    m_CommandList->SetGraphicsRootShaderResourceView(9, m_DeferredLighting.GetLightsBufferGPUAddress());
    m_CommandList->SetGraphicsRootShaderResourceView(10, m_DeferredLighting.GetLightLUTBufferGPUAddress()); // Light LUT (t1, space2)

    D3D12_VIEWPORT viewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(m_InternalWidth), static_cast<float>(m_InternalHeight));
    D3D12_RECT scissorRect = CD3DX12_RECT(0, 0, m_InternalWidth, m_InternalHeight);
    m_CommandList->RSSetViewports(1, &viewport);
    m_CommandList->RSSetScissorRects(1, &scissorRect);

    m_CommandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
}

void Renderer::EndFrame()
{
    // Transition back buffer to present state
    GraphicsHelper::TransitionResource(m_CommandList.Get(), (m_RenderTargets[m_FrameIndex].Get()), m_BackBufferStates[m_FrameIndex], D3D12_RESOURCE_STATE_PRESENT);

    CHECK_HR(m_CommandList->Close(), "CommandList Close failed");

    // Sky, then DDGI, then the main list. Submission order is the GPU order:
    // DDGI samples the cubemap the Sky list uploads, and lighting reads both.
    // Each producing pass already ends on its own transition or UAV barrier.
    ID3D12CommandList* lists[kWorkerSlotCount + 1] = {};
    UINT listCount = 0;
    for (const WorkerCommandContext& worker : m_Workers)
    {
        if (worker.used && worker.cmdList)
            lists[listCount++] = worker.cmdList.Get();
    }
    lists[listCount++] = m_CommandList.Get();
    m_CommandQueue->ExecuteCommandLists(listCount, lists);

    // Present the frame
    CHECK_HR(m_SwapChain->Present(1, 0), "Present failed");

    // Wait for the GPU to finish
    WaitForPreviousFrame();
}

// =============================================================================
// Multithreaded recording (research) — the worker chunk's list lifecycle.
// =============================================================================

WorkerCommandContext& Renderer::WorkerAt(uint32_t slot)
{
    assert(slot < kWorkerSlotCount);
    return m_Workers[slot];
}

const WorkerCommandContext& Renderer::WorkerAt(uint32_t slot) const
{
    assert(slot < kWorkerSlotCount);
    return m_Workers[slot];
}

void Renderer::EnsureWorkerGpuLogs()
{
    // Main thread, before the tasks are submitted. One log per list, because
    // the two workers record at the same time. One queue for both: the main
    // thread copies them in submission order after the join.
    for (WorkerCommandContext& worker : m_Workers)
    {
        if (!worker.gpuLog)
            worker.gpuLog = MicroProfileThreadLogGpuAlloc();
    }
    if (m_WorkerGpuQueue < 0)
        m_WorkerGpuQueue = MicroProfileInitGpuQueue("GPU-Worker");
}

void Renderer::ReleaseWorkerGpuLogs()
{
    // Before MicroProfileShutdown, which asserts every GPU log was freed.
    for (WorkerCommandContext& worker : m_Workers)
    {
        if (!worker.gpuLog)
            continue;
        MicroProfileThreadLogGpuFree(worker.gpuLog);
        worker.gpuLog = nullptr;
        worker.gpuWorkPending = false;
    }
    if (m_WorkerGpuQueue >= 0)
    {
        MicroProfileFreeGpuQueue(m_WorkerGpuQueue);
        m_WorkerGpuQueue = -1;
    }
}

void Renderer::MarkWorkerSlotUsed(uint32_t slot)
{
    WorkerAt(slot).used = true;
}

MicroProfileThreadLogGpu* Renderer::GetWorkerGpuLog(uint32_t slot) const
{
    return WorkerAt(slot).gpuLog;
}

void Renderer::SubmitWorkerGpuTimestamps()
{
    // Main thread, after WaitIdle. MicroProfileFlip later zeroes every GPU
    // log's put cursor, so the copy has to happen first.
    if (m_WorkerGpuQueue < 0)
        return;
    for (WorkerCommandContext& worker : m_Workers)
    {
        if (!worker.gpuWorkPending)
            continue;
        worker.gpuWorkPending = false;
        MICROPROFILE_GPU_SUBMIT(m_WorkerGpuQueue, worker.gpuWork);
    }
}

ID3D12GraphicsCommandList* Renderer::BeginWorkerRecording(uint32_t slot)
{
    MICROPROFILE_SCOPEI("MTRecord", "WorkerListReset", MP_ORANGE4);

    WorkerCommandContext& worker = WorkerAt(slot);
    // The frame loop waits for the GPU every frame (EndFrame), so the
    // recycled allocator is always idle.
    ID3D12CommandAllocator* alloc = worker.allocators[worker.frame % 2u].Get();
    CHECK_HR(alloc->Reset(), "Worker CommandAllocator Reset failed");
    CHECK_HR(worker.cmdList->Reset(alloc, nullptr), "Worker CommandList Reset failed");
    ++worker.frame;

    // This list's own log. Do not touch the global GPU log: the main thread
    // is recording into the main command list through it.
    assert(worker.gpuLog);
    MICROPROFILE_GPU_BEGIN(worker.cmdList.Get(), worker.gpuLog);

    ID3D12DescriptorHeap* heaps[] = { GraphicsHelper::GetSRVHeap() };
    worker.cmdList->SetDescriptorHeaps(_countof(heaps), heaps);

    return worker.cmdList.Get();
}

void Renderer::EndWorkerRecording(uint32_t slot)
{
    MICROPROFILE_SCOPEI("MTRecord", "WorkerListClose", MP_OLIVEDRAB);
    WorkerCommandContext& worker = WorkerAt(slot);
    // GPU_END's leave timestamps are EndQuery calls, so the log has to be
    // ended while the list is still recording.
    worker.gpuWork = MICROPROFILE_GPU_END(worker.gpuLog);
    worker.gpuWorkPending = true;
    CHECK_HR(worker.cmdList->Close(), "Worker CommandList Close failed");
}

void Renderer::Present()
{
    // Handled in EndFrame
}

void Renderer::ExecuteCommandList()
{
    CHECK_HR(m_CommandList->Close(), "CommandList Close failed");
    ID3D12CommandList* cmds[] = { m_CommandList.Get() };
    m_CommandQueue->ExecuteCommandLists(_countof(cmds), cmds);
    WaitForPreviousFrame();
}

D3D12_CPU_DESCRIPTOR_HANDLE Renderer::GetCurrentBackBufferRTV() const
{
    return GraphicsHelper::GetRTVCPUHandle(m_FrameIndex);
}

ID3D12Resource* Renderer::GetCurrentBackBuffer() const
{
    return m_RenderTargets[m_FrameIndex].Get();
}

void Renderer::CreateRootSignature()
{
    // Textures are read in shaders via ResourceDescriptorHeap[index] (GetTexture2D),
    // which CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED makes valid for any heap index without
    // a table — so this signature carries no texture table parameter.

    CD3DX12_DESCRIPTOR_RANGE uavRange0;
    uavRange0.Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0); // u0 space0: Restir RTXDI ping pong buffer

    CD3DX12_DESCRIPTOR_RANGE uavRange1;
    uavRange1.Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1, 0); // u1 space0: Restir RTXDI ping pong buffer

    CD3DX12_DESCRIPTOR_RANGE srvRangeRtxdiOffsets;
    srvRangeRtxdiOffsets.Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 1); // t5 space1: RTXDI Neighbor Offsets

    CD3DX12_ROOT_PARAMETER rootParameters[13];
    rootParameters[0].InitAsConstantBufferView(0); // b0: FrameConstants
    rootParameters[1].InitAsShaderResourceView(0, 1); // t0 space1: Material Data
    rootParameters[2].InitAsShaderResourceView(1, 1); // t1 space1: Draw Node Data
    rootParameters[3].InitAsShaderResourceView(2, 1); // t2 space1: TLAS
    rootParameters[4].InitAsShaderResourceView(3, 1); // t3 space1: Indices
    rootParameters[5].InitAsShaderResourceView(4, 1); // t4 space1: Vertices
    rootParameters[6].InitAsDescriptorTable(1, &uavRange0); // u0 : Restir RTXDI ping pong buffer
    rootParameters[7].InitAsDescriptorTable(1, &uavRange1); // u1 : Restir RTXDI ping pong buffer
    rootParameters[8].InitAsDescriptorTable(1, &srvRangeRtxdiOffsets); // t5 space1
    rootParameters[9].InitAsShaderResourceView(0, 2); // t0 space2: Lights Buffer
    rootParameters[10].InitAsShaderResourceView(1, 2); // t1 space2: Light LUT Buffer
    // Root param 11 (b1) is SHARED (never bound simultaneously, but re-set per pass)
    // by several unrelated root-constant structs: RasterParams (Meshlet.cpp),
    // BindlessIndices (TAA/RestirGI/RestirDI/PathTracing/Denoise/DeferredLighting —
    // 7 uints), and DebugTextRenderParams (DebugTextRenderer.cpp — 8 uints). Its
    // declared Num32BitValues must cover the LARGEST of them, or every
    // SetComputeRoot32BitConstants(11, ...)/SetGraphicsRoot32BitConstants(11, ...)
    // call from a smaller-capacity slot overflows:
    constexpr size_t kParam11MaxA = std::max(sizeof(DebugTextRenderParams), std::max(sizeof(RasterParams), sizeof(BindlessIndices)));
    rootParameters[11].InitAsConstants(static_cast<UINT>(kParam11MaxA / 4), 1, 0); // b1: max of all shared-slot params (see note above)
    // Root param 12 (b2) is shared the same way: IrCacheBindlessIndices, MeshletDebugParams
    // (grew to 17 uints — meshlet stream bindless indices), HZBDebugParams,
    // OccludedRectDrawParams, DepthReadoutParams, CullStatsParams, CullStatsCopyParams,
    // DDGIParams (30 DWORDs — the largest consumer of this slot).
    // BakedGIRayDebugParams (18 DWORDs), BakedGIIterFoldParams (3 DWORDs), and
    // BakedGIPhotonEmitParams (26 DWORDs) and BakedGIProbeIndexLabelParams
    // (8 DWORDs) are smaller than DDGIParams. They do not change the slot size.
    constexpr size_t kParam12Max = std::max(sizeof(IrCacheBindlessIndices),
        std::max(sizeof(MeshletDebugParams), std::max(sizeof(BakedGIBakeParams),
        std::max(sizeof(BakedGIUpdateParams), std::max(sizeof(BakedGIVisParams),
        std::max(sizeof(BakedGIRayDebugParams), std::max(sizeof(BakedGIIterFoldParams),
        std::max(sizeof(BakedGIPhotonEmitParams),
        std::max(sizeof(BakedGIProbeIrradianceParams),
        std::max(sizeof(BakedGIReceiverParams),
        std::max(sizeof(BakedGIProbeGeometryParams),
        std::max(sizeof(BakedGIProbeDirectionalParams),
        std::max(sizeof(BakedGIProbeOffsetEvalParams),
        sizeof(DDGIParams))))))))))))));
    rootParameters[12].InitAsConstants(static_cast<UINT>(kParam12Max / 4), 2, 0); // b2: max of all shared-slot params

    CD3DX12_STATIC_SAMPLER_DESC samplers[2];
    samplers[0].Init(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
    samplers[1].Init(1, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR, 
        D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_TEXTURE_ADDRESS_MODE_BORDER);
    samplers[1].ComparisonFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL; // Reverse-Z: closer = larger depth
    samplers[1].BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE;

    CD3DX12_ROOT_SIGNATURE_DESC rootSignatureDesc;
    rootSignatureDesc.Init(_countof(rootParameters), rootParameters, _countof(samplers), samplers, 
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED);

    Microsoft::WRL::ComPtr<ID3DBlob> signature;
    Microsoft::WRL::ComPtr<ID3DBlob> error;
    HRESULT hr = D3D12SerializeRootSignature(&rootSignatureDesc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &error);
    if (FAILED(hr))
    {
        if (error)
        {
            std::cerr << "D3D12SerializeRootSignature failed: " << (char*)error->GetBufferPointer() << std::endl;
        }
        CHECK_HR(hr, "D3D12SerializeRootSignature failed");
    }

    CHECK_HR(m_Device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(), IID_PPV_ARGS(&m_RootSignature)), "CreateRootSignature failed");

    // Create command signature for ExecuteIndirect
    D3D12_INDIRECT_ARGUMENT_DESC drawArg = {};
    drawArg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;

    D3D12_COMMAND_SIGNATURE_DESC commandSignatureDesc = {};
    commandSignatureDesc.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    commandSignatureDesc.NumArgumentDescs = 1;
    commandSignatureDesc.pArgumentDescs = &drawArg;

    CHECK_HR(m_Device->CreateCommandSignature(&commandSignatureDesc, nullptr, IID_PPV_ARGS(&m_CommandSignature)), "CreateCommandSignature failed");
}

void Renderer::DrawProbeSpheresDebug()
{
#if 0
    auto* cmdList = m_CommandList.Get();
    if (!m_ProbeSphereDebugPSO)
        return;
    cmdList->SetPipelineState(m_ProbeSphereDebugPSO.Get());
    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    // 8 stacks × 8 slices × 6 verts/quad = 384 verts per probe
    // 32768 instances — VS culls unoccupied entries by emitting a degenerate clip position
    cmdList->DrawInstanced(384, 32768, 0, 0);
#endif
}

void Renderer::CreatePipelineState()
{
    auto GetDefaultPsoDesc = [&]() {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {};
        desc.pRootSignature = m_RootSignature.Get();
        desc.RasterizerState = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT);
        desc.RasterizerState.FrontCounterClockwise = TRUE;
        desc.BlendState = CD3DX12_BLEND_DESC(D3D12_DEFAULT);
        desc.DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(D3D12_DEFAULT);
        desc.SampleMask = UINT_MAX;
        desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        desc.SampleDesc.Count = 1;
        return desc;
    };

    // Depth PrePass + GBuffer
    m_GBufferPass.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
    
    // Transparency
    m_Transparency.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    // Shadow
    m_Shadow.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    // Lighting
    m_DeferredLighting.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    // 3.15 FullScreenDebug PSO (LDR — renders to R8G8B8A8_UNORM back buffer with tonemapping)
    {
        std::vector<char> vs = GraphicsHelper::CompileShader("Shaders/FullScreenDebug.hlsl", "VSMain", "vs_6_8");
        std::vector<char> ps = GraphicsHelper::CompileShader("Shaders/FullScreenDebug.hlsl", "PSMain", "ps_6_8");
        auto psoDesc = GetDefaultPsoDesc();
        psoDesc.VS = { reinterpret_cast<UINT8*>(vs.data()), vs.size() };
        psoDesc.PS = { reinterpret_cast<UINT8*>(ps.data()), ps.size() };
        psoDesc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        psoDesc.DepthStencilState.DepthEnable = FALSE;
        psoDesc.NumRenderTargets = 1;
        psoDesc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        m_Device->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&m_FullScreenDebugPSO));
    }

    // 3.16 FullScreenDebug HDR PSO (renders to R16G16B16A16_FLOAT for TAA input — no tonemapping)
    {
        std::vector<char> vs = GraphicsHelper::CompileShader("Shaders/FullScreenDebug.hlsl", "VSMain", "vs_6_8");
        std::vector<char> ps = GraphicsHelper::CompileShader("Shaders/FullScreenDebug.hlsl", "PSMain", "ps_6_8");
        auto psoDesc = GetDefaultPsoDesc();
        psoDesc.VS = { reinterpret_cast<UINT8*>(vs.data()), vs.size() };
        psoDesc.PS = { reinterpret_cast<UINT8*>(ps.data()), ps.size() };
        psoDesc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        psoDesc.DepthStencilState.DepthEnable = FALSE;
        psoDesc.NumRenderTargets = 1;
        psoDesc.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        m_Device->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&m_FullScreenDebugHdrPSO));
    }

    // 3.5 Debug PSO
    {
        std::vector<char> vs = GraphicsHelper::CompileShader("Shaders/DebugShadow.hlsl", "VSMain", "vs_6_8");
        std::vector<char> ps = GraphicsHelper::CompileShader("Shaders/DebugShadow.hlsl", "PSMain", "ps_6_8");
        auto psoDesc = GetDefaultPsoDesc();
        psoDesc.VS = { reinterpret_cast<UINT8*>(vs.data()), vs.size() };
        psoDesc.PS = { reinterpret_cast<UINT8*>(ps.data()), ps.size() };
        psoDesc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        psoDesc.DepthStencilState.DepthEnable = FALSE;
        psoDesc.NumRenderTargets = 1;
        psoDesc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        m_Device->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&m_DebugPSO));
    }

    if (m_RayTracingSupported)
    {
        CreateRayTracingPipeline();
    }

    m_Picking.CreatePipelines(m_Device.Get(), m_RootSignature.Get());

    std::cout << "Pipeline states created successfully" << std::endl;
}

void Renderer::CreateRayTracingPipeline()
{
    m_PathTracing.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

void Renderer::DispatchRays(Model* model, const FrameConstants& frame, const LightConstants& light)
{
    if (!model) return;

    // Update constant buffers
    memcpy(m_FrameCB.cpuPtr, &frame, sizeof(FrameConstants));

    m_PathTracing.DispatchRays(m_CommandList.Get(), m_RootSignature.Get(), model, frame,
                                m_FrameCB.gpuAddress, m_AccelStructure.GetTLASGPUAddress(),
                                m_DeferredLighting.GetLightsBufferGPUAddress(), m_DeferredLighting.GetLightLUTBufferGPUAddress(),
                                m_InternalWidth, m_InternalHeight);
}

void Renderer::DispatchRestirGI(class Model* model, const FrameConstants& frame)
{
    if (!frame.enableRestirGI)
    {
        // Reset the flag: NRD did not run from the GI path this frame.
        // If DI is also active with NRD, DispatchRestirDI will set it back to true.
        m_Denoise.SetWasActiveLastFrame(false);
        return;
    }

    int currentReservoir = m_PathTracing.GetCurrentReservoirIndex();
    int previousReservoir = 1 - currentReservoir;

    const bool sharcDebugRan = m_RestirGI.Execute(
        m_CommandList.Get(), m_RootSignature.Get(), model, frame,
        m_FrameCB.gpuAddress, m_AccelStructure.GetTLASGPUAddress(),
        m_DeferredLighting.GetLightsBufferGPUAddress(), m_DeferredLighting.GetLightLUTBufferGPUAddress(),
        m_GBufferPass.GetGBuffer(), m_FullScreenDebugTex, m_FinalDiffuseTex, m_FinalSpecularTex,
        m_NrdStoreShadingOutputPSO.Get(),
        currentReservoir, previousReservoir,
        m_InternalWidth, m_InternalHeight);

    if (sharcDebugRan)
    {
        m_Denoise.SetWasActiveLastFrame(false);
        m_PathTracing.SetCurrentReservoirIndex(previousReservoir);
        return;
    }

    const bool useNrd = frame.enableNrdRelax != 0
        && frame.restirReservoirDebugMode == RESTIR_RESERVOIR_DEBUG_OFF
        && frame.sharcDebug == 0;

    if (useNrd && NRDDenoise(frame))
    {
        m_PathTracing.SetCurrentReservoirIndex(previousReservoir);
        return;
    }

    // NRD path was not taken this frame — record so next activation can RESTART.
    m_Denoise.SetWasActiveLastFrame(false);

    // NRD disabled: transition Final* to SRV for Lighting.hlsl
    GraphicsHelper::TransitionResource(m_CommandList.Get(), m_FinalDiffuseTex,  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    GraphicsHelper::TransitionResource(m_CommandList.Get(), m_FinalSpecularTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    m_PathTracing.SetCurrentReservoirIndex(previousReservoir); // Swap for next frame
}

bool Renderer::NRDDenoise(const FrameConstants& frame)
{
    if (!InitializeNrd())
        return false;

    return m_Denoise.Execute(m_CommandList.Get(), m_CommandAllocator.Get(), m_RootSignature.Get(),
                              m_FrameCB.gpuAddress, frame, m_FinalDiffuseTex, m_FinalSpecularTex,
                              m_InternalWidth, m_InternalHeight);
}

void Renderer::DrawPathVizLines(const FrameConstants& frame)
{
    D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = GetCurrentBackBufferRTV();
    m_PathTracing.DrawPathVizLines(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress, rtvHandle);
}

void Renderer::CopyTextureToBackBuffer(const GPUTexture& texture)
{
    // Ensure source texture is in COPY_SOURCE
    GraphicsHelper::TransitionResource(m_CommandList.Get(), const_cast<GPUTexture&>(texture), D3D12_RESOURCE_STATE_COPY_SOURCE);

    // Transition backbuffer to COPY_DEST
    GraphicsHelper::TransitionResource(m_CommandList.Get(), m_RenderTargets[m_FrameIndex].Get(), m_BackBufferStates[m_FrameIndex], D3D12_RESOURCE_STATE_COPY_DEST);

    // Check if source and destination have the same dimensions
    D3D12_RESOURCE_DESC srcDesc = texture.resource->GetDesc();
    D3D12_RESOURCE_DESC dstDesc = m_RenderTargets[m_FrameIndex]->GetDesc();

    if (srcDesc.Width == dstDesc.Width && srcDesc.Height == dstDesc.Height)
    {
        m_CommandList->CopyResource(m_RenderTargets[m_FrameIndex].Get(), texture.resource.Get());
    }
    else
    {
        // Copy the smaller region (internal resolution) to the top-left of the back buffer
        D3D12_TEXTURE_COPY_LOCATION dst = {};
        dst.pResource = m_RenderTargets[m_FrameIndex].Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION src = {};
        src.pResource = texture.resource.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;

        D3D12_BOX srcBox = {};
        srcBox.left = 0;
        srcBox.top = 0;
        srcBox.front = 0;
        srcBox.right = (UINT)std::min(srcDesc.Width, dstDesc.Width);
        srcBox.bottom = std::min(srcDesc.Height, dstDesc.Height);
        srcBox.back = 1;

        m_CommandList->CopyTextureRegion(&dst, 0, 0, 0, &src, &srcBox);
    }

    // Transition backbuffer to RTV for ImGui
    GraphicsHelper::TransitionResource(m_CommandList.Get(), m_RenderTargets[m_FrameIndex].Get(), m_BackBufferStates[m_FrameIndex], D3D12_RESOURCE_STATE_RENDER_TARGET);
}

void Renderer::BuildAccelerationStructures(Model* model)
{
    if (!m_RayTracingSupported || !model)
        return;

    // Reset command list for AS build
    m_CommandAllocator->Reset();
    m_CommandList->Reset(m_CommandAllocator.Get(), nullptr);

    // Build() closes/submits/waits internally (via the callback) before its
    // stack-local scratch buffers go out of scope.
    size_t instanceCount = m_AccelStructure.Build(m_Device.Get(), m_CommandList.Get(), model, this);

    std::cout << "Built acceleration structures for " << instanceCount << " instances." << std::endl;
}

void Renderer::CreateGBuffer(uint32_t w, uint32_t h)
{
    m_GBufferPass.CreateResources(w, h);
}

void Renderer::ExecuteGBufferPass(Model* model, const DirectX::BoundingFrustum& frustum, bool enableDepthPrePass)
{
    m_GBufferPass.Execute(m_CommandList.Get(), model, this, frustum, enableDepthPrePass);
}

// =============================================================================
// Baked GI probe system (task017 step 1) — exclusive indirect source
// =============================================================================

void Renderer::CreateBakedGIPipelines()
{
    m_BakedGI.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

void Renderer::CreatePickingPipelines()
{
    m_Picking.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

bool Renderer::ResolvePick(const FrameConstants& displayedFrame,
                           uint32_t pixelX, uint32_t pixelY)
{
    memcpy(m_FrameCB.cpuPtr, &displayedFrame, sizeof(FrameConstants));

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_Picking.Resolve(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress, m_GBufferPass.GetGBuffer(), pixelX, pixelY);
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_Picking.FinishResolve();
}

void Renderer::DispatchPickSphere(D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress)
{
    m_Picking.RecordSphere(m_CommandList.Get(), m_RootSignature.Get(),
                           frameCBAddress, GetDebugRenderDataUAVIndex());
}

void Renderer::ClearPick()
{
    m_Picking.Clear();
}

bool Renderer::BakeGIProbes(Model* model, float spacing, BakedGI::ProbeOffsetBakeMode offsetMode)
{
    if (!m_RayTracingSupported || !model)
        return false;

    // Reset for bake recording (BuildAccelerationStructures pattern). The
    // caller invokes this on a synced GPU (before BeginFrame), so releasing
    // and recreating the probe buffers inside RecordBake is safe.
    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    bool ok = m_BakedGI.RecordBake(m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(), model,
                                    m_FrameCB.gpuAddress,
                                    m_AccelStructure.GetTLASGPUAddress(),
                                    model->GetMaterialBufferAddress(),
                                    model->GetDrawNodeBufferAddress(),
                                    model->GetGlobalIndexBufferAddress(),
                                    model->GetGlobalVertexBufferAddress(),
                                    spacing, offsetMode);
    if (ok)
        m_BakedGI.RecordMetaReadback(m_Device.Get(), m_CommandList.Get());
    ExecuteCommandList(); // close + execute + WaitForPreviousFrame
    if (ok)
        m_BakedGI.LogBakeStats();
    return ok;
}

bool Renderer::RebakeSingleGIProbe(Model* model, uint32_t probeIndex)
{
    if (!m_RayTracingSupported || !model || !m_BakedGI.IsValid())
        return false;
    if (probeIndex >= m_BakedGI.GetProbeCount())
        return false;

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool ok = m_BakedGI.RecordPartialRebake(m_CommandList.Get(), m_RootSignature.Get(),
                                                   m_FrameCB.gpuAddress,
                                                   m_AccelStructure.GetTLASGPUAddress(),
                                                   model->GetMaterialBufferAddress(),
                                                   model->GetDrawNodeBufferAddress(),
                                                   model->GetGlobalIndexBufferAddress(),
                                                   model->GetGlobalVertexBufferAddress(),
                                                   probeIndex);
    if (ok)
        m_BakedGI.RecordMetaReadback(m_Device.Get(), m_CommandList.Get());
    ExecuteCommandList();
    if (ok)
        m_BakedGI.LogBakeStats();
    return ok;
}

void Renderer::UploadBakedGIProbeOffsets()
{
    m_BakedGI.RecordProbeOffsetUpload(m_CommandList.Get());
}

void Renderer::UploadBakedGIActiveProbes()
{
    m_BakedGI.RecordActiveProbeUpload(m_CommandList.Get());
}

void Renderer::UploadBakedGIProbeIndexLabels()
{
    m_BakedGI.RecordProbeIndexLabelUpload(m_CommandList.Get());
}

void Renderer::DispatchBakedGIProbeIndexLabels(uint32_t backbufferWidth, uint32_t backbufferHeight)
{
    m_BakedGI.RecordProbeIndexLabels(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress,
                                     GetDebugRenderDataUAVIndex(), GetDebugGlyphSRVIndex(), GetDebugFontSize(),
                                     backbufferWidth, backbufferHeight);
}

bool Renderer::PhotonBakeGI(Model* model, uint32_t sunState, uint32_t raysPerAxis)
{
    if (!m_RayTracingSupported || !model)
        return false;

    // Reset for recording (the BakeGIProbes pattern). The caller invokes this
    // on a synced GPU, so releasing and recreating the photon buffers inside
    // RecordPhotonEmit is safe.
    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool ok = m_BakedGI.RecordPhotonEmit(m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(), model,
                                               m_FrameCB.gpuAddress,
                                               m_AccelStructure.GetTLASGPUAddress(),
                                               model->GetMaterialBufferAddress(),
                                               model->GetDrawNodeBufferAddress(),
                                               model->GetGlobalIndexBufferAddress(),
                                               model->GetGlobalVertexBufferAddress(),
                                               sunState, raysPerAxis);
    ExecuteCommandList(); // close + execute + WaitForPreviousFrame
    if (ok)
        m_BakedGI.LogPhotonStats(m_Device.Get()); // fills the getters and the view's index list
    return ok;
}

void Renderer::DispatchBakedGIUpdate(const FrameConstants& frame, const LightConstants& sun,
                                    float giHour, uint32_t singleProbeIndex)
{
    DispatchBakedGIUpdateOn(m_CommandList.Get(), frame, sun, giHour, singleProbeIndex);
}

void Renderer::DispatchBakedGIUpdateOn(ID3D12GraphicsCommandList* list, const FrameConstants& frame,
                                       const LightConstants& sun, float giHour,
                                       uint32_t singleProbeIndex)
{
    if (!m_BakedGI.IsValid() || frame.bakedGIValid == 0)
        return;

    // The sun column takes no direction: the hour selects the two baked states.
    // `sun` is kept in the signature because the irradiance that scales the term
    // still comes from the sky model, which the same light drives.
    (void)sun;

    m_BakedGI.RecordUpdate(list, m_RootSignature.Get(), m_FrameCB.gpuAddress,
                           m_Sky.GetSunIrradiance(), giHour, singleProbeIndex);
}

// On-demand ray-debug re-trace. Debug only: it resets the command list and
// waits for the GPU, exactly like BakeGIProbes, so the caller runs it on a
// synced GPU (before BeginFrame). The readout is printed after the sync.
bool Renderer::RayDebugBakedGI(Model* model, uint32_t probeIndex,
                               BakedGI::RayDebugSource source,
                               uint32_t skyDirection,
                               uint32_t sunState)
{
    if (!m_RayTracingSupported || !model || !m_BakedGI.IsValid())
        return false;

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool ok = m_BakedGI.RecordRayDebug(m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
                                             m_FrameCB.gpuAddress,
                                             m_AccelStructure.GetTLASGPUAddress(),
                                             model->GetMaterialBufferAddress(),
                                             model->GetDrawNodeBufferAddress(),
                                             model->GetGlobalIndexBufferAddress(),
                                             model->GetGlobalVertexBufferAddress(),
                                             probeIndex, source, skyDirection, sunState);
    ExecuteCommandList(); // close + execute + WaitForPreviousFrame
    if (ok)
        m_BakedGI.LogRayDebugReadout();
    return ok;
}

bool Renderer::ReadBakedGIProbeIrradiance(const uint32_t* probeIndices, uint32_t count,
                                          std::vector<BakedGI::ProbeIrradianceSample>& out)
{
    out.clear();
    if (!probeIndices || count == 0u || !m_BakedGI.IsValid())
        return false;

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordProbeIrradianceReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress, probeIndices, count, GetSkyMatrixSRVIndex());
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadProbeIrradianceReadback(count, out);
}

bool Renderer::ReadBakedGIProbeDirectionalIrradiance(const uint32_t* probeIndices, uint32_t count,
                                                     const float worldNormal[3],
                                                     std::vector<BakedGI::ProbeDirectionalSample>& out)
{
    out.clear();
    if (!probeIndices || count == 0u || !worldNormal || !m_BakedGI.IsValid())
        return false;

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordProbeDirectionalReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress, probeIndices, count, worldNormal, GetSkyMatrixSRVIndex());
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadProbeDirectionalReadback(count, out);
}

bool Renderer::ReadBakedGIReceiver(const FrameConstants& frame,
                                   const float worldPosition[3], const float worldNormal[3],
                                   const float viewDirection[3],
                                   BakedGI::ReceiverSample& out)
{
    out = {};
    if (!worldPosition || !worldNormal || !viewDirection || !m_BakedGI.IsValid())
        return false;

    memcpy(m_FrameCB.cpuPtr, &frame, sizeof(FrameConstants));

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordReceiverReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress, worldPosition, worldNormal, viewDirection);
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadReceiverReadback(out);
}

bool Renderer::ReadBakedGIReceiverWeights(const FrameConstants& frame,
                                          const float worldPosition[3], const float worldNormal[3],
                                          const float viewDirection[3],
                                          BakedGI::ReceiverWeightsSample& out)
{
    out = {};
    if (!worldPosition || !worldNormal || !viewDirection || !m_BakedGI.IsValid())
        return false;

    memcpy(m_FrameCB.cpuPtr, &frame, sizeof(FrameConstants));

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordReceiverWeightsReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress, worldPosition, worldNormal, viewDirection);
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadReceiverWeightsReadback(out);
}

bool Renderer::ReadBakedGIProbeGeometry(Model* model, const FrameConstants& frame,
                                        const uint32_t* probeIndices, uint32_t count, bool includeRays,
                                        std::vector<BakedGI::ProbeGeometrySample>& out)
{
    out.clear();
    if (!model || !probeIndices || count == 0u || !m_BakedGI.IsValid())
        return false;
    if (!m_RayTracingSupported)
        return false;

    memcpy(m_FrameCB.cpuPtr, &frame, sizeof(FrameConstants));

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordProbeGeometryReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress,
        m_AccelStructure.GetTLASGPUAddress(),
        model->GetMaterialBufferAddress(),
        model->GetDrawNodeBufferAddress(),
        model->GetGlobalIndexBufferAddress(),
        model->GetGlobalVertexBufferAddress(),
        probeIndices, count, includeRays);
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadProbeGeometryReadback(count, includeRays, out);
}

bool Renderer::ReadBakedGIProbeOffsetEval(Model* model, const FrameConstants& frame,
                                          uint32_t probeIndex, const float* offsets, uint32_t evalCount,
                                          const float* receiverPosition, const float* receiverNormal,
                                          std::vector<BakedGI::ProbeOffsetEvalSample>& out)
{
    out.clear();
    if (!model || !offsets || evalCount == 0u || !m_BakedGI.IsValid())
        return false;
    if (!m_RayTracingSupported)
        return false;

    memcpy(m_FrameCB.cpuPtr, &frame, sizeof(FrameConstants));

    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool recorded = m_BakedGI.RecordProbeOffsetEvalReadback(
        m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
        m_FrameCB.gpuAddress,
        m_AccelStructure.GetTLASGPUAddress(),
        model->GetMaterialBufferAddress(),
        model->GetDrawNodeBufferAddress(),
        model->GetGlobalIndexBufferAddress(),
        model->GetGlobalVertexBufferAddress(),
        probeIndex, offsets, evalCount, receiverPosition, receiverNormal);
    ExecuteCommandList();
    if (!recorded)
        return false;
    return m_BakedGI.ReadProbeOffsetEvalReadback(evalCount, out);
}

void Renderer::DrawBakedGIProbeDebug(Model* model, const FrameConstants& frame, uint32_t outputWidth, uint32_t outputHeight)
{
    if (!m_BakedGI.IsValid())
        return;
    if (frame.bakedGIDebugView == 0 && frame.bakedGILeakDebug == 0)
        return;

    auto* cmdList = m_CommandList.Get();
    GPU_MARKER(cmdList, L"BakedGI Probe Debug");

    // Post-composite LDR overlay. The LEAK MAP draws straight onto the
    // backbuffer (output res, alpha-blended) reading the GBuffer depth as an
    // SRV. The GEOMETRY views draw at INTERNAL resolution into the overlay
    // target against the companion depth — a copy of the GBuffer depth — with
    // test+write (Adria-style), so probes hide behind walls AND behind each
    // other; the composite pass then blends the overlay onto the backbuffer.
    GBuffer& gbuffer = m_GBufferPass.GetGBuffer();
    GraphicsHelper::TransitionResource(cmdList, gbuffer.depth, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    D3D12_CPU_DESCRIPTOR_HANDLE rtv = GetCurrentBackBufferRTV();
    cmdList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

    D3D12_VIEWPORT viewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(outputWidth), static_cast<float>(outputHeight));
    D3D12_RECT scissor = CD3DX12_RECT(0, 0, outputWidth, outputHeight);
    cmdList->RSSetViewports(1, &viewport);
    cmdList->RSSetScissorRects(1, &scissor);

    cmdList->SetGraphicsRootConstantBufferView(0, m_FrameCB.gpuAddress);
    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Leak map first: fullscreen pass, alpha-blended so sky passes the
    // tonemapped scene through (geometry pixels replace).
    if (frame.bakedGILeakDebug != 0)
    {
        ID3D12PipelineState* leakPso = m_BakedGI.GetLeakDebugPSO();
        if (leakPso)
        {
            cmdList->SetPipelineState(leakPso);
            cmdList->DrawInstanced(3, 1, 0, 0);
        }
    }

    if (frame.bakedGIDebugView != 0)
    {
        // The depth-tested PSO for every geometry view except the X-RAY views:
        // cage trace (9) and classify rays (13). Those take the depth-less
        // variant so the chain, or a ray that enters a wall, stays visible.
        const uint32_t view = frame.bakedGIDebugView;
        ID3D12PipelineState* pso = (view == 9u || view == 13u) ? m_BakedGI.GetDebugXrayPSO()
                                                               : m_BakedGI.GetDebugPSO();
        if (!pso)
            return;

        // Geometry per view: cube (36 verts) for placement and the active
        // region (view 12), UV spheres
        // (8x8x6 = 384 verts) for the ball views (2 lit irradiance, 5 lit
        // sky, 6 lit sun, 8 Efb contribution, 11 Chebyshev visibility), per-
        // direction instances for the one per-direction ray view (7 ray fan,
        // one thin box per gather ray of the displayed record) and a fixed
        // thin-box set for the Cage Trace (9), which draws the production
        // receiver cage at the stored pick. Views 3 and 4 draw nothing: their
        // indexes are skipped, and the shader early-outs on both, so a stale
        // value draws nothing.
        uint32_t vertsPerInstance = 36;
        uint32_t instanceCount    = m_BakedGI.GetProbeCount();
        if (view == 2u || view == 5u || view == 6u || view == 8u || view == 11u)
            vertsPerInstance = 384;
        if (view == 7u)
        {
            // Ray Fan. Three shapes, chosen by the colour channel:
            //
            //   DeltaDirections — 16 instances, one for each fibonacci delta
            //   direction of the fan's own probe, grayscale by the sun fold's
            //   weight, PLUS one instance that draws the REAL sun as a thicker
            //   orange box (BakedGI::kRayFanDeltaDirInstances = 17). The marker
            //   shares the bins' origin and length, so the angle between the sun
            //   and each bin is visible in the view. It reads NO record, so it is
            //   NOT gated on the ray-debug buffer: gating it would hide the
            //   channel until a dump, and the shader's no-buffer sentinel
            //   early-out is bypassed for channel 7 for the same reason. Without
            //   a dump the probe index is 0, so the boxes sit at probe 0's cell.
            //   A SKY dump marks its bin by REUSING that bin's instance, so the
            //   draw count is the same in both sources.
            //
            //   Every record channel — 64 instances, one per gather ray of the
            //   displayed delta record (FrameConstants::bakedGIRayDebugDir). The
            //   records come from the ray-debug buffer, which exists only
            //   after a dump. Without it the SRV index is unset, so do not draw.
            if (frame.bakedGIRayDebugChannel == BakedGI::kRayFanChannelDeltaDirs)
            {
                // 16 bins + the sun marker. BAKED_GI_RAYFAN_DELTADIRS_INSTANCES
                // (BakedGI_Debug.hlsl) owns the layout; this is its mirror.
                instanceCount = BakedGI::kRayFanDeltaDirInstances;
            }
            else
            {
                if (!m_BakedGI.HasRayDebugBuffer())
                    return;
                m_BakedGI.TransitionRayDebugForRead(cmdList);
                // The fan draws RECORDS, not gather rays: the debug pass keeps
                // kDebugGatherRays of them out of the kBakeGatherRays it replays.
                instanceCount = BakedGI::kDebugGatherRays;
            }
        }
        if (view == 8u)
        {
            // Efb Contribution. One sphere for each probe, like the lit-ball
            // views, but the shader reads two of the bake's per-term response
            // balls — so the balls must be in a shader-read state first (the
            // fold leaves them UNORDERED_ACCESS). Without a capture (the
            // Probes/ cache path never folds) there is nothing to read, and the
            // app has published the "no ball" sentinel: do not draw, rather than
            // bind a view that would index the descriptor heap with it.
            if (!m_BakedGI.HasEfbBalls())
                return;
            m_BakedGI.TransitionEfbBallsForRead(cmdList);
        }
        if (view == 9u)
        {
            // Cage Trace. The stored pick, and the production receiver cage
            // BakedGIComputeCageFetch evaluates there. The geometry is a fixed
            // set of thin boxes, so the count is the constant
            // BakedGI::kCageInstances; BAKED_GI_CAGE_INSTANCES
            // (BakedGI_Debug.hlsl) mirrors it.
            //
            // Two hard prerequisites. A stored pick — without one there is no
            // receiver. And a live bake: the shader reads the same meta, vis,
            // and offset SRVs the runtime fetch reads, so IsValid (already
            // checked at the top of this function) is the right test.
            if (!m_Picking.HasSurface())
                return;
            instanceCount = BakedGI::kCageInstances;
        }
        if (view == 13u)
        {
            // Classify Rays. 32 thin boxes, one for each validation ray of the
            // selected probe. The vertex shader retraces live, so the draw
            // needs the TLAS and the geometry buffers ResolveHitSurface reads.
            // Those graphics-root SRVs are leftover from lighting on the raster
            // path; bind them here so the view does not depend on that leftover.
            if (!model)
                return;
            cmdList->SetGraphicsRootSignature(m_RootSignature.Get());
            cmdList->SetGraphicsRootConstantBufferView(0, m_FrameCB.gpuAddress);
            cmdList->SetGraphicsRootShaderResourceView(1, model->GetMaterialBufferAddress());
            cmdList->SetGraphicsRootShaderResourceView(2, model->GetDrawNodeBufferAddress());
            cmdList->SetGraphicsRootShaderResourceView(3, m_AccelStructure.GetTLASGPUAddress());
            cmdList->SetGraphicsRootShaderResourceView(4, model->GetGlobalIndexBufferAddress());
            cmdList->SetGraphicsRootShaderResourceView(5, model->GetGlobalVertexBufferAddress());
            instanceCount = BakedGI::kClassifyRayInstances;
        }
        if (view == 10u)
        {
            // Photon Map. One small cube for each deposited photon of the
            // RESIDENT map, so the dot spacing reads as the deposit density and
            // the colour (power x fluxScale = the deposit's diffuse albedo)
            // verifies where the flux landed. The instance count is the stored
            // total from the count readout, not cells x cap: the collapsed
            // slots would waste 746K degenerate cubes at Sponza scale. The
            // vertex shader maps each instance to its deposit through the
            // CPU-built index list (LogPhotonStats), which covers EVERY
            // occupied cell — a dense walk would reach only the first cells of
            // the grid. Without a map (never baked, or a re-bake voided it)
            // there is nothing to read, and the app has published the no-map
            // sentinel.
            if (!m_BakedGI.HasPhotonMap())
                return;
            m_BakedGI.TransitionPhotonForRead(cmdList);
            instanceCount = m_BakedGI.GetPhotonTotal();
            // vertsPerInstance stays 36: the cube path, like Placement.
        }

        // ---- Adria-style depth setup: copy the GBuffer depth, bind it as a DSV ----
        //
        // The companion depth (m_ProbeDebugDepthTex) matches the overlay's
        // internal resolution, so the DSV can bind with the overlay RT — the
        // TAAU constraint that once forced a manual compare. CopyResource
        // brings the scene's reverse-Z depth across, so the GREATER_EQUAL
        // test rejects probes behind geometry exactly (no output-to-internal
        // pixel mapping at all), and DepthWriteMask ALL lets the probes
        // occlude each other in draw order.
        GraphicsHelper::TransitionResource(cmdList, gbuffer.depth, D3D12_RESOURCE_STATE_COPY_SOURCE);
        GraphicsHelper::TransitionResource(cmdList, m_ProbeDebugDepthTex, D3D12_RESOURCE_STATE_COPY_DEST);
        cmdList->CopyResource(m_ProbeDebugDepthTex.resource.Get(), gbuffer.depth.resource.Get());
        GraphicsHelper::TransitionResource(cmdList, m_ProbeDebugDepthTex, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        // Restore the SRV state: the leak map above read it, and the frame's
        // end-state contract is PIXEL_SHADER_RESOURCE (the state the next
        // frame's GBuffer transition expects to find, unchanged from before
        // this pass existed).
        GraphicsHelper::TransitionResource(cmdList, gbuffer.depth, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        // Bind the overlay RT + the companion DSV at internal resolution, and
        // clear the overlay to transparent (alpha 0) so the composite shows the
        // tonemapped scene through empty regions.
        GraphicsHelper::TransitionResource(cmdList, m_ProbeDebugOverlayTex, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const float kOverlayClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        cmdList->ClearRenderTargetView(m_ProbeDebugOverlayTex.rtvHandle, kOverlayClear, 0, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE overlayRtv = m_ProbeDebugOverlayTex.rtvHandle;
        D3D12_CPU_DESCRIPTOR_HANDLE overlayDsv = m_ProbeDebugDepthTex.dsvHandle;
        cmdList->OMSetRenderTargets(1, &overlayRtv, FALSE, &overlayDsv);

        D3D12_VIEWPORT internalViewport = CD3DX12_VIEWPORT(0.0f, 0.0f,
            static_cast<float>(m_InternalWidth), static_cast<float>(m_InternalHeight));
        D3D12_RECT internalScissor = CD3DX12_RECT(0, 0, m_InternalWidth, m_InternalHeight);
        cmdList->RSSetViewports(1, &internalViewport);
        cmdList->RSSetScissorRects(1, &internalScissor);

        cmdList->SetPipelineState(pso);
        cmdList->DrawInstanced(vertsPerInstance, instanceCount, 0, 0);

        // ---- Composite: overlay -> backbuffer, output resolution ----
        GraphicsHelper::TransitionResource(cmdList, m_ProbeDebugOverlayTex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE rtv2 = GetCurrentBackBufferRTV();
        cmdList->OMSetRenderTargets(1, &rtv2, FALSE, nullptr);
        D3D12_VIEWPORT outViewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(outputWidth), static_cast<float>(outputHeight));
        D3D12_RECT outScissor = CD3DX12_RECT(0, 0, outputWidth, outputHeight);
        cmdList->RSSetViewports(1, &outViewport);
        cmdList->RSSetScissorRects(1, &outScissor);

        ID3D12PipelineState* compPso = m_BakedGI.GetDebugCompositePSO();
        if (compPso)
        {
            cmdList->SetPipelineState(compPso);
            cmdList->DrawInstanced(3, 1, 0, 0);
        }
    }
}

// =============================================================================
// DDGI probe volume (indirect method 3) — exclusive indirect source
// =============================================================================

void Renderer::CreateDDGIPipelines()
{
    m_DDGI.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

bool Renderer::SetupDDGI(Model* model, float spacing)
{
    if (!m_RayTracingSupported || !model)
        return false;

    // Reset for setup recording (the BakeGIProbes pattern). The caller invokes
    // this on a synced GPU, so releasing and recreating the DDGI resources
    // inside RecordSetup is safe.
    CHECK_HR(m_CommandAllocator->Reset(), "CommandAllocator Reset failed");
    CHECK_HR(m_CommandList->Reset(m_CommandAllocator.Get(), nullptr), "CommandList Reset failed");

    const bool ok = m_DDGI.RecordSetup(m_Device.Get(), m_CommandList.Get(), m_RootSignature.Get(),
                                        model, spacing, m_FrameCB.gpuAddress);
    ExecuteCommandList(); // close + execute + WaitForPreviousFrame
    return ok;
}

void Renderer::RecordDDGIFrame(Model* model, const FrameConstants& frame, const LightConstants& sun)
{
    RecordDDGIFrameOn(m_CommandList.Get(), model, frame, sun);
}

void Renderer::RecordDDGIFrameOn(ID3D12GraphicsCommandList* list, class Model* model,
                                 const FrameConstants& frame, const LightConstants& sun)
{
    if (!m_DDGI.IsValid() || frame.ddgiValid == 0 || !model)
        return;

    // sun.direction stores the direction the light TRAVELS; the trace pass
    // evaluates the sun at each hit with a TO-SUN direction.
    const DirectX::XMFLOAT3 sunToDir = { -sun.direction.x, -sun.direction.y, -sun.direction.z };

    m_DDGI.RecordFrame(list, m_RootSignature.Get(), m_FrameCB.gpuAddress,
                        m_AccelStructure.GetTLASGPUAddress(),
                        model->GetMaterialBufferAddress(),
                        model->GetDrawNodeBufferAddress(),
                        model->GetGlobalIndexBufferAddress(),
                        model->GetGlobalVertexBufferAddress(),
                        m_Sky.GetSunIrradiance(), sunToDir);
}

void Renderer::DrawDDGIDebug(const FrameConstants& frame, uint32_t outputWidth, uint32_t outputHeight)
{
    if (!m_DDGI.IsValid() || frame.ddgiDebugView == 0)
        return;

    auto* cmdList = m_CommandList.Get();
    GPU_MARKER(cmdList, L"DDGI Probe Debug");

    // Post-composite LDR overlay at output resolution. Occlusion is a manual
    // reverse-Z compare in the pixel shader (the internal-res GBuffer DSV
    // cannot be bound at output resolution under TAAU), so bind the depth as
    // an SRV instead — the BakedGI debug overlay does the same.
    GBuffer& gbuffer = m_GBufferPass.GetGBuffer();
    GraphicsHelper::TransitionResource(cmdList, gbuffer.depth, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    D3D12_CPU_DESCRIPTOR_HANDLE rtv = GetCurrentBackBufferRTV();
    cmdList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

    D3D12_VIEWPORT viewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(outputWidth), static_cast<float>(outputHeight));
    D3D12_RECT scissor = CD3DX12_RECT(0, 0, outputWidth, outputHeight);
    cmdList->RSSetViewports(1, &viewport);
    cmdList->RSSetScissorRects(1, &scissor);

    cmdList->SetGraphicsRootConstantBufferView(0, m_FrameCB.gpuAddress);
    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    ID3D12PipelineState* pso = m_DDGI.GetDebugPSO();
    if (!pso)
        return;

    // One UV sphere for each probe: 8 x 8 quads x 6 vertices.
    cmdList->SetPipelineState(pso);
    cmdList->DrawInstanced(384, m_DDGI.GetProbeCount(), 0, 0);
}

void Renderer::ExecuteLightingPass(Model* model, const FrameConstants& frame, bool rasterTaaActive,
                                    bool debugActive, bool debugShadowMap, uint32_t outputWidth, uint32_t outputHeight)
{
    m_DeferredLighting.Execute(m_CommandList.Get(), this, model, frame, rasterTaaActive, debugActive,
                                debugShadowMap, outputWidth, outputHeight);
}

void Renderer::ExecuteTransparencyPass(Model* model, const DirectX::BoundingFrustum& frustum,
                                        bool rasterTaaActive, uint32_t outputWidth, uint32_t outputHeight)
{
    m_Transparency.Execute(m_CommandList.Get(), model, this, frustum, rasterTaaActive, outputWidth, outputHeight);
}

std::vector<char> Renderer::LoadShader(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "Failed to open shader file: " << filename << std::endl;
        return std::vector<char>();
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> buffer(size);
    file.read(buffer.data(), size);

    return buffer;
}

void Renderer::UpdateFrameCB(const FrameConstants& frameConstants)
{
    memcpy(m_FrameCB.cpuPtr, &frameConstants, sizeof(FrameConstants));
}

void Renderer::UpdateCullFrameCB(const FrameConstants& frameConstants)
{
    memcpy(m_CullFrameCB.cpuPtr, &frameConstants, sizeof(FrameConstants));
}

void Renderer::GetHardwareAdapter(IDXGIFactory1* pFactory, IDXGIAdapter1** ppAdapter)
{
    *ppAdapter = nullptr;
    for (UINT adapterIndex = 0; ; ++adapterIndex)
    {
        IDXGIAdapter1* pAdapter = nullptr;
        if (DXGI_ERROR_NOT_FOUND == pFactory->EnumAdapters1(adapterIndex, &pAdapter))
        {
            break;
        }

        DXGI_ADAPTER_DESC1 desc;
        pAdapter->GetDesc1(&desc);

        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
        {
            pAdapter->Release();
            continue;
        }

        if (SUCCEEDED(D3D12CreateDevice(pAdapter, D3D_FEATURE_LEVEL_11_0, _uuidof(ID3D12Device), nullptr)))
        {
            *ppAdapter = pAdapter;
            return;
        }

        pAdapter->Release();
    }
}

void Renderer::WaitForPreviousFrame()
{
    // Signal and increment the fence value
    const UINT64 fence = m_FenceValue;
    CHECK_HR(m_CommandQueue->Signal(m_Fence.Get(), fence), "CommandQueue Signal failed");
    m_FenceValue++;

    // Wait until the previous frame is finished
    if (m_Fence->GetCompletedValue() < fence)
    {
        CHECK_HR(m_Fence->SetEventOnCompletion(fence, m_FenceEvent), "SetEventOnCompletion failed");
        WaitForSingleObject(m_FenceEvent, INFINITE);
    }

    m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();
}

void Renderer::TransitionBackBuffer(D3D12_RESOURCE_STATES newState)
{
    GraphicsHelper::TransitionResource(m_CommandList.Get(), m_RenderTargets[m_FrameIndex].Get(), m_BackBufferStates[m_FrameIndex], newState);
}

// =============================================================================
// Internal Resolution Resource Management
// =============================================================================

void Renderer::CreateInternalResolutionResources(uint32_t w, uint32_t h)
{
    // GPU-idle before releasing and reallocating resources
    WaitForPreviousFrame();

    m_InternalWidth = w;
    m_InternalHeight = h;

    std::cout << "Recreating internal-resolution resources at " << w << "x" << h << std::endl;

    // ---- GBuffer ----
    CreateGBuffer(w, h);

    // ---- Path Tracer Output Textures (Rendering/PathTracing.h/.cpp) ----
    if (m_RayTracingSupported)
    {
        m_PathTracing.OnResolutionChanged(w, h);

        CreateTexture(m_FullScreenDebugTex, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FullScreenDebug");
    }

    // ---- SHaRC + split diffuse/specular ReSTIR resources (Rendering/RestirGI.h/.cpp) ----
    m_RestirGI.CreateResources(w, h);

    // ---- ReSTIR DI buffers/textures (Rendering/RestirDI.h/.cpp) ----
    m_RestirDI.CreateResources(w, h);

    // ---- Raster HDR + NRD Textures ----
    // HDR render target for rasterizer lighting when TAA is active
    CreateTexture(m_RasterHdrOutputTex, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, 1, 1, "Tex_RasterHdrOutput");
    // ---- BakedGI probe-debug overlay + companion depth ----
    // The overlay holds the depth-tested probe geometry at internal res (the
    // DSV must match its render target — the reason the old design did a
    // manual compare); the composite upscales it onto the backbuffer. The
    // companion depth receives a CopyResource of the GBuffer depth each debug
    // frame, so the GBuffer's own resource never binds as a DSV twice.
    CreateTexture(m_ProbeDebugOverlayTex, w, h, DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET,
        nullptr, 1, 1, "Tex_ProbeDebugOverlay");
    CreateTexture(m_ProbeDebugDepthTex, w, h, DXGI_FORMAT_R32_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE,
        nullptr, 1, 1, "Tex_ProbeDebugDepth");
    // NRD/Denoise resolution-dependent resources (Rendering/Denoise.h/.cpp)
    m_Denoise.OnResolutionChanged(w, h);
    // Universal interchange textures: SSO writes, NrdPackNoise+Lighting read
    CreateTexture(m_FinalDiffuseTex, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FinalDiffuse");
    CreateTexture(m_FinalSpecularTex, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, 1, 1, "Tex_FinalSpecular");

    // ---- Visibility buffer (meshlet debug overlay R32_UINT) + HZB ----
    m_Meshlet.RecreateVisibilityBuffer(w, h);
    m_GPUCulling.RecreateHZB(w, h);

    // ---- Re-initialize NRD at new resolution ----
    if (m_Denoise.IsInitialized())
    {
        ShutdownNrd();
        InitializeNrd();
    }

    // ---- Sky cubemap + SH9 buffer (128x128 cubemap, fixed regardless of resolution) ----
    CreateSkyResources();

    std::cout << "Internal-resolution resources recreated: " << w << "x" << h << std::endl;
}

// =============================================================================
// TAA / Temporal Super-Resolution
// =============================================================================

void Renderer::CreateTaaResources(uint32_t outputW, uint32_t outputH, uint32_t internalW, uint32_t internalH)
{
    m_TAA.CreateResources(outputW, outputH, internalW, internalH);
}

void Renderer::CreateTaaPipelines()
{
    m_TAA.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

void Renderer::GenerateMotionVectors(const FrameConstants& frame)
{
    m_TAA.GenerateMotionVectors(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress,
                                 m_GBufferPass.GetGBuffer(), m_Denoise.GetMotionVectorsTex(), m_InternalWidth, m_InternalHeight);
}

void Renderer::DispatchNaiveTsr(const FrameConstants& frame, const GPUTexture& inputColor)
{
    m_TAA.Execute(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress, frame,
                  inputColor, m_GBufferPass.GetGBuffer(), m_Denoise.GetMotionVectorsTex());
}

// =============================================================================
// Meshlet Pipeline — thin delegation to GPUCulling + Meshlet
// =============================================================================

void Renderer::CreateMeshletResources()
{
    m_Meshlet.CreateResources(m_InternalWidth, m_InternalHeight);
    m_GPUCulling.CreateResources(m_InternalWidth, m_InternalHeight);
}

void Renderer::CreateMeshletPipelines()
{
    m_GPUCulling.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
    m_Meshlet.CreatePipelines(m_Device.Get(), m_Device2.Get(), m_RootSignature.Get(), m_MeshShaderSupported);
}

// =============================================================================
// Sky — Hosek-Wilkie sky model
// =============================================================================

void Renderer::CreateSkyResources()
{
    m_Sky.CreateResources(m_Device.Get(), m_InternalWidth, m_InternalHeight);
}

void Renderer::CreateSkyPipelines()
{
    m_Sky.CreatePipelines(m_Device.Get(), m_RootSignature.Get());
}

namespace
{
constexpr float kDefaultTurbidity    = 3.0f;
constexpr float kDefaultGroundAlbedo = 0.3f;
}

bool Renderer::SkyNeedsRebake(const LightConstants& sunLight) const
{
    return m_Sky.NeedsRebake(sunLight, kDefaultTurbidity, kDefaultGroundAlbedo);
}

void Renderer::ComputeSunIrradiance(const LightConstants& sunLight)
{
    m_Sky.ComputeSunIrradiance(sunLight, kDefaultTurbidity, kDefaultGroundAlbedo);
}

void Renderer::ExecuteSky(const FrameConstants& frame, const LightConstants& sunLight)
{
    ExecuteSkyOn(m_CommandList.Get(), frame, sunLight);
}

void Renderer::ExecuteSkyOn(ID3D12GraphicsCommandList* list, const FrameConstants& frame,
                            const LightConstants& sunLight)
{
    (void)frame;
    m_Sky.Execute(list, m_RootSignature.Get(),
                  m_FrameCB.gpuAddress, sunLight,
                  kDefaultTurbidity, kDefaultGroundAlbedo);
}

void Renderer::DispatchMeshletTwoPassCull(Model* model, const FrameConstants& frame,
                                           bool occlusionEnabled, int phase, bool freezeCulling)
{
    // Freeze culling: cull dispatches read the frozen snapshot (m_CullFrameCB)
    // while binning/rasterize keep the live m_FrameCB.
    D3D12_GPU_VIRTUAL_ADDRESS cullFrameAddress = freezeCulling ? m_CullFrameCB.gpuAddress : m_FrameCB.gpuAddress;
    m_GPUCulling.CullTwoPass(m_CommandList.Get(), cullFrameAddress, model, occlusionEnabled, phase,
                              m_RootSignature.Get());
}

void Renderer::DispatchMeshletBuildDispatchArgs(uint32_t phase)
{
    m_Meshlet.BuildDispatchMeshArgs(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress,
                                     m_GPUCulling.GetVisibleMeshletsCounterSRVIndex(), phase);
}

void Renderer::DispatchMeshletRasterize(Model* model, bool useVisibilityBuffer, uint32_t phase)
{
    m_Meshlet.Rasterize(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress, model,
                         m_GPUCulling.GetVisibleMeshletsSRVIndex(), m_GPUCulling.GetVisibleMeshletsCounterSRVIndex(),
                         useVisibilityBuffer, phase);
}

void Renderer::DispatchVisibilityGBufferResolve(Model* model)
{
    m_Meshlet.ResolveVisibilityGBuffer(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress, model,
                                        m_GPUCulling.GetVisibleMeshletsSRVIndex());
}

