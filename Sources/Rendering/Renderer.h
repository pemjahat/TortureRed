#pragma once

#include <memory>
#include <unordered_map>
#include <filesystem>
#include "Graphics/GraphicsTypes.h"
#include "Graphics/GraphicsHelper.h"
#include "AccelerationStructure.h"
#include "Meshlet.h"
#include "GPUCulling.h"
#include "DebugTextRenderer.h"
#include "PathTracing.h"
#include "Denoise.h"
#include "RestirDI.h"
#include "RestirGI.h"
#include "TAA.h"
#include "Shadow.h"
#include "GBuffer.h"
#include "DeferredLighting.h"
#include "Transparency.h"
#include "Sky.h"
#include "BakedGI.h"
#include "DDGI.h"
#include "Picking.h"

// Forward declarations to avoid circular dependencies
struct GLTFVertex;
struct GLTFPrimitive;

const int WINDOW_WIDTH = 1920;
const int WINDOW_HEIGHT = 1080;

// MicroProfile's per-thread GPU timestamp log. Forward-declared so this header
// does not include microprofile.h. Each worker command list owns one; the
// global log stays bound to the main command list.
struct MicroProfileThreadLogGpu;

// One recording context for a worker command list. The allocator pair matches
// the main list: EndFrame waits for the GPU every frame, and the second
// allocator is there for the day that wait goes away. `used` is written only
// on the main thread.
struct WorkerCommandContext
{
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocators[2];
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmdList;
    uint32_t frame = 0;
    MicroProfileThreadLogGpu* gpuLog = nullptr;
    uint64_t gpuWork = 0;
    bool gpuWorkPending = false;
    bool used = false;
};

class Renderer
{
public:
    Renderer();
    ~Renderer();

    bool Initialize(HWND hwnd);
    void Shutdown();
    void Resize(uint32_t width, uint32_t height);

    // Rendering functions
    void BeginFrame();

    // ---- Multithreaded recording (research; see Application::Render) ----
    // Two worker lists record in parallel: Sky (plus the BakedGI fold, which
    // has to follow the SH9 projection on the same list) and DDGI. EndFrame
    // submits them in that order, then the main list.
    //
    // Each list has a private MicroProfile GPU log. Timestamps go to one
    // worker queue, not the main GPU queue: FrameGpu is still open there, and
    // nesting a worker scope under it trips nTicks >= nChildTicks.
    // EnsureWorkerGpuLogs and MarkWorkerSlotUsed run on the main thread
    // before the tasks are submitted.
    static constexpr uint32_t kWorkerSky = 0;
    static constexpr uint32_t kWorkerDDGI = 1;
    static constexpr uint32_t kWorkerSlotCount = 2;

    void EnsureWorkerGpuLogs();
    void ReleaseWorkerGpuLogs();
    MicroProfileThreadLogGpu* GetWorkerGpuLog(uint32_t slot) const;
    ID3D12GraphicsCommandList* BeginWorkerRecording(uint32_t slot);
    void EndWorkerRecording(uint32_t slot);
    void MarkWorkerSlotUsed(uint32_t slot);
    void SubmitWorkerGpuTimestamps();

    void EndFrame();
    void Present();

    void BuildAccelerationStructures(class Model* model);
    void DispatchRays(class Model* model, const FrameConstants& frame, const LightConstants& light);
    void DispatchRestirGI(class Model* model, const FrameConstants& frame);

    // Baked GI probe system (task017 step 1) — EXCLUSIVE indirect source with
    // ReSTIR GI (bakedGIMode in FrameConstants arbitrates).
    void CreateBakedGIPipelines();
    // Bakes the 16-direction sky basis AND the response for every one of the 17
    // hour states, so the runtime fold always has a pair of records to
    // interpolate. The state directions come from
    // BakedGI::SunDirectionAtHourCPU, not from a caller argument: the sun is the
    // hour, so a live direction must not reach the bake.
    bool BakeGIProbes(class Model* model, float spacing,
                      BakedGI::ProbeOffsetBakeMode offsetMode = BakedGI::ProbeOffsetBakeMode::LoadFromDisk);
    // Rebake one probe on a synced GPU. Every other probe is left unchanged.
    bool RebakeSingleGIProbe(class Model* model, uint32_t probeIndex);
    // Copies a dirty probe-offset shadow onto the GPU. No-op when nothing changed.
    void UploadBakedGIProbeOffsets();
    // Copies a dirty active-probe index list onto the GPU. No-op when nothing changed.
    void UploadBakedGIActiveProbes();
    // On-demand ray-debug re-trace of ONE probe. Debug only; the caller runs it
    // on a synced GPU (the BakeGIProbes pattern) and then reads the log.
    // source selects the baked table the replay reads: the sun hour-state table or
    // the sky quadrature table. skyDirection is the fibonacci bin, read only by the
    // SKY source. sunState must be the state the bake was asked for, or the replay
    // traces another state's rays and the self-check reports MISMATCH.
    bool RayDebugBakedGI(class Model* model, uint32_t probeIndex,
                         BakedGI::RayDebugSource source,
                         uint32_t skyDirection,
                         uint32_t sunState = 8u);
    // On-demand lighting readback for MCP. Runs on a synced GPU before BeginFrame.
    bool ReadBakedGIProbeIrradiance(const uint32_t* probeIndices, uint32_t count,
                                    std::vector<BakedGI::ProbeIrradianceSample>& out);
    bool ReadBakedGIProbeDirectionalIrradiance(const uint32_t* probeIndices, uint32_t count,
                                               const float worldNormal[3],
                                               std::vector<BakedGI::ProbeDirectionalSample>& out);
    bool ReadBakedGIReceiver(const FrameConstants& frame,
                             const float worldPosition[3], const float worldNormal[3],
                             const float viewDirection[3],
                             BakedGI::ReceiverSample& out);
    bool ReadBakedGIReceiverWeights(const FrameConstants& frame,
                                    const float worldPosition[3], const float worldNormal[3],
                                    const float viewDirection[3],
                                    BakedGI::ReceiverWeightsSample& out);
    bool ReadBakedGIProbeGeometry(class Model* model, const FrameConstants& frame,
                                  const uint32_t* probeIndices, uint32_t count, bool includeRays,
                                  std::vector<BakedGI::ProbeGeometrySample>& out);
    bool ReadBakedGIProbeOffsetEval(class Model* model, const FrameConstants& frame,
                                    uint32_t probeIndex, const float* offsets, uint32_t evalCount,
                                    const float* receiverPosition, const float* receiverNormal,
                                    std::vector<BakedGI::ProbeOffsetEvalSample>& out);
    // On-demand first-bounce photon-map emit for ONE sun hour state. Debug
    // only (the transport bake reads nothing from it); the caller runs it on a
    // synced GPU (the BakeGIProbes pattern) and LogPhotonStats rides the wait.
    // sunState selects the emission direction from the baked equinox arc;
    // raysPerAxis squares into the emission grid resolution.
    bool PhotonBakeGI(class Model* model, uint32_t sunState, uint32_t raysPerAxis);

    // The sun column is the two-record hour blend. There is no other mode.
    // singleProbeIndex kSingleProbeNone folds the whole grid.
    void DispatchBakedGIUpdate(const FrameConstants& frame, const LightConstants& sun,
                               float giHour,
                               uint32_t singleProbeIndex = BakedGI::kSingleProbeNone);
    // The same recording on the WORKER command list (the multithreaded
    // recording research): list == nullptr records on the main list, which
    // keeps the single-threaded path byte-identical.
    void DispatchBakedGIUpdateOn(ID3D12GraphicsCommandList* list, const FrameConstants& frame,
                                 const LightConstants& sun, float giHour,
                                 uint32_t singleProbeIndex = BakedGI::kSingleProbeNone);
    void DrawBakedGIProbeDebug(class Model* model, const FrameConstants& frame, uint32_t outputWidth, uint32_t outputHeight);
    void UploadBakedGIProbeIndexLabels();
    void DispatchBakedGIProbeIndexLabels(uint32_t backbufferWidth, uint32_t backbufferHeight);
    BakedGI& GetBakedGI() { return m_BakedGI; }
    const BakedGI& GetBakedGI() const { return m_BakedGI; }

    // DDGI (indirect method 3) — a runtime octahedral irradiance probe volume.
    // Exclusive with BakedGI and ReSTIR GI; ddgiMode in FrameConstants
    // arbitrates. See docs/task023-ddgi-implementation-plan.md.
    void CreateDDGIPipelines();
    bool SetupDDGI(class Model* model, float spacing);
    void RecordDDGIFrame(class Model* model, const FrameConstants& frame, const LightConstants& sun);
    // The worker-list spelling of the above (multithreaded recording research).
    void RecordDDGIFrameOn(ID3D12GraphicsCommandList* list, class Model* model,
                           const FrameConstants& frame, const LightConstants& sun);
    void DrawDDGIDebug(const FrameConstants& frame, uint32_t outputWidth, uint32_t outputHeight);
    DDGI& GetDDGI() { return m_DDGI; }
    void CopyTextureToBackBuffer(const GPUTexture& texture);
    void DrawPathVizLines(const FrameConstants& frame);

    // Screen picking — resolve one click on a synced GPU, then draw the marker.
    void CreatePickingPipelines();
    bool ResolvePick(const FrameConstants& displayedFrame,
                     uint32_t pixelX, uint32_t pixelY);
    void DispatchPickSphere(D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress);
    void ClearPick();
    const PickedSurface& GetPickedSurface() const { return m_Picking.GetSurface(); }
    bool HasPickedSurface() const { return m_Picking.HasSurface(); }

    // Resource creation
    void CreateRootSignature();
    void CreatePipelineState();
    void CreateRayTracingPipeline();
    void CreateRasterIndirectGIResources();
    void CreateRasterIndirectGIPipelines();
    void CreateRestirDIResources();
    void CreateRestirDIPipelines();
    void DispatchRestirDI(class Model* model, const FrameConstants& frame);

    // Sky rendering (Hosek-Wilkie sky model)
    void CreateSkyResources();
    void CreateSkyPipelines();
    void ExecuteSky(const FrameConstants& frame, const LightConstants& sunLight);
    // The worker-list spelling (multithreaded recording research).
    void ExecuteSkyOn(ID3D12GraphicsCommandList* list, const FrameConstants& frame,
                      const LightConstants& sunLight);
    // CPU-only. NeedsRebake does not clear the bake flag. ComputeSunIrradiance
    // writes m_SunIrradiance for BakedGI, DDGI, and the directional light
    // before any command list is opened, so those passes do not wait on the
    // sky bake thread.
    bool SkyNeedsRebake(const LightConstants& sunLight) const;
    void ComputeSunIrradiance(const LightConstants& sunLight);
    uint32_t GetSkyCubemapSRVIndex()  const { return m_Sky.GetSkyCubemapSRVIndex(); }
    uint32_t GetSkySH9BufferSRVIndex() const { return m_Sky.GetSkySH9BufferSRVIndex(); }
    uint32_t GetSkyMatrixSRVIndex() const { return m_Sky.GetSkyMatrixSRVIndex(); }
    uint32_t GetSkyMatrixUAVIndex() const { return m_Sky.GetSkyMatrixUAVIndex(); }
    DirectX::XMFLOAT3 GetSunIrradiance() const { return m_Sky.GetSunIrradiance(); }

    // TAA / Temporal Super-Resolution
    void CreateTaaResources(uint32_t outputW, uint32_t outputH, uint32_t internalW, uint32_t internalH);
    void CreateTaaPipelines();
    void DispatchNaiveTsr(const FrameConstants& frame, const GPUTexture& inputColor);
    void GenerateMotionVectors(const FrameConstants& frame);
    GPUTexture& GetTaaOutputTex() { return m_TAA.GetOutputTex(); }
    GPUTexture& GetNrdMotionVectorsTex() { return m_Denoise.GetMotionVectorsTex(); }
    bool IsTaaEnabled() const { return m_TAA.IsEnabled(); }

    // Internal resolution resource management
    void CreateInternalResolutionResources(uint32_t w, uint32_t h);
    uint32_t GetInternalWidth() const { return m_InternalWidth; }
    uint32_t GetInternalHeight() const { return m_InternalHeight; }

    // GBuffer management
    void CreateGBuffer(uint32_t w, uint32_t h);
    void ExecuteGBufferPass(class Model* model, const DirectX::BoundingFrustum& frustum, bool enableDepthPrePass);
    void ExecuteLightingPass(class Model* model, const FrameConstants& frame, bool rasterTaaActive,
                              bool debugActive, bool debugShadowMap, uint32_t outputWidth, uint32_t outputHeight);
    void ExecuteTransparencyPass(class Model* model, const DirectX::BoundingFrustum& frustum,
                                  bool rasterTaaActive, uint32_t outputWidth, uint32_t outputHeight);

    // Shader compilation

    std::vector<char> LoadShader(const std::string& filename);

    // Constant buffer management
    void UpdateFrameCB(const FrameConstants& frameConstants);
    // Frozen snapshot of FrameConstants used by cull dispatches when freeze culling is on
    void UpdateCullFrameCB(const FrameConstants& frameConstants);

    // Getters
    ID3D12Device* GetDevice() const { return m_Device.Get(); }
    ID3D12GraphicsCommandList* GetCommandList() const { return m_CommandList.Get(); }
    ID3D12CommandQueue* GetCommandQueue() const { return m_CommandQueue.Get(); }
    ID3D12CommandQueue* GetCopyQueue() const { return m_CopyQueue.Get(); }
    ID3D12CommandAllocator* GetCommandAllocator() const { return m_CommandAllocator.Get(); }
    ID3D12RootSignature* GetRootSignature() const { return m_RootSignature.Get(); }
    ID3D12CommandSignature* GetCommandSignature() const { return m_CommandSignature.Get(); }
    ID3D12PipelineState* GetDebugPSO() const { return m_DebugPSO.Get(); }
    ID3D12PipelineState* GetProbeSphereDebugPSO() const { return m_ProbeSphereDebugPSO.Get(); }
    
    // Ray Tracing Getters
    bool IsRayTracingSupported() const { return m_RayTracingSupported; }
    void ExecuteCommandList();

    // Pass management
    D3D12_CPU_DESCRIPTOR_HANDLE GetCurrentBackBufferRTV() const;
    ID3D12Resource* GetCurrentBackBuffer() const;

    D3D12_GPU_VIRTUAL_ADDRESS GetFrameGPUAddress() const { return m_FrameCB.gpuAddress; }
    D3D12_GPU_VIRTUAL_ADDRESS GetCullFrameGPUAddress() const { return m_CullFrameCB.gpuAddress; }
    void TransitionBackBuffer(D3D12_RESOURCE_STATES newState);

    // Background color
    float m_BackgroundColor[3] = { 0.098f, 0.098f, 0.439f }; // Default: Dark blue

    // GBuffer access
    GBuffer& GetGBuffer() { return m_GBufferPass.GetGBuffer(); }
    GPUTexture& GetShadowMap() { return m_Shadow.GetShadowMap(); }
    GPUTexture& GetPathTracerOutput() { return m_PathTracing.GetOutput(); }
    GPUTexture& GetPathTracerHdrOutput() { return m_PathTracing.GetHdrOutput(); }
    GPUTexture& GetDIDiffuseIntermediate()  { return m_RestirDI.GetDIDiffuseIntermediate(); }
    GPUTexture& GetDISpecularIntermediate() { return m_RestirDI.GetDISpecularIntermediate(); }
    GPUTexture& GetGIDiffuseIntermediate()  { return m_RestirGI.GetGIDiffuseIntermediate(); }
    GPUTexture& GetGISpecularIntermediate() { return m_RestirGI.GetGISpecularIntermediate(); }
    GPUTexture& GetNrdDenoisedDiffuseTex()  { return m_Denoise.GetDenoisedDiffuseTex(); }
    GPUTexture& GetNrdDenoisedSpecularTex() { return m_Denoise.GetDenoisedSpecularTex(); }
    GPUTexture& GetFinalDiffuseTex()        { return m_FinalDiffuseTex; }
    GPUTexture& GetFinalSpecularTex()       { return m_FinalSpecularTex; }
    GPUTexture& GetRasterHdrOutputTex() { return m_RasterHdrOutputTex; }
    // The BakedGI debug overlay's SRV (internal-res R8G8B8A8). Published once
    // per frame into FrameConstants for the composite pass. -1 before the
    // first CreateInternalResolutionResources, which cannot happen before the
    // first frame.
    int GetProbeDebugOverlaySRVIndex() const { return m_ProbeDebugOverlayTex.srvIndex; }
    GPUTexture& GetRestirDebugHeatmap()       { return m_PathTracing.GetRestirDebugHeatmap(); }
    GPUTexture& GetFullScreenDebugTex()       { return m_FullScreenDebugTex; }
    ID3D12PipelineState* GetFullScreenDebugPSO() const { return m_FullScreenDebugPSO.Get(); }
    ID3D12PipelineState* GetFullScreenDebugHdrPSO() const { return m_FullScreenDebugHdrPSO.Get(); }
    UINT GetIrCacheSRVIndex() const { return (UINT)m_IrCacheIrradianceBuf.uavIndex; }
    const IrCacheBindlessIndices& GetIrCacheBindlessIndices() const { return m_IrCacheIndices; }
    void DrawProbeSpheresDebug();

    // Lights
    void CreateLightsBuffer() { m_DeferredLighting.CreateLightsBuffer(); }
    void UpdateLightsBuffer(const std::vector<LightConstants>& lights) { m_DeferredLighting.UpdateLightsBuffer(lights); }
    D3D12_GPU_VIRTUAL_ADDRESS GetLightsBufferGPUAddress() const { return m_DeferredLighting.GetLightsBufferGPUAddress(); }
    UINT GetLightsDescriptorIndex() const { return m_DeferredLighting.GetLightsDescriptorIndex(); }

    // Light LUT buffer for O(1) importance sampling
    void CreateLightLUTBuffer() { m_DeferredLighting.CreateLightLUTBuffer(); }
    void UpdateLightLUTBuffer(const std::vector<LightConstants>& lights) { m_DeferredLighting.UpdateLightLUTBuffer(lights); }
    UINT GetLightLUTDescriptorIndex() const { return m_DeferredLighting.GetLightLUTDescriptorIndex(); }

    // Shader hot-reload: call once per frame; GPU-syncs and rebuilds only changed PSOs.
    void CheckAndReloadShaders();

    // Meshlet pipeline
    void CreateMeshletResources();
    void CreateMeshletPipelines();
    // Hierarchical two-stage meshlet culling: CullInstancesCS → CullMeshletsCS (GPUCulling).
    void DispatchMeshletTwoPassCull(class Model* model, const FrameConstants& frame,
                                     bool occlusionEnabled, int phase, bool freezeCulling = false);
    void DispatchMeshletBuildDispatchArgs(uint32_t phase); // 1-thread CS: builds indirect DispatchMesh args from this phase's counter slot
    void DispatchMeshletRasterize(class Model* model, bool useVisibilityBuffer, uint32_t phase); // Mesh Shader rasterize — single ExecuteIndirect
    void DispatchVisibilityGBufferResolve(class Model* model); // Full-screen: visibility token -> albedo/normal/material
    bool IsMeshShaderSupported() const { return m_MeshShaderSupported; }

    // HZB (Hierarchical Z-Buffer) — GPUCulling owns the HZB chain.
    void DispatchBuildHZB() { m_GPUCulling.BuildHZB(m_CommandList.Get(), m_GBufferPass.GetGBuffer().depth); }
    GPUTexture& GetHZB() { return m_GPUCulling.GetHZB(); }
    uint32_t GetHZBMips() const { return m_GPUCulling.GetHZBMips(); }
    void DispatchHZBDebugView(uint32_t outputUAVIdx, uint32_t width, uint32_t height, int mipLevel)
    { m_GPUCulling.DebugViewHZB(m_CommandList.Get(), m_RootSignature.Get(), outputUAVIdx, width, height, mipLevel); }
    void SetOccludedRectDebug(bool enabled) { m_GPUCulling.SetDebugRecordOccluded(enabled); }
    void SetDebugRecordMip(bool enabled) { m_GPUCulling.SetDebugRecordMip(enabled); }
    void DispatchOccludedRectsDebug(D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress, GPUTexture& output, uint32_t width, uint32_t height)
    { m_GPUCulling.DrawOccludedRects(m_CommandList.Get(), m_RootSignature.Get(), frameCBAddress, output, width, height); }
    void RenderDebugTextOverlay(D3D12_GPU_VIRTUAL_ADDRESS frameCBAddress, D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t width, uint32_t height)
    { m_DebugTextRenderer.Render(m_CommandList.Get(), m_RootSignature.Get(), frameCBAddress, rtv, width, height); }
    uint32_t GetDebugRenderDataUAVIndex() const { return m_DebugTextRenderer.GetRenderDataUAVIndex(); }
    uint32_t GetDebugGlyphSRVIndex() const { return m_DebugTextRenderer.GetGlyphSRVIndex(); }
    float GetDebugFontSize() const { return m_DebugTextRenderer.GetFontSize(); }
    void DispatchDepthReadout(uint32_t backbufferWidth, uint32_t backbufferHeight)
    { m_GPUCulling.EmitDepthReadout(m_CommandList.Get(), m_RootSignature.Get(),
                                 GetDebugRenderDataUAVIndex(), GetDebugGlyphSRVIndex(), GetDebugFontSize(),
                                 backbufferWidth, backbufferHeight); }
    void SetShowCullStats(bool show) { m_GPUCulling.SetShowCullStats(show); }
    bool GetShowCullStats() const { return m_GPUCulling.GetShowCullStats(); }
    void DispatchEmitCullStats(uint32_t totalInstances, uint32_t totalMeshlets,
                                uint32_t backbufferWidth, uint32_t backbufferHeight)
    { m_GPUCulling.EmitCullStats(m_CommandList.Get(), m_RootSignature.Get(), m_FrameCB.gpuAddress,
                                  GetDebugRenderDataUAVIndex(), GetDebugGlyphSRVIndex(), GetDebugFontSize(),
                                  backbufferWidth, backbufferHeight, totalInstances, totalMeshlets); }

    // Visibility buffer for meshlet debug overlay — delegated to MeshletPass (vis buf) / GPUCulling (mips)
    GPUTexture& GetVisibilityBuffer() { return m_Meshlet.GetVisibilityBuffer(); }
    int GetVisibleMeshletsSRVIndex() const { return m_GPUCulling.GetVisibleMeshletsSRVIndex(); }
    int GetVisibleMeshletMipsSRVIndex() const { return m_GPUCulling.GetVisibleMeshletMipsSRVIndex(); }
    GPUBuffer& GetVisibleMeshletMipsBuffer() { return m_GPUCulling.GetVisibleMeshletMipsBuffer(); }
    ID3D12PipelineState* GetMeshletDebugViewPSO() const { return m_Meshlet.GetDebugViewPSO(); }
    int GetMeshletDebugMode() const { return m_Meshlet.GetDebugMode(); }
    void SetMeshletDebugMode(int mode) { m_Meshlet.SetDebugMode(mode); }

private:
    void GetHardwareAdapter(IDXGIFactory1* pFactory, IDXGIAdapter1** ppAdapter);
    void WaitForPreviousFrame();
    bool InitializeNrd();
    void ShutdownNrd();
    bool NRDDenoise(const FrameConstants& frame);

    // Shader hot-reload helpers
    void SetupShaderTimestamps();

    // DirectX 12 objects
    Microsoft::WRL::ComPtr<ID3D12Device> m_Device;
    Microsoft::WRL::ComPtr<ID3D12Device2> m_Device2; // For CreatePipelineState (pipeline state streams, mesh shader PSOs)
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> m_CommandQueue;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> m_CopyQueue;
    Microsoft::WRL::ComPtr<IDXGISwapChain4> m_SwapChain;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_RTVHeap;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_RenderTargets[2];
    D3D12_RESOURCE_STATES m_BackBufferStates[2] = { D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_PRESENT };
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> m_CommandAllocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> m_CommandList;
    // Sky, then DDGI. Submission order is the array order.
    WorkerCommandContext m_Workers[kWorkerSlotCount];
    int m_WorkerGpuQueue = -1;
    WorkerCommandContext& WorkerAt(uint32_t slot);
    const WorkerCommandContext& WorkerAt(uint32_t slot) const;
    Microsoft::WRL::ComPtr<ID3D12Fence> m_Fence;
    // Pipeline States
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_DebugPSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_ProbeSphereDebugPSO;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> m_RootSignature;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_CommandSignature;

    // Ray Tracing
    bool m_RayTracingSupported = false;
    PathTracing m_PathTracing;

    // Light Resources
    DeferredLighting m_DeferredLighting;

    AccelerationStructure m_AccelStructure;

    // Rasterizer Indirect GI
    // ------- spatial irradiance cache buffers -------
    GPUBuffer m_IrCacheMetaBuf;          // 4 x uint meta counters
    GPUBuffer m_IrCachePoolBuf;          // uint free-list  [MAX_ENTRIES]
    GPUBuffer m_IrCacheGridMetaBuf;      // uint per cell (entryIdx<<3 | flags)  [TOTAL_CELLS]
    GPUBuffer m_IrCacheEntryCellBuf;     // uint entry->cell [MAX_ENTRIES]
    GPUBuffer m_IrCacheIrradianceBuf;    // Reservoir payload [MAX_ENTRIES]
    GPUBuffer m_IrCacheLifeBuf;          // uint life       [MAX_ENTRIES]
    GPUBuffer m_IrCacheIndirectionBuf;   // uint compact list [MAX_ENTRIES]
    GPUBuffer m_IrCacheTraceArgsBuf;     // uint3 indirect dispatch args
    // --- position voting buffers ---
    GPUBuffer m_IrCachePosBuf;           // float4[MAX_ENTRIES] — applied probe positions (read by Update)
    GPUBuffer m_IrCacheRepropBuf;        // float4[MAX_ENTRIES] — voted proposal positions (written by Update)
    GPUBuffer m_IrCacheRepropCountBuf;   // uint[MAX_ENTRIES]   — vote counters (cleared by Age, inc'd by Update)
    bool      m_IrCacheInitialized = false;
    IrCacheBindlessIndices m_IrCacheIndices = {};

    // ------- ReSTIR GI (SHaRC + split diffuse/specular)
    RestirGI m_RestirGI;

    // ------- Baked GI probe system -------
    BakedGI m_BakedGI;

    // ------- DDGI probe volume (indirect method 3) -------
    DDGI m_DDGI;

    GPUTexture m_RasterHdrOutputTex;          // Internal-res HDR output for rasterizer TAA
    // BakedGI probe-debug overlay (internal res, LDR) + its companion depth:
    // the geometry views draw here against a COPY of the GBuffer depth
    // (test+write — Adria-style occlusion, balls hide behind walls AND each
    // other), and the composite pass blends the overlay onto the backbuffer.
    GPUTexture m_ProbeDebugOverlayTex;
    GPUTexture m_ProbeDebugDepthTex;
    // ---- NRD/Denoise textures/state: moved to Rendering/Denoise.h/.cpp ----
    Denoise m_Denoise;
    GPUTexture m_FinalDiffuseTex;          // Universal interchange: SSO writes, NrdPackNoise+Lighting read
    GPUTexture m_FinalSpecularTex;         // Universal interchange: SSO writes, NrdPackNoise+Lighting read
    GPUTexture m_FullScreenDebugTex;       // Unified debug output: SHaRC/heatmap/field debug → FullScreenDebug.hlsl

    // ------- spatial ircache PSOs -------
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IrCachePoolInitPSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IrCachePrepareAgePSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IrCacheAgePSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IrCachePrepareTracePSO;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_IrCacheUpdatePSO;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_DispatchCommandSignature;

    
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_FullScreenDebugPSO;    // Debug PSO targeting R8G8B8A8_UNORM (LDR, with tonemapping)
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_FullScreenDebugHdrPSO; // Debug PSO targeting R16G16B16A16_FLOAT (HDR, no tonemapping)

    // ------- ReSTIR DI
    RestirDI m_RestirDI;

    // ------- ReSTIR GI/SHaRC PSOs; only the shared bridge stays here -------
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_NrdStoreShadingOutputPSO;    // Generic 2-input/2-output bridge → Final* (shared by RestirDI + RestirGI, stays in Renderer for now)

    // ------- Path Visualization -------

    // ------- Internal resolution tracking -------
    uint32_t m_InternalWidth = WINDOW_WIDTH;
    uint32_t m_InternalHeight = WINDOW_HEIGHT;

    // ------- TAA / Temporal Super-Resolution -------
    TAA m_TAA;

    // GBuffer resources
    GBufferPass m_GBufferPass;
    Shadow m_Shadow;
    Transparency m_Transparency;

    // Constant Buffers
    GPUBuffer m_FrameCB;
    GPUBuffer m_CullFrameCB; // Frozen FrameConstants snapshot for freeze-culling debug

    // Synchronization
    UINT m_FrameIndex;
    HANDLE m_FenceEvent;
    UINT64 m_FenceValue;

    // Shader hot-reload: tracks all .hlsl timestamps under Sources/Shaders/
    std::unordered_map<std::string, std::filesystem::file_time_type>  m_ShaderTimestamps;

    // ----- Meshlet Pipeline -----
    bool m_MeshShaderSupported = false;
    MeshletPass m_Meshlet;
    GPUCulling  m_GPUCulling;
    DebugTextRenderer m_DebugTextRenderer; // GPU on-screen debug text/lines (task008)

    Sky m_Sky; // Hosek-Wilkie sky model
    Picking m_Picking;

    // Prevent copying
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
};