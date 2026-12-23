#include "pch.h"

#include "Application.h"
#include <SDL_syswm.h>
#include <DirectXCollision.h>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include "Core/TaskScheduler.h"
#include "Tools/EngineRemoteHandlers.h"
#include "Rendering/BakedGI.h"

const char* WINDOW_TITLE = "TortureRed";

Application::Application()
    : m_IsRunning(false)
    , m_Window(nullptr)
    , m_RightMouseButtonHeld(false)
    , m_LastMouseX(0)
    , m_LastMouseY(0)
    , m_FrameConstants{}
{
    m_LastViewMatrix = DirectX::XMMatrixIdentity();
}

Application::~Application()
{
    Shutdown();
}

void Application::ConfigureRemote(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "-no-mcp") == 0)
        {
            m_McpEnabled = false;
        }
        else if (std::strcmp(argv[i], "-mcp-port") == 0 && i + 1 < argc)
        {
            const int port = std::atoi(argv[++i]);
            if (port > 0 && port <= 65535)
                m_McpPort = (uint16_t)port;
        }
    }
}

void Application::Run()
{
    Initialize();

    m_IsRunning = true;
    Uint32 lastTime = SDL_GetTicks();

    while (m_IsRunning)
    {
        Uint32 frameStart = SDL_GetTicks();
        float deltaTime = (frameStart - lastTime) / 1000.0f;
        lastTime = frameStart;

        ProcessEvents();
        Update(deltaTime);
        Render();

        // Adaptive FPS limiter — sleeps only the remaining budget instead of
        // a fixed 16 ms, so fast frames don't burn CPU and slow frames aren't
        // pushed further behind.
        if (m_FPSLimitEnabled)
        {
            Uint32 frameElapsed = SDL_GetTicks() - frameStart;
            Uint32 targetMs = static_cast<Uint32>(1000.0f / m_TargetFPS);
            if (frameElapsed < targetMs)
                SDL_Delay(targetMs - frameElapsed);
        }
    }
}

void Application::Initialize()
{
    // RenderDoc must enter the process before the D3D12 device is created.
    // Then the capture layer can wrap the device. A capture is impossible when
    // this call happens later.
    m_RenderDoc.Initialize(RenderDocCapture::kDefaultCapturePathTemplate);

    // Initialize SDL
    CHECK_BOOL(SDL_Init(SDL_INIT_VIDEO) == 0, "SDL_Init failed");

    // Create window
    m_Window = SDL_CreateWindow(
        WINDOW_TITLE,
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        SDL_WINDOW_SHOWN
    );
    CHECK_BOOL(m_Window != nullptr, "SDL_CreateWindow failed");

    // Initialize renderer
    SDL_SysWMinfo wmInfo;
    SDL_VERSION(&wmInfo.version);
    SDL_GetWindowWMInfo(m_Window, &wmInfo);
    HWND hwnd = wmInfo.info.win.window;

    CHECK_BOOL(m_Renderer.Initialize(hwnd), "Renderer initialization failed");

    // Initialize microprofile
    MicroProfileOnThreadCreate("Main");
    MicroProfileSetEnableAllGroups(true);
    MicroProfileSetForceMetaCounters(true);
    void* commandQueue = m_Renderer.GetCommandQueue();
    void* copyQueue = m_Renderer.GetCopyQueue();
    MicroProfileGpuInitD3D12(m_Renderer.GetDevice(), 1, &commandQueue, &copyQueue);
    MICROPROFILE_CONDITIONAL(MICROPROFILE_GPU_INIT_QUEUE("GPU-Graphics-Queue"));
    MicroProfileSetCurrentNodeD3D12(0);

    m_Renderer.CreateLightsBuffer();
    m_Renderer.CreateLightLUTBuffer();

    // The multithreaded-rendering research scheduler: persistent workers for
    // the parallel command-list chunk (and ParallelFor for later phases).
    TaskScheduler::Get().Initialize();

    // Set camera projection parameters (reverse-Z: nearZ controls NDC depth=1.0 plane)
    float aspectRatio = static_cast<float>(WINDOW_WIDTH) / WINDOW_HEIGHT;
    float fovY = 60.0f * (PI / 180.0f); // 60 degrees
    float nearZ = 0.1f;  // Reverse-Z: near clip at z_view = -1.0
    float farZ  = 0.0f;  // Reverse-Z sentinel: infinite far plane
    m_Camera.SetProjectionParameters(fovY, aspectRatio, nearZ, farZ);
    
    m_FrameConstants.enableRestir = 0;
    m_FrameConstants.enableAvoidCaustics = 1;
    m_FrameConstants.enableIndirectSpecular = 0;
    m_FrameConstants.enableReservoirLobeCheck = 1;
    m_FrameConstants.enableNrdRelax = 1;
    m_FrameConstants.enableNrdValidation = 0;
    m_FrameConstants.rtrRoughReuseThreshold = 0.6f;
    m_FrameConstants.lightSamplingMode = 0; // 0=uniform, 1=importance, 2=brute force
    m_FrameConstants.sharcSceneScale = 50.0f;
    m_FrameConstants.sharcAccumulationFrameNum = 128;
    m_FrameConstants.sharcStaleFrameNum = 32;
    m_FrameConstants.sharcDebug = 0;
    m_FrameConstants.restirReservoirDebugMode = RESTIR_RESERVOIR_DEBUG_OFF;
    // Indirect GI defaults: enabled, probe (baked) method — matches
    // m_IndirectGIEnabled/m_IndirectGIMethod; the checkbox + enum in
    // RenderImGui arbitrates the exclusive engine flags from that state.
    m_FrameConstants.bakedGIMode = 1;
    m_FrameConstants.bakedGIValid = 0;
    m_FrameConstants.bakedGIProbeSRVIndex = 0;
    m_FrameConstants.bakedGIProbeMetaSRVIndex = 0;
    m_FrameConstants.bakedGIProbeSkySRVIndex = 0;
    m_FrameConstants.bakedGIProbeSunSRVIndex = 0;
    m_FrameConstants.bakedGIProbeVisSRVIndex = 0;
    m_FrameConstants.bakedGIGridMinX = 0.0f;
    m_FrameConstants.bakedGIGridMinY = 0.0f;
    m_FrameConstants.bakedGIGridMinZ = 0.0f;
    m_FrameConstants.bakedGISpacing = 2.0f;
    m_FrameConstants.bakedGIDimX = 0;
    m_FrameConstants.bakedGIDimY = 0;
    m_FrameConstants.bakedGIDimZ = 0;
    m_FrameConstants.bakedGIDebugView = 0;
    // RETIRED and INERT: the SH9 sky-visibility field and its V debug view are
    // gone (2026-11-06, option A follow-up). Nothing reads this; the sentinel
    // is published once here. The FIELD stays: FrameConstants is append-only.
    m_FrameConstants.bakedGISkyVisSRVIndex = 0xFFFFFFFFu;
    m_FrameConstants.bakedGIProbeOffsetSRVIndex = BakedGI::kProbeOffsetNoSRV;
    m_FrameConstants.bakedGIActiveProbeSRVIndex = BakedGI::kActiveProbeNoSRV;
    m_FrameConstants.bakedGIActiveProbeCount = 0;
    m_FrameConstants.bakedGIIrradianceGapRatio = 20.0f;
    m_FrameConstants.bakedGIDebugScale = 1.0f;
    // Ray-debug constants: the SRV index starts at the "no buffer" sentinel
    // (0xFFFFFFFF), not 0, because 0 is a legal descriptor index. The Ray Fan
    // shader early-outs on the sentinel. Application::FillRayDebugConstants
    // overwrites these every frame.
    m_FrameConstants.bakedGIRayDebugSRVIndex = 0xFFFFFFFFu;
    m_FrameConstants.bakedGIRayDebugProbe = 0;
    m_FrameConstants.bakedGIRayDebugChannel = 1;   // albedo
    m_FrameConstants.bakedGIRayDebugLength = 8.0f; // probe spacings
    m_FrameConstants.bakedGIMomentsChannel = 0;    // mean distance (view 11)
    // The record group and the delta source: "no dump yet". kRayDebugNoDir is
    // 0xFFFFFFFF, and the fan's direction guard rejects it the same way it rejects
    // a group past the basis, so frame 0 draws nothing and marks no bin.
    m_FrameConstants.bakedGIRayDebugDir = BakedGI::kRayDebugNoDir;
    m_FrameConstants.bakedGIRayDebugSource = (uint32_t)BakedGI::RayDebugSource::Sun;
    m_FrameConstants.bakedGIRayDebugSkyDir = BakedGI::kRayDebugNoDir;
    // Cage Trace (view 9) ray override: the "no override" sentinel, so the first
    // frame traces the shader's own argmax. Application::FillRayDebugConstants
    // overwrites it every frame from m_BakedGIRayDebugRay.
    m_FrameConstants.bakedGIRayDebugRay = BakedGI::kNoRayPick;
    // Efb-contribution balls (view 8): the sentinel until a bake folds the
    // terms, exactly like the ray-debug buffer above. Application::Update
    // overwrites both every frame from the live BakedGI getters.
    m_FrameConstants.bakedGIEfbIterSRVIndex = 0xFFFFFFFFu;
    m_FrameConstants.bakedGIEfbBaseSRVIndex = 0xFFFFFFFFu;
    // Sun-fold weights (the Ray Fan's DeltaDirections channel). Zero until the
    // first Application::Update fills them, so that channel enabled on frame 0
    // paints all 16 boxes black rather than reading whatever the allocation held.
    // The weight lives in .x: the field is a float4 array so that the CPU and the
    // GPU agree on its stride (SharedTypes.h).
    for (uint32_t sunDir = 0; sunDir < BakedGI::kDirections; ++sunDir)
        m_FrameConstants.bakedGISunWeight[sunDir].x = 0.0f;
    m_FrameConstants.bakedGILeakDebug = 0;
    m_FrameConstants.bakedGIVisCheck = 1; // step-3 weights on by default (A/B off = plain step-1 fetch)
    // Photon map (view 10): the "no map" sentinel until a bake emits one, for
    // the same reason as the ray-debug and Efb sentinels above — 0 is a legal
    // descriptor index, and the shader early-outs on the sentinel. The index
    // list sentinel follows the same rule: the list is derived data that the
    // count readout builds, so it exists one step later than the deposits.
    m_FrameConstants.bakedGIPhotonSRVIndex = BakedGI::kPhotonNoSRV;
    m_FrameConstants.bakedGIPhotonIdxSRVIndex = BakedGI::kPhotonIdxNoSRV;
    m_FrameConstants.bakedGIPhotonCount = 0;
    m_FrameConstants.bakedGIPhotonSunState = 0;
    m_FrameConstants.bakedGIPhotonFluxScale = 1.0f;
    // Fetch-side sky ambient (option A): the sentinels until a bake fills the
    // bins and a sky bake writes the matrix — the fetch is bounce-only until then.
    m_FrameConstants.bakedGIVisBinsSRVIndex = BakedGI::kSkyVisBinsNoSRV;
    m_FrameConstants.bakedGIAmbientMatrixSRVIndex = Sky::kMatrixNoSRV;
    m_FrameConstants.skyMatrixUAVIdx = 0;
    // RETIRED and INERT: the ambient-mode flag. The ambient is unconditional
    // now (2026-11-06); nothing reads the field. Published once, 0, forever.
    m_FrameConstants.bakedGIAmbientSky = 0;
    // DDGI defaults: off until the ImGui method selector picks it. The atlas and
    // the probe buffers do not exist until SetupDDGI runs, so ddgiValid stays 0.
    m_FrameConstants.ddgiMode = 0;
    m_FrameConstants.ddgiValid = 0;
    m_FrameConstants.ddgiIrradianceSRVIndex = 0;
    m_FrameConstants.ddgiDepthSRVIndex = 0;
    m_FrameConstants.ddgiProbeStateSRVIndex = 0;
    m_FrameConstants.ddgiProbeOffsetSRVIndex = 0;
    m_FrameConstants.ddgiGridMinX = 0.0f;
    m_FrameConstants.ddgiGridMinY = 0.0f;
    m_FrameConstants.ddgiGridMinZ = 0.0f;
    m_FrameConstants.ddgiSpacing = 2.0f;
    m_FrameConstants.ddgiDimX = 0;
    m_FrameConstants.ddgiDimY = 0;
    m_FrameConstants.ddgiDimZ = 0;
    m_FrameConstants.ddgiProbesPerRow = 0;
    m_FrameConstants.ddgiNumRaysPerProbe = 0;
    m_FrameConstants.ddgiMaxRaysPerProbe = 0;
    m_FrameConstants.ddgiDebugView = 0;
    m_FrameConstants.ddgiDebugScale = 1.0f;
    // Indirect-only scene view: off by default. Source split defaults to the
    // total (sky + sun), matching the normal fetch.
    m_FrameConstants.giIndirectOnly = 0;
    m_FrameConstants.giIndirectOnlySource = 0;
    m_FrameConstants.giIndirectOnlyAlbedo = 0;
    m_FrameConstants.enableRestirDI = 0;
    m_FrameConstants.restirDIDebugMode = RESTIR_DI_DEBUG_OFF;

    // Load Scene
    if (!m_Scene.LoadScene("Content/Scenes/bistro.scene.json"))
    {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to load scene");
        // Fallback or exit? For now just log
    }

    // Load GLTF model
    std::string modelPath = m_Scene.GetModelPath();
    if (modelPath.empty()) modelPath = "Content/Sponza/Sponza.gltf"; // Default

    if (!m_Model.LoadGLTFModel(&m_Renderer, modelPath))
    {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to load GLTF model");
    }

    // Upload textures to GPU
    m_Model.UploadTextures(m_Renderer.GetDevice(), m_Renderer.GetCommandList(), m_Renderer.GetCommandQueue(), m_Renderer.GetCommandAllocator(), &m_Renderer);

    // Upload buffers to GPU (material, vertices, indices, indirect commands, meshlet streams)
    m_Model.UploadBuffers(&m_Renderer);

    // Build ray tracing acceleration structures
    m_Renderer.BuildAccelerationStructures(&m_Model);

    // Initialize ImGui
    InitializeImGui();

    // Initialize/Upload lights
    if (m_Scene.GetLights().empty())
    {
        // Fallback default light if scene has none
        LightConstants defaultLight = {};
        defaultLight.color = { 1.0f, 0.9f, 0.8f, 1.0f };
        defaultLight.intensity = 1.0f;
        defaultLight.direction = { -1.0f, -1.0f, 1.0f, 0.0f };
        defaultLight.position = { 0.0f, 10.0f, 0.0f, 1.0f };
        m_Scene.GetLights().push_back(defaultLight);
    }
    
    m_Renderer.UpdateLightsBuffer(m_Scene.GetLights());

    // Initialize Rasterizer Indirect GI Resources
    m_Renderer.CreateRasterIndirectGIResources();
    m_Renderer.CreateRasterIndirectGIPipelines();

    // Baked GI probe system : pipelines + runtime bake after
    // the scene is fully loaded (consumed at the start of the first Render).
    m_Renderer.CreateBakedGIPipelines();
    if (m_IndirectGIEnabled && ProbeMethodActive())
        m_PendingGIProbeBake = true; // auto-bake the default probe method

    // DDGI probe system : pipelines + grid setup. The grid fits the loaded model
    // bounds, so the setup runs at the start of the first Render.
    m_Renderer.CreateDDGIPipelines();
    if (m_IndirectGIEnabled && m_IndirectGIMethod == kIndirectMethodDDGI)
        m_PendingDDGISetup = true; // auto-fit the grid when DDGI is the default method

    // Initialize TAA / Temporal Super-Resolution
    // Output is always 1920x1080 (WINDOW_WIDTH x WINDOW_HEIGHT).
    // Internal resolution equals output resolution unless TAA upscaling is active.
    // When TAA is disabled there is no upscaler, so rendering at a lower internal
    // resolution would produce a mismatched depth buffer and incorrect depth tests.
    m_OutputWidth = WINDOW_WIDTH;
    m_OutputHeight = WINDOW_HEIGHT;
    const bool taaDefaultOn = (m_AntiAliasingMode == AA_MODE_TAA);
    m_InternalWidth  = taaDefaultOn ? std::max(320u, std::min((uint32_t)(m_OutputWidth  / m_TaaUpsamplingFactor), m_OutputWidth))  : m_OutputWidth;
    m_InternalHeight = taaDefaultOn ? std::max(180u, std::min((uint32_t)(m_OutputHeight / m_TaaUpsamplingFactor), m_OutputHeight)) : m_OutputHeight;

    // Create all internal-resolution resources (GBuffer, path tracer, NRD, reservoirs, etc.)
    m_Renderer.CreateInternalResolutionResources(m_InternalWidth, m_InternalHeight);
    m_Renderer.CreateTaaResources(m_OutputWidth, m_OutputHeight, m_InternalWidth, m_InternalHeight);
    m_Renderer.CreateTaaPipelines();

    m_LastViewMatrix = m_Camera.GetViewMatrix();
    DirectX::XMStoreFloat4x4(&m_LastViewProj, m_Camera.GetViewMatrix() * m_Camera.GetProjMatrix());
    DirectX::XMStoreFloat4x4(&m_LastViewInverse, m_Camera.GetInvViewMatrix());
    m_LastCameraPos = { m_Camera.GetPosition().x, m_Camera.GetPosition().y, m_Camera.GetPosition().z, 1.0f };

    if (m_McpEnabled)
    {
        if (!m_EngineServer.Start(m_McpPort, &m_EngineQueue))
            std::cerr << "[MCP] server failed to start; camera discovery is unavailable" << std::endl;
    }

    std::cout << "TortureRed application initialized successfully!" << std::endl;
}

void Application::InitializeImGui()
{
    // Create descriptor heap for ImGui
    D3D12_DESCRIPTOR_HEAP_DESC desc = {};
    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    desc.NumDescriptors = 1;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;

    CHECK_HR(m_Renderer.GetDevice()->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&m_ImGuiDescriptorHeap)), "CreateDescriptorHeap for ImGui failed");

    // Setup Dear ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;     // Enable Keyboard Controls
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable Gamepad Controls

    // Setup Dear ImGui style
    ImGui::StyleColorsDark();

    // Setup Platform/Renderer backends
    CHECK_BOOL(ImGui_ImplSDL2_InitForD3D(m_Window), "ImGui_ImplSDL2_InitForD3D failed");
    CHECK_BOOL(ImGui_ImplDX12_Init(m_Renderer.GetDevice(), 2,
        DXGI_FORMAT_R8G8B8A8_UNORM, m_ImGuiDescriptorHeap.Get(),
        m_ImGuiDescriptorHeap->GetCPUDescriptorHandleForHeapStart(),
        m_ImGuiDescriptorHeap->GetGPUDescriptorHandleForHeapStart()), "ImGui_ImplDX12_Init failed");
}

void Application::Shutdown()
{
    m_EngineQueue.BeginShutdown();
    m_EngineServer.Stop();

    // Stop the research scheduler BEFORE the renderer: workers must never
    // hold a command list while the device tears down.
    TaskScheduler::Get().Shutdown();

    // MicroProfileShutdown asserts every GPU log was freed.
    m_Renderer.ReleaseWorkerGpuLogs();

    // Shutdown ImGui
    ImGui_ImplDX12_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();

    // Shutdown microprofile
    MicroProfileShutdown();

    m_Renderer.ClearPick();

    // Shutdown renderer (this will handle GPU cleanup)
    m_Renderer.Shutdown();

    if (m_Window)
    {
        SDL_DestroyWindow(m_Window);
        m_Window = nullptr;
    }

    SDL_Quit();
    std::cout << "Application shutdown complete." << std::endl;
}

void Application::ProcessEvents()
{
    SDL_Event event;
    while (SDL_PollEvent(&event))
    {
        // Pass events to ImGui first
        ImGui_ImplSDL2_ProcessEvent(&event);

        switch (event.type)
        {
        case SDL_QUIT:
            m_IsRunning = false;
            break;

        case SDL_KEYDOWN:
            if (event.key.keysym.sym == SDLK_ESCAPE)
            {
                m_IsRunning = false;
            }
            break;

        case SDL_MOUSEBUTTONDOWN:
            if (event.button.button == SDL_BUTTON_RIGHT)
            {
                m_RightMouseButtonHeld = true;
                m_Camera.SetCameraMode(true);
                SDL_GetMouseState(&m_LastMouseX, &m_LastMouseY);
                SDL_SetRelativeMouseMode(SDL_TRUE); // Capture mouse
            }
            else if (event.button.button == SDL_BUTTON_LEFT)
            {
                if (!ImGui::GetIO().WantCaptureMouse && !m_RightMouseButtonHeld)
                {
                    const bool shiftHeld = (SDL_GetModState() & KMOD_SHIFT) != 0;
                    if (shiftHeld)
                    {
                        const bool pathTracer = m_UsePathTracer && m_Renderer.IsRayTracingSupported();
                        if (!pathTracer)
                        {
                            m_PickPending = true;
                            m_PickClickX = event.button.x;
                            m_PickClickY = event.button.y;
                        }
                    }
                    else
                    {
                        m_FrameConstants.mouseSelectedPixelX = (uint32_t)event.button.x;
                        m_FrameConstants.mouseSelectedPixelY = (uint32_t)event.button.y;
                        m_PathVizJustClicked = true;
                    }
                }
            }
            break;

        case SDL_MOUSEBUTTONUP:
            if (event.button.button == SDL_BUTTON_RIGHT)
            {
                m_RightMouseButtonHeld = false;
                m_Camera.SetCameraMode(false);
                SDL_SetRelativeMouseMode(SDL_FALSE); // Release mouse
            }
            break;

        case SDL_MOUSEMOTION:
            if (m_RightMouseButtonHeld)
            {
                int mouseX, mouseY;
                SDL_GetRelativeMouseState(&mouseX, &mouseY);
                m_Camera.ProcessMouseMovement(static_cast<float>(mouseX), static_cast<float>(mouseY));

                // Keep mouse cursor centered to prevent hitting screen edges
                SDL_WarpMouseInWindow(m_Window, WINDOW_WIDTH / 2, WINDOW_HEIGHT / 2);
            }
            break;

        case SDL_MOUSEWHEEL:
            m_Camera.ProcessMouseWheel(static_cast<float>(event.wheel.y));
            break;

        default:
            break;
        }
    }

    // Handle continuous keyboard input for camera movement (always available)
    const Uint8* keyboardState = SDL_GetKeyboardState(nullptr);
    m_Camera.ProcessKeyboard(
        keyboardState[SDL_SCANCODE_W],
        keyboardState[SDL_SCANCODE_S],
        keyboardState[SDL_SCANCODE_A],
        keyboardState[SDL_SCANCODE_D]
    );
}

namespace {

BakedGI::ProbeRegionQuery MakeProbeRegionQuery(const Camera& camera, float radius, bool useFrustum, float spacing)
{
    BakedGI::ProbeRegionQuery region = {};
    region.center = camera.GetPosition();
    region.radius = radius;
    region.useFrustum = useFrustum;
    DirectX::XMStoreFloat4x4(&region.view, camera.GetViewMatrix());
    DirectX::XMFLOAT4X4 activeProj;
    DirectX::XMStoreFloat4x4(&activeProj, camera.GetProjMatrix());
    region.tanHalfFovX = (activeProj._11 != 0.0f) ? (1.0f / activeProj._11) : 0.0f;
    region.tanHalfFovY = (activeProj._22 != 0.0f) ? (1.0f / activeProj._22) : 0.0f;
    region.nearZ = activeProj._43;
    region.frustumMargin = BakedGI::kActiveFrustumMarginSpacings * spacing;
    return region;
}

} // namespace

BakedGI::ProbeRegionQuery Application::MakeCameraProbeRegionQuery(float radius, bool useFrustum) const
{
    return MakeProbeRegionQuery(m_Camera, radius, useFrustum, m_Renderer.GetBakedGI().GetSpacing());
}

void Application::Update(float deltaTime)
{
    // Remote commands run on the main thread before camera integration, so a
    // get_camera read observes a consistent pose for this frame.
    if (m_EngineServer.IsRunning())
    {
        m_EngineQueue.Drain([this](const EngineJson::Request& request) {
            return HandleEngineCommand(*this, request);
        }, 8, 2);
    }

    // Resolve a queued Shift+click against the frame that is still on screen.
    // This runs before camera integration and FrameConstants rebuild, so the
    // live constants, G-buffer, and internal size still belong to that frame.
    if (m_PickPending)
    {
        m_PickPending = false;
        m_LastPickMissed = false;
        const bool pathTracer = m_UsePathTracer && m_Renderer.IsRayTracingSupported();
        if (!pathTracer && m_HasDisplayedFrame && m_InternalWidth > 0 && m_InternalHeight > 0)
        {
            int windowW = WINDOW_WIDTH;
            int windowH = WINDOW_HEIGHT;
            if (m_Window)
                SDL_GetWindowSize(m_Window, &windowW, &windowH);
            windowW = std::max(windowW, 1);
            windowH = std::max(windowH, 1);

            const float u = ((float)m_PickClickX + 0.5f) / (float)windowW;
            const float v = ((float)m_PickClickY + 0.5f) / (float)windowH;
            const uint32_t pixelX = std::min(
                (uint32_t)std::max(u * (float)m_InternalWidth, 0.0f),
                m_InternalWidth - 1u);
            const uint32_t pixelY = std::min(
                (uint32_t)std::max(v * (float)m_InternalHeight, 0.0f),
                m_InternalHeight - 1u);

            if (!m_Renderer.ResolvePick(m_FrameConstants, pixelX, pixelY))
            {
                std::cerr << "[Picking] Resolve failed" << std::endl;
            }
            else if (!m_Renderer.HasPickedSurface())
            {
                m_LastPickMissed = true;
            }
        }
    }

    // Update camera (handles W, S, A, D movement)
    m_Camera.Update(deltaTime);

    // Update model animation
    m_Model.UpdateAnimation(deltaTime);

    // Check for changed shader files and hot-reload affected PSOs
    m_Renderer.CheckAndReloadShaders();

    // Compute view-projection matrix
    DirectX::XMMATRIX view = m_Camera.GetViewMatrix();
    DirectX::XMMATRIX proj = m_Camera.GetProjMatrix();

    // Compute TAA jitter for this frame (only in TAA mode)
    const bool taaActive = (m_AntiAliasingMode == AA_MODE_TAA);
    if (taaActive)
    {
        // Use a dedicated monotonically-increasing counter for the jitter sequence.
        // frameIndex is reset to 0 every frame in TAA mode (to prevent PT accumulation),
        // so it can't be used for jitter — it would freeze the Halton sequence.
        m_TaaFrameCounter++;
        uint32_t N = (uint32_t)std::max(8.0f, std::ceil(m_TaaUpsamplingFactor * m_TaaUpsamplingFactor));
        uint32_t jitterIdx = m_TaaFrameCounter % N;

        // Halton base-2
        float haltonX = 0.0f;
        {
            float f = 0.5f;
            uint32_t i = jitterIdx + 1;
            while (i > 0) { haltonX += f * (i % 2); i /= 2; f *= 0.5f; }
        }
        // Halton base-3
        float haltonY = 0.0f;
        {
            float f = 1.0f / 3.0f;
            uint32_t i = jitterIdx + 1;
            while (i > 0) { haltonY += f * (i % 3); i /= 3; f /= 3.0f; }
        }

        // Center around 0: range [-0.5, 0.5] in pixel units of internal resolution
        m_FrameConstants.taaJitter = { haltonX - 0.5f, haltonY - 0.5f };
    }
    else
    {
        m_FrameConstants.taaJitter = { 0.0f, 0.0f };
    }

    // Apply TAA jitter to projection matrix (only in TAA mode)
    DirectX::XMMATRIX jitteredProj = proj;
    if (taaActive)
    {
        // Offset in clip space: (2 * jitter.x / internalWidth, -2 * jitter.y / internalHeight).
        // Reverse-Z matrix layout: _31 = _32 = 0 (no z→x or z→y coupling), so adding
        // jitter to these elements shifts x'/y' by jitter*z_view, producing the correct
        // sub-pixel offset after perspective divide (same approach as standard-Z).
        float jitterX = 2.0f * m_FrameConstants.taaJitter.x / (float)m_InternalWidth;
        float jitterY = -2.0f * m_FrameConstants.taaJitter.y / (float)m_InternalHeight;
        DirectX::XMFLOAT4X4 projF;
        DirectX::XMStoreFloat4x4(&projF, proj);
        projF._31 += jitterX;
        projF._32 += jitterY;
        jitteredProj = DirectX::XMLoadFloat4x4(&projF);
    }

    m_ViewProj = view * jitteredProj;

    // Reset frame index if camera moved or rotated (checked against previous frame's view matrix)
    bool cameraMoved = false;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float diff = m_LastViewMatrix.r[i].m128_f32[j] - view.r[i].m128_f32[j];
            if (diff > 1e-4f || diff < -1e-4f) {
                cameraMoved = true;
                break;
            }
        }
    }

    // Frame index reset logic driven by anti-aliasing mode:
    //  - No AA:         Reset every frame (single sample, no accumulation)
    //  - Accumulation:  Reset only on camera movement (progressive convergence)
    //  - TAA:           Reset every frame (TAA handles temporal accumulation;
    //                   letting the path tracer also accumulate conflicts with jitter)
    //
    // In TAA mode, frameIndex is forced to 0 so the path tracer outputs a fresh
    // single sample each frame (no progressive accumulation). However, the RNG
    // seed must still vary per frame so TAA sees different noise to converge.
    // We use taaFrameCounter for that — see PathTracer.hlsl.
    if (m_AntiAliasingMode == AA_MODE_NONE && m_UsePathTracer) {
        m_FrameConstants.frameIndex = 0;
    }
    else if (m_AntiAliasingMode == AA_MODE_ACCUMULATION && cameraMoved && m_UsePathTracer) {
        m_FrameConstants.frameIndex = 0;
    }
    else if (m_AntiAliasingMode == AA_MODE_TAA && m_UsePathTracer) {
        m_FrameConstants.frameIndex = 0;
    }

    // Handle TAA history reset (mode/factor changed)
    if (m_TaaResetHistory)
    {
        m_FrameConstants.frameIndex = 0;
        m_TaaResetHistory = false;
    }

    // Save view matrix for next frame's comparison
    m_LastViewMatrix = view;

    // Update Frame Constants
    m_FrameConstants.viewProjPrevious = m_LastViewProj;
    m_FrameConstants.viewInversePrevious = m_LastViewInverse;
    m_FrameConstants.prevCameraPosition = m_LastCameraPos;

    DirectX::XMStoreFloat4x4(&m_FrameConstants.viewProj, m_ViewProj);
    DirectX::XMStoreFloat4x4(&m_FrameConstants.viewInverse, m_Camera.GetInvViewMatrix());
    DirectX::XMStoreFloat4x4(&m_FrameConstants.projectionInverse, DirectX::XMMatrixInverse(nullptr, jitteredProj));
    DirectX::XMStoreFloat4x4(&m_FrameConstants.projectionInverseUnjittered, DirectX::XMMatrixInverse(nullptr, proj));
    m_FrameConstants.cameraPosition = { m_Camera.GetPosition().x, m_Camera.GetPosition().y, m_Camera.GetPosition().z, 1.0f };

    // Store the *unjittered* viewProj as the previous-frame matrix for motion vectors.
    // Motion vectors should encode pure camera motion, not jitter differences.
    // The TAA resolve pass handles jitter compensation separately via its unjitter logic.
    DirectX::XMMATRIX unjitteredViewProj = view * proj;
    DirectX::XMStoreFloat4x4(&m_FrameConstants.viewProjUnjittered, unjitteredViewProj); // post-composite debug overlays
    DirectX::XMFLOAT4X4 unjitteredVP;
    DirectX::XMStoreFloat4x4(&unjitteredVP, unjitteredViewProj);
    m_LastViewProj = unjitteredVP;
    m_LastViewInverse = m_FrameConstants.viewInverse;
    m_LastCameraPos = m_FrameConstants.cameraPosition;

    // Increment frame index only if not reset
    m_FrameConstants.frameIndex++;

    const auto& gbuffer = m_Renderer.GetGBuffer();
    m_FrameConstants.albedoIndex = gbuffer.albedo.srvIndex;
    m_FrameConstants.normalIndex = gbuffer.normal.srvIndex;
    m_FrameConstants.materialIndex = gbuffer.material.srvIndex;
    m_FrameConstants.depthIndex = gbuffer.depth.srvIndex;
    // The BakedGI debug overlay's SRV (the composite pass reads it through
    // this index). Valid from the first CreateInternalResolutionResources on.
    m_FrameConstants.bakedGIDebugOverlaySRVIndex =
        (uint32_t)m_Renderer.GetProbeDebugOverlaySRVIndex();
    m_FrameConstants.exposure = m_Exposure;
    m_FrameConstants.numLights = (uint32_t)m_Scene.GetLights().size();
    m_FrameConstants.lightLUTBufferIndex = m_Renderer.GetLightLUTDescriptorIndex();
    m_FrameConstants.screenWidth = m_InternalWidth;
    m_FrameConstants.screenHeight = m_InternalHeight;

    // TAA / Temporal Super-Resolution
    m_FrameConstants.taaEnabled = taaActive ? 1u : 0u;
    m_FrameConstants.internalWidth = m_InternalWidth;
    m_FrameConstants.internalHeight = m_InternalHeight;
    m_FrameConstants.taaUpsamplingFactor = m_TaaUpsamplingFactor;
    m_FrameConstants.outputWidth = m_OutputWidth;
    m_FrameConstants.outputHeight = m_OutputHeight;
    m_FrameConstants.taaHistoryIndex = 0; // Will be set by renderer
    m_FrameConstants.taaFrameCounter = m_TaaFrameCounter;

    // Sky system : bindless indices for cubemap + SH9 buffer.
    m_FrameConstants.skyCubemapIndex  = m_Renderer.GetSkyCubemapSRVIndex();
    m_FrameConstants.skySH9BufferIndex = m_Renderer.GetSkySH9BufferSRVIndex();
    m_FrameConstants.skyMatrixUAVIdx = m_Renderer.GetSkyMatrixUAVIndex();
    m_FrameConstants.skyTurbidity     = 3.0f;
    m_FrameConstants.skyGroundAlbedo  = 0.3f;

    // Baked GI probe system state.
    {
        BakedGI& gi = m_Renderer.GetBakedGI();
        m_FrameConstants.bakedGIValid             = gi.IsValid() ? 1u : 0u;
        m_FrameConstants.bakedGIProbeSRVIndex      = gi.IsValid() ? gi.GetLitSRVIndex() : 0u;
        m_FrameConstants.bakedGIProbeMetaSRVIndex  = gi.IsValid() ? gi.GetMetaSRVIndex() : 0u;
        m_FrameConstants.bakedGIProbeSkySRVIndex   = gi.IsValid() ? gi.GetLitSkySRVIndex() : 0u;
        m_FrameConstants.bakedGIProbeSunSRVIndex   = gi.IsValid() ? gi.GetLitSunSRVIndex() : 0u;
        m_FrameConstants.bakedGIProbeVisSRVIndex   = gi.IsValid() ? gi.GetVisibilitySRVIndex() : 0u;
        m_FrameConstants.bakedGIProbeOffsetSRVIndex = gi.IsValid()
            ? gi.GetProbeOffsetSRVIndex() : BakedGI::kProbeOffsetNoSRV;
        if (m_BakedGIDebugView == 12 && gi.IsValid())
        {
            gi.SelectProbesInRegion(MakeCameraProbeRegionQuery(
                m_BakedGIActiveRadius, m_BakedGIActiveFrustum));
            m_FrameConstants.bakedGIActiveProbeSRVIndex = gi.GetActiveProbeSRVIndex();
            m_FrameConstants.bakedGIActiveProbeCount = gi.GetActiveProbeCount();
            m_FrameConstants.bakedGIIrradianceGapRatio = m_BakedGIIrradianceGapRatio;
        }
        else
        {
            m_FrameConstants.bakedGIActiveProbeSRVIndex = BakedGI::kActiveProbeNoSRV;
            m_FrameConstants.bakedGIActiveProbeCount = 0;
        }
        if (m_BakedGIDebugView == 1 && m_ProbeIndexLabels && gi.IsValid())
            gi.CollectProbeIndexLabels(m_Camera.GetPosition(), m_BakedGIActiveRadius);
        else
            gi.ClearProbeIndexLabels();
        // Photon map (view 10). Published from the RESIDENT map's getters, the
        // same contract as the ray-debug fields: a label or a dot cannot
        // describe a state the deposits do not come from. No map publishes the
        // sentinel, and the view early-outs on it. The index-list getter is
        // its own authority: it publishes the sentinel until the readout
        // builds a list for the resident generation, so a list can never
        // describe a deposit buffer it was not built from.
        m_FrameConstants.bakedGIPhotonSRVIndex  = gi.HasPhotonMap() ? gi.GetPhotonSRVIndex() : BakedGI::kPhotonNoSRV;
        m_FrameConstants.bakedGIPhotonIdxSRVIndex = gi.GetPhotonIdxSRVIndex();
        m_FrameConstants.bakedGIPhotonCount     = gi.HasPhotonMap() ? gi.GetPhotonTotal() : 0u;
        m_FrameConstants.bakedGIPhotonSunState  = gi.HasPhotonMap() ? gi.GetPhotonSunState() : 0u;
        m_FrameConstants.bakedGIPhotonFluxScale = gi.HasPhotonMap() ? gi.GetPhotonFluxScale() : 1.0f;
        // Fetch-side sky ambient (option A), always on. The getters
        // self-sentinel: no bin data publishes kSkyVisBinsNoSRV, no sky bake
        // yet publishes the matrix sentinel — and the fetch gates on the two
        // sentinels alone, so it never reads a stale or absent buffer.
        m_FrameConstants.bakedGIVisBinsSRVIndex       = gi.GetSkyVisBinsSRVIndex();
        m_FrameConstants.bakedGIAmbientMatrixSRVIndex = m_Renderer.GetSkyMatrixSRVIndex();
        // FILLED runtime eligibility is retired with the dilation feature: no
        // bake stage sets the FILLED meta bit any more, so the flag is inert.
        // The FIELD stays: FrameConstants is append-only by house discipline.
        m_FrameConstants.bakedGIUseFilled          = 0u;
        m_FrameConstants.bakedGIDebugView          = (uint32_t)m_BakedGIDebugView;
        m_FrameConstants.bakedGIDebugScale         = m_BakedGIDebugScale;
        m_FrameConstants.bakedGIMomentsChannel     = (uint32_t)m_BakedGIMomentsChannel;
        FillEfbBallConstants();
        // Ray Fan (view 7) constants. The pending dump runs later, in
        // Application::Render, so the dump-derived values here (SRV index, probe,
        // validity) belong to the PREVIOUS dump. Application::Render calls the
        // same fill again right after the dump, so the frame that binds the
        // constants for the fan carries the new buffer, probe and verdict.
        FillRayDebugConstants();
        // The sun fold for THIS frame: the Ray Fan's direction and the Sun
        // Directions view's 16 weights. Refilled every frame because the sun
        // moves; a dump does not change it, so Render does not call it again.
        FillSunFoldConstants();
        m_FrameConstants.bakedGIVisCheck           = m_BakedGIVisCheck ? 1u : 0u;
        // Indirect-only view state. Lives here because the BakedGI block always
        // runs, whatever indirect method is selected, and the view covers DDGI
        // too — only the sun/sky split is baked-probe specific.
        m_FrameConstants.giIndirectOnly            = m_GIIndirectOnly ? 1u : 0u;
        m_FrameConstants.giIndirectOnlySource      = (uint32_t)m_GIIndirectOnlySource;
        m_FrameConstants.giIndirectOnlyAlbedo      = (uint32_t)m_GIIndirectOnlyAlbedo;
        const DirectX::XMFLOAT3 gmin = gi.GetGridMin();
        m_FrameConstants.bakedGIGridMinX = gmin.x;
        m_FrameConstants.bakedGIGridMinY = gmin.y;
        m_FrameConstants.bakedGIGridMinZ = gmin.z;
        m_FrameConstants.bakedGISpacing  = gi.GetSpacing();
        m_FrameConstants.bakedGIDimX = gi.GetDimX();
        m_FrameConstants.bakedGIDimY = gi.GetDimY();
        m_FrameConstants.bakedGIDimZ = gi.GetDimZ();
        if (m_FrameConstants.bakedGIMode != 0)
            m_FrameConstants.enableRestirGI = 0; // exclusive modes
    }

    // DDGI probe system state. The getters and RecordDDGIFrame both derive the
    // atlas parity from the same serial, so the indices published here always
    // match the pair that the next DDGI record writes.
    {
        DDGI& ddgi = m_Renderer.GetDDGI();
        m_FrameConstants.ddgiValid                = ddgi.IsValid() ? 1u : 0u;
        m_FrameConstants.ddgiIrradianceSRVIndex    = ddgi.IsValid() ? ddgi.GetIrradianceSRVIndex() : 0u;
        m_FrameConstants.ddgiDepthSRVIndex         = ddgi.IsValid() ? ddgi.GetDepthSRVIndex() : 0u;
        m_FrameConstants.ddgiProbeStateSRVIndex    = ddgi.IsValid() ? ddgi.GetProbeStateSRVIndex() : 0u;
        m_FrameConstants.ddgiProbeOffsetSRVIndex   = ddgi.IsValid() ? ddgi.GetProbeOffsetSRVIndex() : 0u;
        m_FrameConstants.ddgiDebugView             = (uint32_t)m_DDGIDebugView;
        m_FrameConstants.ddgiDebugScale            = m_DDGIDebugScale;
        const DirectX::XMFLOAT3 gmin = ddgi.GetGridMin();
        m_FrameConstants.ddgiGridMinX = gmin.x;
        m_FrameConstants.ddgiGridMinY = gmin.y;
        m_FrameConstants.ddgiGridMinZ = gmin.z;
        m_FrameConstants.ddgiSpacing        = ddgi.GetSpacing();
        m_FrameConstants.ddgiDimX           = ddgi.GetDimX();
        m_FrameConstants.ddgiDimY           = ddgi.GetDimY();
        m_FrameConstants.ddgiDimZ           = ddgi.GetDimZ();
        m_FrameConstants.ddgiProbesPerRow   = ddgi.GetProbesPerRow();
        m_FrameConstants.ddgiNumRaysPerProbe = DDGI::kRaysPerProbe;
        m_FrameConstants.ddgiMaxRaysPerProbe = DDGI::kRaysPerProbe;
        if (m_FrameConstants.ddgiMode != 0)
        {
            // Exclusive modes: DDGI replaces the other two indirect sources.
            m_FrameConstants.bakedGIMode   = 0;
            m_FrameConstants.enableRestirGI = 0;
        }
    }

    // Update Light in scene and then sync
    if (!m_Scene.GetLights().empty())
    {
        LightConstants& sun = m_Scene.GetLights()[0];
        
        DirectX::XMVECTOR lightDir = DirectX::XMLoadFloat4(&sun.direction);
        DirectX::XMVECTOR lightPos = DirectX::XMVectorScale(lightDir, -20.0f); // Position light back along direction
        DirectX::XMMATRIX lightView = DirectX::XMMatrixLookToRH(lightPos, lightDir, DirectX::XMVectorSet(0, 1, 0, 0));
        DirectX::XMMATRIX lightProj = DirectX::XMMatrixOrthographicRH(40.0f, 40.0f, 0.1f, 100.0f);
        DirectX::XMMATRIX lightViewProj = lightView * lightProj;
        DirectX::XMStoreFloat4x4(&sun.viewProj, lightViewProj);
    }

    m_Renderer.UpdateLightsBuffer(m_Scene.GetLights());

    // Path visualization: enable for exactly one frame after left-click
    m_FrameConstants.pathVizEnabled = m_PathVizJustClicked ? 1u : 0u;
    if (m_PathVizJustClicked)
    {
        m_PathVizEverCaptured = true;
        m_PathVizJustClicked = false;
    }

    m_Renderer.UpdateFrameCB(m_FrameConstants);

    // Freeze culling: refresh the snapshot only while unfrozen, so the toggle
    // always freezes the view at the moment it is enabled. While frozen the
    // snapshot stays stale and the cull dispatches bind it instead of m_FrameCB.
    if (!m_FreezeCulling)
    {
        m_CullFrameConstants = m_FrameConstants;
    }
    m_Renderer.UpdateCullFrameCB(m_CullFrameConstants);

    // Occluded-rect recording toggle — read by the cull dispatches this frame.
    // Recording also runs when only the depth labels need the records.
    m_Renderer.SetOccludedRectDebug(m_OccludedRectDebug || (m_DebugScreenText && m_DebugDepthLabels));
}

// Fills the dump-derived ray-debug FrameConstants (SRV index, probe, channel,
// length cap, validity verdict) from the live BakedGI getters. One helper, two
// call sites (Update and, again, Render right after the dump), so the two fills
// cannot drift.
//
// The SRV index, the probe, the record group and the delta source come from the
// DUMP, not from the UI fields. The dump clamps its index into the grid and stores
// it, so the fan and the text describe one probe even when the UI field changed
// after a dump. The source is dump state for the same reason: a changed selection
// applies to the NEXT dump, and until then the labels keep naming the source the
// resident bytes came from.
//
// The sky BIN is the one exception, and it is not a hole in the rule above. A SKY
// dump records ALL kDirections bins, so the bin names records that are already in
// the buffer. It is display state, and the panel's Sky Bin control moves it with
// no dump. The group and the cyan marker both follow it, so the picture and the
// labels name one bin.
//
// 0xFFFFFFFF is the "no ray-debug buffer" sentinel. 0 is a legal descriptor
// index, so it cannot mean "none": the fan shader early-outs on the sentinel.
void Application::FillRayDebugConstants()
{
    BakedGI& gi = m_Renderer.GetBakedGI();
    const bool hasRayDebugBuffer = gi.HasRayDebugBuffer();
    m_FrameConstants.bakedGIRayDebugSRVIndex = hasRayDebugBuffer ? gi.GetRayDebugSRVIndex() : 0xFFFFFFFFu;
    // Ray Fan and Cage Trace read the dumped probe, so the picture matches the
    // records. Classify Rays (view 13) retraces live and follows the UI field,
    // dump or no dump.
    if (m_BakedGIDebugView == 13)
    {
        uint32_t probe = (uint32_t)std::max(0, m_RayDebugProbeIndex);
        const uint32_t count = gi.GetProbeCount();
        if (count > 0u && probe >= count)
            probe = count - 1u;
        m_FrameConstants.bakedGIRayDebugProbe = probe;
    }
    else
    {
        m_FrameConstants.bakedGIRayDebugProbe = hasRayDebugBuffer ? gi.GetRayDebugProbe() : 0u;
    }
    m_FrameConstants.bakedGIRayDebugChannel  = (uint32_t)m_BakedGIRayDebugChannel;
    m_FrameConstants.bakedGIRayDebugLength   = m_BakedGIRayDebugLength;
    // Cached by the last dump (BakedGI::GetRayDebugKnownInvalid). True is the
    // no-claim value, so an unknown verdict does not dim the fan.
    m_FrameConstants.bakedGIRayDebugValid    = gi.GetRayDebugKnownInvalid() ? 0u : 1u;
    // Cage Trace ray override. The member's -1 for "shader's own argmax" is
    // published as the sentinel, and anything outside the ray range is treated as
    // "no override" rather than clamped: a clamp would silently trace a DIFFERENT
    // ray than the one the panel names. The shader applies the same test, so the
    // text and the picture agree even if this fill never ran.
    m_FrameConstants.bakedGIRayDebugRay =
        (m_BakedGIRayDebugRay < 0 || (uint32_t)m_BakedGIRayDebugRay >= BakedGI::kDebugGatherRays)
            ? BakedGI::kNoRayPick
            : (uint32_t)m_BakedGIRayDebugRay;
    // The record GROUP the fan, the labels and the Cage Trace read, and the source
    // it came from. kRayDebugNoDir with no dump: the shader's direction guard
    // rejects it, and the DeltaDirections channel then marks no bin.
    //
    // The sky bin field carries the SAME value as the group, because a SKY dump
    // recorded every bin: one value names the group that is read and the cyan bin
    // marker that is drawn, so the marker can not point at a bin the rays do not
    // come from. A SUN dump has no bin, so that field keeps the sentinel.
    const uint32_t displayDir = hasRayDebugBuffer ? gi.GetRayDebugDir() : BakedGI::kRayDebugNoDir;
    m_FrameConstants.bakedGIRayDebugDir     = displayDir;
    m_FrameConstants.bakedGIRayDebugSource  = (uint32_t)gi.GetRayDebugSource();
    m_FrameConstants.bakedGIRayDebugSkyDir  =
        (hasRayDebugBuffer && gi.GetRayDebugSource() == BakedGI::RayDebugSource::Sky)
            ? displayDir : BakedGI::kRayDebugNoDir;
}

// Publishes the two per-bake-term response balls the "Efb Contribution" view
// (bakedGIDebugView == 8) differences — the SELECTED term's and term 1's, the
// no-feedback baseline (see SharedTypes.h) — plus the two transport TABLES and
// the fold direction the view's single-direction mode needs. All of it comes from
// the bake, and every index is BakedGI::kEfbBallNoSRV until one has run, which is
// how the view knows it has nothing to read.
//
// Clamped here as well as at the combo, so a stale member after a
// kBakeIterations change can never index a ball that does not exist.
//
// ONE helper, TWO call sites — Update, and Render right after "Rebuild GI
// Probes". The second is what keeps a fresh bake's indices off the frame the
// bake ran on: Update uploaded the constants BEFORE the bake, so without it the
// view would spend one frame on the sentinel. Same reason, and the same shape,
// as FillRayDebugConstants' post-dump call.
void Application::FillEfbBallConstants()
{
    static_assert(BakedGI::kBakeIterations == 3,
                  "the \"Iteration\" combo has exactly three entries; "
                  "add one when the bake term count changes");

    const BakedGI& gi = m_Renderer.GetBakedGI();
    const int sel = (m_BakedGIEfbIter < 0) ? 0
                  : (m_BakedGIEfbIter >= (int)BakedGI::kBakeIterations
                        ? (int)BakedGI::kBakeIterations - 1 : m_BakedGIEfbIter);
    m_FrameConstants.bakedGIEfbIterSRVIndex = gi.GetEfbBallSRVIndex((uint32_t)sel);
    m_FrameConstants.bakedGIEfbBaseSRVIndex = gi.GetEfbBallSRVIndex(0u);

    // Single-direction mode. The shader's test is "is this a direction index?", so
    // the member's -1 for "All" needs no translation: it publishes as 0xFFFFFFFF
    // and the view falls through to the folded ball. Clamped like the term above,
    // so a stale value can only ever land on a direction that exists.
    if (m_BakedGIEfbDir < -1 || m_BakedGIEfbDir >= (int)BakedGI::kDirections)
        m_BakedGIEfbDir = -1;
    m_FrameConstants.bakedGIEfbTermSelSRVIndex  = gi.GetEfbTermSRVIndex((uint32_t)sel);
    m_FrameConstants.bakedGIEfbTermBaseSRVIndex = gi.GetEfbTermSRVIndex(0u);
    m_FrameConstants.bakedGIEfbDir = (uint32_t)m_BakedGIEfbDir;
}

// Publishes the sun fold for this frame to the debug surfaces:
//   - the 16 direction weights the Ray Fan's DeltaDirections channel ramps, and
//   - the to-sun direction of the current HOUR, for the 17th box that same
//     channel draws (FrameConstants::bakedGISunDir),
// plus the hour state the fold starts at (m_BakedGISunState), for the UI text.
// The record group the Ray Fan and the Cage Trace read is NOT part of the fold: it
// belongs to the dump, and FillRayDebugConstants publishes it.
//
// All of it comes from ONE BakedGI::SunBlendForHour and ONE
// BakedGI::SunDirectionAtHour, so the box colours, the orange marker and the
// Ray Fan label cannot describe different hours.
//
// THE 16 WEIGHTS ARE UNIFORM. The 16 directions are the SKY QUADRATURE, and a
// hemisphere quadrature weights every direction equally, so 1/16 each is the
// truthful value and the channel draws them all at the same brightness. Do not
// invent a ramp here: a non-uniform weight would claim the sun prefers a
// fibonacci bin, and the sun is 17 baked hour states.
void Application::FillSunFoldConstants()
{
    const auto& lights = m_Scene.GetLights();
    const bool haveSun = !lights.empty();

    for (uint32_t j = 0; j < BakedGI::kDirections; ++j)
        m_FrameConstants.bakedGISunWeight[j].x = 1.0f / (float)BakedGI::kDirections;

    // The hour's sun, for the Ray Fan's DeltaDirections channel (debug view 7).
    // The marker does not draw below the horizon: outside [6, 18] the sun term is
    // zero, so presenting a direction there would claim light that is not there.
    const BakedGI::SunHourBlend blend = BakedGI::SunBlendForHour(m_GIHour);
    const DirectX::XMFLOAT3 toSun = BakedGI::SunDirectionAtHour(m_GIHour);
    // Unit length by construction, so no divide and no NaN case to guard.
    if (haveSun && blend.inDaylight)
        m_FrameConstants.bakedGISunDir = { toSun.x, toSun.y, toSun.z, 1.0f };
    else
        m_FrameConstants.bakedGISunDir = { 0.0f, 0.0f, 0.0f, 0.0f };

    m_BakedGISunState = (int)blend.i0;
    // bakedGIRayDebugDir is NOT set here any more. It is the record group the last
    // dump wrote, which is dump state: FillRayDebugConstants owns it, and a sun
    // move must not point the fan at a group the records were never traced into.
}

void Application::Render()
{
    // --- The sun is the hour: ONE writer for the directional light ---
    //
    // Everything downstream reads the light's direction: the Hosek-Wilkie sky
    // bake, the runtime-exact direct sun, the shadow map, the path tracer and
    // DDGI. Writing it here, before any pass records, is what keeps the GI sun (a
    // blend of two baked hour states) and the direct sun pointing the same way.
    // Two authors would give a lit surface two shadows in two directions.
    //
    // Only the first light is treated as the sun, which is the same assumption
    // every other sun reader in this file already makes.
    if (!m_Scene.GetLights().empty() && m_Scene.GetLights()[0].direction.w < 0.5f)
    {
        LightConstants& sun = m_Scene.GetLights()[0];
        const DirectX::XMFLOAT3 toSun = BakedGI::SunDirectionAtHour(m_GIHour);
        const DirectX::XMFLOAT4 want = { -toSun.x, -toSun.y, -toSun.z, 0.0f };
        // A change restarts the path tracer, exactly as the old direction drag
        // did. The compare is on the stored direction, so this needs no extra
        // member and cannot miss an externally authored change either.
        if (std::fabs(sun.direction.x - want.x) > 1e-6f ||
            std::fabs(sun.direction.y - want.y) > 1e-6f ||
            std::fabs(sun.direction.z - want.z) > 1e-6f)
        {
            sun.direction = want;
            m_FrameConstants.frameIndex = 0;
        }
    }

    // Sun irradiance is CPU-only and does not touch the cubemap dirty flag.
    // It runs before BeginFrame so Sky, BakedGI, and DDGI can record on
    // separate command lists without one of them waiting on this result.
    // NeedsRebake stays set until the cubemap upload and the SH9 projection
    // are both recorded.
    if (!m_Scene.GetLights().empty())
    {
        LightConstants& sun = m_Scene.GetLights()[0];
        if (m_Renderer.SkyNeedsRebake(sun))
            m_Renderer.ComputeSunIrradiance(sun);

        if (sun.direction.w < 0.5f)
        {
            const DirectX::XMFLOAT3 solarIrradiance = m_Renderer.GetSunIrradiance();
            sun.color     = { solarIrradiance.x, solarIrradiance.y, solarIrradiance.z, 1.0f };
            sun.intensity = 1.0f;
            m_Renderer.UpdateLightsBuffer(m_Scene.GetLights());
        }
    }

    // Baked GI probe bake — runs on a synced command list of
    // its own before the frame starts recording. Triggered by the scene-load
    // auto-bake or the "Rebuild GI Probes" button.
    if (m_PendingGIProbeBake)
    {
        m_PendingGIProbeBake = false;
        // The sun states are baked for every hour, so the bake needs no direction
        // from the UI: each state's direction comes from
        // BakedGI::SunDirectionAtHourCPU and the RNG seed from the state index.
        const bool baked = m_Renderer.BakeGIProbes(&m_Model, m_BakedGISpacing, m_PendingGIProbeOffsetMode);
        m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::LoadFromDisk;
        // Trigger 2: a completed bake rewrote the tables, so the resident lit
        // table describes the previous one. Fold again on the next opportunity.
        // A failed bake leaves the tables alone, and the fold gate already checks
        // bakedGIValid, so this cannot fold unbacked data.
        if (baked)
        {
            m_ProbeFoldWanted = true;
            m_ProbeFoldHour   = -1.0f; // no hour has been folded against these tables
            m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
        }
        // The bake replaced the per-term capture, so the SRV indices the "Efb
        // Contribution" view reads changed. Update published the PRE-bake ones,
        // and Render uploads the constants again after these pending blocks, so
        // refresh them here or that upload would carry the sentinel for one frame.
        FillEfbBallConstants();
    }

    // Rebake one probe. Same synced-list pattern as the full bake, and it
    // runs after a pending full bake so a same-frame rebuild finishes first.
    // Every other probe is left unchanged.
    if (m_PendingPartialGIBake)
    {
        m_PendingPartialGIBake = false;
        BakedGI& gi = m_Renderer.GetBakedGI();
        if (gi.IsValid())
        {
            const uint32_t probeIndex = (uint32_t)std::max(0, m_RebakeProbeIndex);
            if (probeIndex >= gi.GetProbeCount())
            {
                std::cout << "[BakedGI] Partial bake skipped: probe " << probeIndex
                          << " is outside the grid" << std::endl;
            }
            else if (m_Renderer.RebakeSingleGIProbe(&m_Model, probeIndex))
            {
                // Trigger: one probe's tables moved. Keep the folded hour so
                // the fold stays partial unless the hour also moved.
                m_ProbeFoldWanted = true;
                m_ProbeFoldSingleIndex = probeIndex;
            }
        }
    }

    // Photon-map emit — same synced-list pattern, debug only. The transport
    // bake reads nothing from the photon grid: the map exists for the Photon
    // Map view. Runs after the probe bake block so a pending re-bake and a
    // pending emit in the same frame bake the NEW grid, not the old one.
    if (m_PendingPhotonBake)
    {
        m_PendingPhotonBake = false;
        m_Renderer.PhotonBakeGI(&m_Model, (uint32_t)std::max(0, m_PhotonSunState),
                                (uint32_t)std::max(16, m_PhotonRays));
        // The emit replaced the buffers, and Update's constants block (which
        // ran before this one) carries the PREVIOUS map's SRV index. Refresh
        // from the getters here, or this frame's upload would carry it for one
        // frame — the same reason the probe-bake block refreshes the Efb balls.
        // PhotonBakeGI ran LogPhotonStats, so the index-list getter already
        // describes the new generation (or the sentinel, if the readout
        // failed).
        {
            BakedGI& gi = m_Renderer.GetBakedGI();
            m_FrameConstants.bakedGIPhotonSRVIndex  = gi.HasPhotonMap() ? gi.GetPhotonSRVIndex() : BakedGI::kPhotonNoSRV;
            m_FrameConstants.bakedGIPhotonIdxSRVIndex = gi.GetPhotonIdxSRVIndex();
            m_FrameConstants.bakedGIPhotonCount     = gi.HasPhotonMap() ? gi.GetPhotonTotal() : 0u;
            m_FrameConstants.bakedGIPhotonSunState  = gi.HasPhotonMap() ? gi.GetPhotonSunState() : 0u;
            m_FrameConstants.bakedGIPhotonFluxScale = gi.HasPhotonMap() ? gi.GetPhotonFluxScale() : 1.0f;
        }
    }

    // DDGI grid setup — same pattern: a synced command list of its own before
    // the frame starts recording. Triggered by the scene-load auto-fit or the
    // "Rebuild DDGI Grid" button.
    if (m_PendingDDGISetup)
    {
        m_PendingDDGISetup = false;
        m_Renderer.SetupDDGI(&m_Model, m_DDGISpacing);
    }

    // Ray-debug dump — same synced-list pattern, debug only. Runs after the
    // bake so it reads a complete table. Logs one DC line per dumped record
    // and the self-check verdict.
    if (m_PendingRayDebug)
    {
        m_PendingRayDebug = false;
        // The SAME state the fold is interpolating, so the dump describes the
        // record the frame actually reads. A different state replays a different
        // bake and the self-check reports MISMATCH — a true report. The GI sun
        // comes from the hour, so the light's live direction never enters the
        // dump: the replay traces the state's own baked direction.
        //
        // The source comes from the UI selection, which is the ONLY way it enters the
        // dump. The sky bin is the bin ON DISPLAY: a SKY dump records every bin, so
        // this only decides which one stays on screen when the dump finishes. The Ray
        // Fan's Sky Bin browser keeps it up to date, so a re-dump does not move the
        // displayed bin.
        const BakedGI::RayDebugSource source =
            (m_BakedGIRayDebugSource == (int)BakedGI::RayDebugSource::Sky)
                ? BakedGI::RayDebugSource::Sky
                : BakedGI::RayDebugSource::Sun;
        const uint32_t skyDirection =
            (m_BakedGIRayDebugSkyDir < 0) ? 0u : (uint32_t)m_BakedGIRayDebugSkyDir;
        m_Renderer.RayDebugBakedGI(&m_Model, (uint32_t)std::max(0, m_RayDebugProbeIndex),
                                   source, skyDirection,
                                   (uint32_t)m_BakedGISunState);
        // The dump replaced the ray-debug buffer and cached a new verdict. Fill
        // the dump-derived constants again so the fan reads the new buffer, probe
        // and verdict on THIS frame. Without this the fan would read the pre-dump
        // SRV index, whose first value is 0 — a descriptor that is not the
        // ray-debug buffer.
        FillRayDebugConstants();
    }

    // Begin frame rendering
    // ---- Phase 0 (multithreaded-rendering research): the frame-recording
    // measurement. t0..t1 is the whole recording block (allocator reset through
    // the last overlay record); t0..t2 adds execute + present + the GPU wait.
    // Printed every 60 frames — the number decides whether parallel recording
    // is a real optimization at the current scene scale or pure education.
    const auto mtT0 = std::chrono::high_resolution_clock::now();

    m_Renderer.BeginFrame();
    m_Renderer.UploadBakedGIProbeOffsets();
    m_Renderer.UploadBakedGIActiveProbes();
    m_Renderer.UploadBakedGIProbeIndexLabels();

    MICROPROFILE_SCOPEI("Render", "FrameCpu", MP_RED);
    MICROPROFILE_SCOPEGPUI("FrameGpu", MP_RED);

    // Apply deferred resolution change (must happen after BeginFrame but before any rendering)
    if (m_PendingResolutionChange)
    {
        m_PendingResolutionChange = false;
        m_InternalWidth = m_PendingInternalWidth;
        m_InternalHeight = m_PendingInternalHeight;
        m_Renderer.CreateInternalResolutionResources(m_InternalWidth, m_InternalHeight);
        m_Renderer.CreateTaaResources(m_OutputWidth, m_OutputHeight, m_InternalWidth, m_InternalHeight);

        // Update frame constants with new internal resolution
        m_FrameConstants.screenWidth = m_InternalWidth;
        m_FrameConstants.screenHeight = m_InternalHeight;
        m_FrameConstants.internalWidth = m_InternalWidth;
        m_FrameConstants.internalHeight = m_InternalHeight;
        m_Renderer.UpdateFrameCB(m_FrameConstants);
    }

    auto cmdList = m_Renderer.GetCommandList();
    auto& gbuffer = m_Renderer.GetGBuffer();
    const bool usePathTracingFrame = m_UsePathTracer && m_Renderer.IsRayTracingSupported();

    // Reset viewport and scissor for main pass (internal resolution for rendering)
    D3D12_VIEWPORT viewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(m_InternalWidth), static_cast<float>(m_InternalHeight));
    D3D12_RECT scissorRect = CD3DX12_RECT(0, 0, m_InternalWidth, m_InternalHeight);
    cmdList->RSSetViewports(1, &viewport);
    cmdList->RSSetScissorRects(1, &scissorRect);

    // Set camera viewProj to root param 0
    m_Renderer.UpdateFrameCB(m_FrameConstants);
    cmdList->SetGraphicsRootConstantBufferView(0, m_Renderer.GetFrameGPUAddress());

    // Sky system : bake the Hosek-Wilkie cubemap + project SH9.
    // Must run before any path tracer / GI / lighting pass that reads the sky.
    //
    // MULTITHREADED-RECORDING RESEARCH: Sky and DDGI record on two worker
    // lists at the same time, while the main thread records culling, the
    // G-buffer, and lighting. The BakedGI fold rides the Sky list: it reads
    // the SH9 projection that list just recorded. EndFrame submits Sky, then
    // DDGI, then the main list. Sun irradiance was computed above, before any
    // list was opened, so the two workers only read it.
    //
    // The fold writeback stays on the main thread after the join.
    const bool mtRecording = m_MultithreadedRecording && !usePathTracingFrame
                             && TaskScheduler::Get().IsInitialized();

    // Fold triggers (main thread, UI-owned state — see the comment above).
    if (m_GIHour != m_ProbeFoldHour)
    {
        m_ProbeFoldWanted = true; // trigger 1: the hour moved
        m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
    }
    const bool mtFoldRuns = m_ProbeFoldWanted && m_FrameConstants.bakedGIMode != 0
                            && m_FrameConstants.bakedGIValid != 0
                            && !m_Scene.GetLights().empty();
    const uint32_t mtFoldProbe = m_ProbeFoldSingleIndex;
    m_MTWorkerSubmitted = false;

    if (mtRecording)
    {
        // The chunk's inputs, BY VALUE: the worker must not read Application
        // state that RenderImGui (main thread, later this frame) can touch.
        const bool          haveLights = !m_Scene.GetLights().empty();
        const LightConstants sunCopy   = haveLights ? m_Scene.GetLights()[0] : LightConstants{};
        const FrameConstants frameCopy = m_FrameConstants;
        const float          hour      = m_GIHour;
        Model* const         model     = &m_Model;

        // Logs are allocated here, on the main thread, so each worker reads a
        // published pointer. `used` is the same: EndFrame reads it, and the
        // workers must not write it.
        m_Renderer.EnsureWorkerGpuLogs();

        const bool skySlot = (haveLights && m_Renderer.SkyNeedsRebake(sunCopy)) || mtFoldRuns;
        const bool ddgiSlot = frameCopy.ddgiMode != 0 && frameCopy.ddgiValid != 0 && haveLights;

        if (skySlot)
        {
            m_Renderer.MarkWorkerSlotUsed(Renderer::kWorkerSky);
            MICROPROFILE_SCOPEI("MTRecord", "Sky_Submit", MP_CYAN);
            TaskScheduler::Get().Submit([this, haveLights, sunCopy, frameCopy, hour, mtFoldRuns, mtFoldProbe]()
            {
                MICROPROFILE_SCOPEI("MTRecord", "Sky_Record", MP_CYAN);
                constexpr uint32_t slot = Renderer::kWorkerSky;
                ID3D12GraphicsCommandList* list = m_Renderer.BeginWorkerRecording(slot);
                {
                    MICROPROFILE_SCOPEGPUI_L(m_Renderer.GetWorkerGpuLog(slot), "Worker_Sky", MP_CYAN);
                    GPU_MARKER(list, L"MT Sky + BakedGI Fold");
                    if (haveLights)
                        m_Renderer.ExecuteSkyOn(list, frameCopy, sunCopy);
                    if (mtFoldRuns)
                        m_Renderer.DispatchBakedGIUpdateOn(list, frameCopy, sunCopy, hour, mtFoldProbe);
                }
                m_Renderer.EndWorkerRecording(slot);
            });
        }

        if (ddgiSlot)
        {
            m_Renderer.MarkWorkerSlotUsed(Renderer::kWorkerDDGI);
            MICROPROFILE_SCOPEI("MTRecord", "DDGI_Submit", MP_CYAN);
            TaskScheduler::Get().Submit([this, sunCopy, frameCopy, model]()
            {
                MICROPROFILE_SCOPEI("MTRecord", "DDGI_Record", MP_CYAN);
                constexpr uint32_t slot = Renderer::kWorkerDDGI;
                ID3D12GraphicsCommandList* list = m_Renderer.BeginWorkerRecording(slot);
                {
                    MICROPROFILE_SCOPEGPUI_L(m_Renderer.GetWorkerGpuLog(slot), "Worker_DDGI", MP_ORANGE);
                    GPU_MARKER(list, L"MT DDGI");
                    m_Renderer.RecordDDGIFrameOn(list, model, frameCopy, sunCopy);
                }
                m_Renderer.EndWorkerRecording(slot);
            });
        }

        m_MTWorkerSubmitted = skySlot || ddgiSlot;
    }
    else
    {
    // ---- The single-threaded path, unchanged: the same block records on the
    // main list, in the original order. ----
    {
        MICROPROFILE_SCOPEI("Render", "Sky", MP_CYAN);
        MICROPROFILE_SCOPEGPUI("Sky", MP_CYAN);
        GPU_MARKER(cmdList, L"Sky Bake + SH9 Project");
        if (!m_Scene.GetLights().empty())
            m_Renderer.ExecuteSky(m_FrameConstants, m_Scene.GetLights()[0]);

        // Baked GI — fold the live sun/sky state into the lit probe grid
        // (probe mode only; ReSTIR GI is the exclusive alternative and its
        // dispatch early-outs via enableRestirGI = 0).
        //
        // THE FOLD IS GATED ON ITS INPUTS, not run every frame. Its output is a
        // pure function of four things, and it is only stale when one of them
        // moves:
        //   1. the hour, which sets the sun direction and therefore the whole sun
        //      term (two baked records, blended linearly);
        //   2. a completed bake, which rewrites the tables;
        //   3. a change of indirect method;
        //   4. a light parameter, which scales sunE and multiplies coefSun.
        // The sky cubemap is a pure function of the sun, and the sun is a pure
        // function of the hour, so nothing else can move the output. The two sky
        // settings that are NOT derived from the hour — turbidity and ground
        // albedo — are fixed code defaults (Application.cpp:566-567) with no UI
        // control, so they are constant for the life of the process. If either
        // ever gains a control, add it to this list.
        //
        // Cost: a clean frame issues no dispatch, so it reads 0 B of probe data.
        // A fold frame reads 18 records for each probe (16 sky + 2 sun), which is
        // 2880 B, and writes 432 B.
        //
        // Serviced here, after ExecuteSky. Sun irradiance was computed before
        // BeginFrame, so sunE is already current. The cubemap this fold reads
        // is the one ExecuteSky just recorded, which the GPU sees because this
        // is the same command list. Running the fold inside BakeGIProbes
        // instead would read the previous frame's sky.
        if (m_GIHour != m_ProbeFoldHour)
        {
            m_ProbeFoldWanted = true; // trigger 1: the hour moved
            m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
        }

        if (m_ProbeFoldWanted && m_FrameConstants.bakedGIMode != 0
            && m_FrameConstants.bakedGIValid != 0 && !m_Scene.GetLights().empty())
        {
            GPU_MARKER(cmdList, L"BakedGI Update");
            m_Renderer.DispatchBakedGIUpdate(m_FrameConstants, m_Scene.GetLights()[0], m_GIHour,
                                             m_ProbeFoldSingleIndex);
            m_ProbeFoldWanted = false;
            m_ProbeFoldHour   = m_GIHour; // what the resident lit table was folded for
            m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
        }

        // DDGI — trace the probe rays and resolve the two atlases. It runs after
        // the sky bake (a miss samples the cubemap). Sun irradiance was computed
        // before BeginFrame, so the probe rays see the live sun. The deferred
        // pass consumes the atlas later in the frame.
        if (m_FrameConstants.ddgiMode != 0 && m_FrameConstants.ddgiValid != 0
            && !m_Scene.GetLights().empty())
        {
            GPU_MARKER(cmdList, L"DDGI Update");
            m_Renderer.RecordDDGIFrame(&m_Model, m_FrameConstants, m_Scene.GetLights()[0]);
        }
    }
    } // else: the single-threaded recording path (the block above is verbatim)

    // Compute frustum for culling
    DirectX::XMMATRIX proj = m_Camera.GetProjMatrix();
    DirectX::BoundingFrustum frustum(proj, true); 

    // Transform frustum to world space (inverse view matrix)
    DirectX::XMMATRIX invView = m_Camera.GetInvViewMatrix();
    frustum.Transform(frustum, invView);
    if (usePathTracingFrame)
    {
        // Transition G-Buffer to NON_PIXEL_SHADER_RESOURCE for Path Tracer (Compute)
        GraphicsHelper::TransitionResource(m_Renderer.GetCommandList(), gbuffer.albedo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        GraphicsHelper::TransitionResource(m_Renderer.GetCommandList(), gbuffer.normal, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        GraphicsHelper::TransitionResource(m_Renderer.GetCommandList(), gbuffer.material, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        GraphicsHelper::TransitionResource(m_Renderer.GetCommandList(), gbuffer.depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        {
            MICROPROFILE_SCOPEI("Render", "PathTrace", MP_BLUE);
            MICROPROFILE_SCOPEGPUI("PathTrace", MP_BLUE);
            GPU_MARKER(cmdList, L"Path Trace");
            m_Renderer.DispatchRays(&m_Model, m_FrameConstants, m_Scene.GetLights()[0]);
        }

        if (m_AntiAliasingMode == AA_MODE_TAA && m_Renderer.IsTaaEnabled())
        {
            // Generate motion vectors from depth + viewProj matrices
            {
                MICROPROFILE_SCOPEI("Render", "MotionVectors", MP_GREEN);
                MICROPROFILE_SCOPEGPUI("MotionVectors", MP_GREEN);
                GPU_MARKER(cmdList, L"Motion Vectors");
                m_Renderer.GenerateMotionVectors(m_FrameConstants);
            }
            // Run TAA on the HDR path tracer output, then copy TAA output to back buffer
            {
                MICROPROFILE_SCOPEI("Render", "TAA", MP_YELLOW);
                MICROPROFILE_SCOPEGPUI("TAA", MP_YELLOW);
                GPU_MARKER(cmdList, L"TAA");
                m_Renderer.DispatchNaiveTsr(m_FrameConstants, m_Renderer.GetPathTracerHdrOutput());
            }
            {
                MICROPROFILE_SCOPEI("Render", "CopyToBackBuffer", MP_WHITE);
                GPU_MARKER(cmdList, L"Copy To BackBuffer");
                m_Renderer.CopyTextureToBackBuffer(m_Renderer.GetTaaOutputTex());
            }
        }
        else
        {
            {
                MICROPROFILE_SCOPEI("Render", "PTPresent", MP_WHITE);
                MICROPROFILE_SCOPEGPUI("PTPresent", MP_WHITE);
                GPU_MARKER(cmdList, L"Path Trace Present");
                m_Renderer.CopyTextureToBackBuffer(m_Renderer.GetPathTracerOutput());
            }
        }

        // Draw path visualization lines on top of the PT output (non-RTXDI ReSTIR only)
        if (m_PathVizEverCaptured && m_FrameConstants.enableRestir && !m_FrameConstants.useRTXDI)
        {
            MICROPROFILE_SCOPEI("Render", "PathViz", MP_ORANGE);
            MICROPROFILE_SCOPEGPUI("PathViz", MP_ORANGE);
            GPU_MARKER(cmdList, L"Path Visualization");
            m_Renderer.DrawPathVizLines(m_FrameConstants);
        }

        // Setup viewport and RTV for ImGui rendering on top of PT output
        D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = m_Renderer.GetCurrentBackBufferRTV();
        cmdList->OMSetRenderTargets(1, &rtvHandle, FALSE, nullptr);
    }
    else
    {
        // Helper: rasterize the meshlets.
        // m_UseVisibilityBuffer=true  -> visibility-only pass (writes R32_UINT token +
        //     depth, 1 RTV); GBuffer is reconstructed afterward by the "Visibility
        //     GBuffer Resolve" full-screen pass below.
        // m_UseVisibilityBuffer=false -> direct-to-GBuffer pass (MeshletRasterizeGBufferMS.hlsl,
        //     4 RTVs: albedo/normal/material/visToken) — classic per-fragment shading,
        //     no resolve pass needed.
        // clearTargets=true for Phase 1 / frustum-only (clear RTVs + depth),
        // clearTargets=false for Phase 2 — preserve depth/RTVs so Phase 2's
        // newly-revealed meshlets composite on top of Phase 1's output.
        // clearTargets doubles as "is this Phase 1" — Phase 1 clears (and is TWO_PASS_PHASE_FIRST),
        // Phase 2 preserves (and is TWO_PASS_PHASE_SECOND). The phase is threaded through to the
        // mesh shader so it can offset its VisibleMeshlets[] read by Phase 1's final count —
        auto doMeshletRasterize = [&](bool clearTargets)
        {
            GraphicsHelper::TransitionResource(cmdList, gbuffer.depth, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetVisibilityBuffer(), D3D12_RESOURCE_STATE_RENDER_TARGET);
            D3D12_CPU_DESCRIPTOR_HANDLE dsv = gbuffer.depth.dsvHandle;

            if (m_UseVisibilityBuffer)
            {
                D3D12_CPU_DESCRIPTOR_HANDLE rtvs[1] = {
                    m_Renderer.GetVisibilityBuffer().rtvHandle
                };
                cmdList->OMSetRenderTargets(1, rtvs, FALSE, &dsv);

                if (clearTargets)
                {
                    const float clearVis[] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    cmdList->ClearRenderTargetView(rtvs[0], clearVis, 0, nullptr);
                    cmdList->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0f, 0, 0, nullptr);
                }
            }
            else
            {
                GraphicsHelper::TransitionResource(cmdList, gbuffer.albedo, D3D12_RESOURCE_STATE_RENDER_TARGET);
                GraphicsHelper::TransitionResource(cmdList, gbuffer.normal, D3D12_RESOURCE_STATE_RENDER_TARGET);
                GraphicsHelper::TransitionResource(cmdList, gbuffer.material, D3D12_RESOURCE_STATE_RENDER_TARGET);

                D3D12_CPU_DESCRIPTOR_HANDLE rtvs[4] = {
                    gbuffer.albedo.rtvHandle,
                    gbuffer.normal.rtvHandle,
                    gbuffer.material.rtvHandle,
                    m_Renderer.GetVisibilityBuffer().rtvHandle
                };
                cmdList->OMSetRenderTargets(4, rtvs, FALSE, &dsv);

                if (clearTargets)
                {
                    const float clearCol[] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    const float clearVis[] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    cmdList->ClearRenderTargetView(rtvs[0], clearCol, 0, nullptr);
                    cmdList->ClearRenderTargetView(rtvs[1], clearCol, 0, nullptr);
                    cmdList->ClearRenderTargetView(rtvs[2], clearCol, 0, nullptr);
                    cmdList->ClearRenderTargetView(rtvs[3], clearVis, 0, nullptr);
                    cmdList->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0f, 0, 0, nullptr);
                }
            }

            uint32_t phase = clearTargets ? TWO_PASS_PHASE_FIRST : TWO_PASS_PHASE_SECOND;
            m_Renderer.DispatchMeshletRasterize(&m_Model, m_UseVisibilityBuffer, phase);
        };

        // Helper: full-screen Visibility Buffer resolve — reconstructs GBuffer
        // (albedo/normal/material) from the visibility token written by the
        // rasterize pass(es) above. Discards sky/background pixels, so the GBuffer
        // targets must be cleared to zero first.
        auto doVisibilityGBufferResolve = [&]()
        {
            MICROPROFILE_SCOPEI("Render", "VisibilityGBuffer", MP_BLUE);
            MICROPROFILE_SCOPEGPUI("VisibilityGBuffer", MP_BLUE);
            GPU_MARKER(cmdList, L"Visibility GBuffer Resolve");

            GraphicsHelper::TransitionResource(cmdList, gbuffer.albedo, D3D12_RESOURCE_STATE_RENDER_TARGET);
            GraphicsHelper::TransitionResource(cmdList, gbuffer.normal, D3D12_RESOURCE_STATE_RENDER_TARGET);
            GraphicsHelper::TransitionResource(cmdList, gbuffer.material, D3D12_RESOURCE_STATE_RENDER_TARGET);
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetVisibilityBuffer(),
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

            const float clearCol[] = { 0.0f, 0.0f, 0.0f, 0.0f };
            cmdList->ClearRenderTargetView(gbuffer.albedo.rtvHandle, clearCol, 0, nullptr);
            cmdList->ClearRenderTargetView(gbuffer.normal.rtvHandle, clearCol, 0, nullptr);
            cmdList->ClearRenderTargetView(gbuffer.material.rtvHandle, clearCol, 0, nullptr);

            D3D12_CPU_DESCRIPTOR_HANDLE rtvs[3] = {
                gbuffer.albedo.rtvHandle,
                gbuffer.normal.rtvHandle,
                gbuffer.material.rtvHandle
            };
            cmdList->OMSetRenderTargets(_countof(rtvs), rtvs, FALSE, nullptr);

            m_Renderer.DispatchVisibilityGBufferResolve(&m_Model);
        };

        // Debug overlay for meshlet visibility buffer — runs once per frame, after
        // the final rasterize pass (Phase 2 or frustum-only).
        auto runDebugOverlay = [&]() {
            if (m_Renderer.GetMeshletDebugMode() > 0)
            {
                MICROPROFILE_SCOPEGPUI("MeshletDebug", MP_PURPLE);
                GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetVisibilityBuffer(),
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                // Mip-tint sideband : cull writes it as UAV, overlay reads as SRV
                GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetVisibleMeshletMipsBuffer(),
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetFullScreenDebugTex(),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmdList->SetComputeRootSignature(m_Renderer.GetRootSignature());
                cmdList->SetPipelineState(m_Renderer.GetMeshletDebugViewPSO());
                cmdList->SetDescriptorHeaps(1, GraphicsHelper::GetSRVHeapAddress());
                cmdList->SetComputeRootConstantBufferView(0, m_Renderer.GetFrameGPUAddress());
                // MeshletDebugParams carries the bindless SRV indices for the meshlet stream
                // buffers — no root descriptor table needed, so compute
                // and graphics root state cannot disagree about space3.
                MeshletDebugParams debugParams = {};
                debugParams.Mode             = (uint32_t)m_Renderer.GetMeshletDebugMode();
                debugParams.VisBufSRVIdx     = m_Renderer.GetVisibilityBuffer().srvIndex;
                debugParams.CandidatesSRVIdx = (uint32_t)m_Renderer.GetVisibleMeshletsSRVIndex();
                debugParams.OutputUAVIdx     = m_Renderer.GetFullScreenDebugTex().uavIndex;
                debugParams.Width            = m_InternalWidth;
                debugParams.Height           = m_InternalHeight;
                debugParams.MipsSRVIdx       = (uint32_t)m_Renderer.GetVisibleMeshletMipsSRVIndex();
                debugParams.HZBMipCount      = m_Renderer.GetHZBMips();
                debugParams.GlobalPositionsSRVIdx        = (uint32_t)m_Model.GetGlobalPositionsSRVIndex();
                debugParams.GlobalNormalsSRVIdx          = (uint32_t)m_Model.GetGlobalNormalsSRVIndex();
                debugParams.GlobalUVsSRVIdx              = (uint32_t)m_Model.GetGlobalUVsSRVIndex();
                debugParams.GlobalMeshletsSRVIdx         = (uint32_t)m_Model.GetGlobalMeshletsSRVIndex();
                debugParams.GlobalMeshletVerticesSRVIdx  = (uint32_t)m_Model.GetGlobalMeshletVerticesSRVIndex();
                debugParams.GlobalMeshletTrianglesSRVIdx = (uint32_t)m_Model.GetGlobalMeshletTrianglesSRVIndex();
                debugParams.GlobalMeshletBoundsSRVIdx    = (uint32_t)m_Model.GetGlobalMeshletBoundsSRVIndex();
                debugParams.MeshDataSRVIdx               = (uint32_t)m_Model.GetMeshDataSRVIndex();
                debugParams.InstanceDataSRVIdx           = (uint32_t)m_Model.GetInstanceDataSRVIndex();
                cmdList->SetComputeRoot32BitConstants(12, sizeof(debugParams) / 4, &debugParams, 0);
                cmdList->Dispatch(
                    (m_InternalWidth  + 7) / 8,
                    (m_InternalHeight + 7) / 8, 1);
                D3D12_RESOURCE_BARRIER uavBarrier = CD3DX12_RESOURCE_BARRIER::UAV(
                    m_Renderer.GetFullScreenDebugTex().resource.Get());
                cmdList->ResourceBarrier(1, &uavBarrier);
            }
        };

        if (m_UseMeshlet && m_Model.IsMeshletReady())
        {
            // =====================================================
            // SINGLE-PASS OCCLUSION CULLING — one CullInstances →
            // CullMeshlets pass (occlusion ON, Phase 0 only).
            // Reads the previous-frame HZB and writes Binning-visible
            // meshlets directly. Skips the Phase 2 retest, so instances
            // hidden behind this frame's Phase-1 geometry remain culled
            // until next frame (cheaper, slightly fewer draw calls).
            // =====================================================

            // --- Phase 1: cull vs previous-frame HZB (all instances) ---
            {
                MICROPROFILE_SCOPEI("Render", "Phase1_CullInstances", MP_GREEN);
                MICROPROFILE_SCOPEGPUI("Phase1_CullInstances", MP_GREEN);
                GPU_MARKER(cmdList, L"Phase 1 - CullInstances (vs prev HZB)");
                m_Renderer.DispatchMeshletTwoPassCull(&m_Model, m_FrameConstants, m_EnableOcclusionCulling, 0, m_FreezeCulling);
            }
            {
                MICROPROFILE_SCOPEI("Render", "Phase1_BuildDispatchArgs", MP_YELLOW);
                MICROPROFILE_SCOPEGPUI("Phase1_BuildDispatchArgs", MP_YELLOW);
                GPU_MARKER(cmdList, L"Phase 1 - BuildDispatchMeshArgs");
                m_Renderer.DispatchMeshletBuildDispatchArgs(TWO_PASS_PHASE_FIRST);
            }
            {
                MICROPROFILE_SCOPEI("Render", "Phase1_Rasterize", MP_BLUE);
                MICROPROFILE_SCOPEGPUI("Phase1_Rasterize", MP_BLUE);
                GPU_MARKER(cmdList, L"Phase 1 - Rasterize (Clear)");
                doMeshletRasterize(true); // Clear depth
            }
            {
                MICROPROFILE_SCOPEI("Render", "Phase1_BuildHZB", MP_ORANGE);
                MICROPROFILE_SCOPEGPUI("Phase1_BuildHZB", MP_ORANGE);
                GPU_MARKER(cmdList, L"Phase 1 - BuildHZB (fresh, for Phase 2)");
                // Keep the HZB consistent with the frozen cull view (mirrors D3D12_Research)
                if (!m_FreezeCulling)
                    m_Renderer.DispatchBuildHZB();
            }

            if (m_EnableTwoPassCulling && m_EnableOcclusionCulling)
            {
                // =====================================================
                // TWO-PHASE OCCLUSION CULLING
                //
                // Phase 1 tests ALL instances against the previous frame's
                // HZB and rasterizes the survivors. That partial depth is
                // then used to rebuild a FRESH HZB — this is the entire
                // point of two-pass occlusion culling: Phase 2 gets to
                // retest previously-occluded instances against depth that
                // reflects what Phase 1 already drew THIS frame, revealing
                // instances that are only hidden behind Phase-1 geometry
                // (not stale last-frame geometry).
                //
                // Phase 2 rasterizes its own survivors on top (preserving
                // depth/color from Phase 1), then a final HZB rebuild
                // captures the complete depth for next frame's Phase 1.
                //
                // Gated on m_EnableOcclusionCulling too (matches D3D12_Research's
                // MeshletRasterizer::Render): with occlusion off, CullInstancesCS never
                // defers anything to OccludedInstances (frustum-only has no occlusion
                // verdict to defer from), so Phase 2 would just be a wasted dispatch —
                // skip it explicitly rather than relying on an incidentally-empty list.
                // =====================================================

                // --- Phase 2: retest occluded instances vs fresh HZB ---
                {
                    MICROPROFILE_SCOPEI("Render", "Phase2_CullInstances", MP_GREEN);
                    MICROPROFILE_SCOPEGPUI("Phase2_CullInstances", MP_GREEN);
                    GPU_MARKER(cmdList, L"Phase 2 - CullInstances (vs fresh HZB)");
                    m_Renderer.DispatchMeshletTwoPassCull(&m_Model, m_FrameConstants, m_EnableOcclusionCulling, 1, m_FreezeCulling);
                }
                {
                    MICROPROFILE_SCOPEI("Render", "Phase2_BuildDispatchArgs", MP_YELLOW);
                    MICROPROFILE_SCOPEGPUI("Phase2_BuildDispatchArgs", MP_YELLOW);
                    GPU_MARKER(cmdList, L"Phase 2 - BuildDispatchMeshArgs");
                    m_Renderer.DispatchMeshletBuildDispatchArgs(TWO_PASS_PHASE_SECOND);
                }
                {
                    MICROPROFILE_SCOPEI("Render", "Phase2_Rasterize", MP_BLUE);
                    MICROPROFILE_SCOPEGPUI("Phase2_Rasterize", MP_BLUE);
                    GPU_MARKER(cmdList, L"Phase 2 - Rasterize (Preserve depth)");
                    doMeshletRasterize(false); // Preserve depth/color from Phase 1
                }
                {
                    MICROPROFILE_SCOPEI("Render", "Phase2_BuildHZB", MP_ORANGE);
                    MICROPROFILE_SCOPEGPUI("Phase2_BuildHZB", MP_ORANGE);
                    GPU_MARKER(cmdList, L"Phase 2 - BuildHZB (complete, for next frame)");
                    if (!m_FreezeCulling)
                        m_Renderer.DispatchBuildHZB();
                }
            }

            // Visibility Buffer resolve — runs once after the final rasterize pass
            // (Phase 2 if two-pass culling is on, otherwise Phase 1/frustum-only),
            // reconstructing GBuffer (albedo/normal/material) from the visibility token.
            // Skipped when m_UseVisibilityBuffer is off — MeshletRasterizeGBufferMS.hlsl
            // already wrote the GBuffer directly during rasterize.
            if (m_UseVisibilityBuffer)
                doVisibilityGBufferResolve();

            // Debug overlay — runs once after final rasterize
            runDebugOverlay();
        }
        else
        {
            m_Renderer.ExecuteGBufferPass(&m_Model, frustum, m_EnableDepthPrePass);
        } // closes non-meshlet else branch (DepthPrePass + GBuffer)
        // The meshlet path (Cull + Binning + MeshShader) also writes albedo/normal/material/depth
        // into the same GBuffer targets, so all passes below run identically for both paths.

        // -----------------------------------------------------------------------
        // UNION PATH — runs after both meshlet and non-meshlet geometry branches.
        // GBuffer (albedo, normal, material, depth) is populated by either path.
        // HZB build is handled inside each branch above (two-phase calls it twice,
        // traditional/frustum-only calls it once) — not duplicated here.
        // -----------------------------------------------------------------------

        // ReSTIR DI — direct illumination from local lights, reads GBuffer depth + material
        {
            MICROPROFILE_SCOPEI("Render", "ReSTIR_DI", MP_RED);
            MICROPROFILE_SCOPEGPUI("ReSTIR_DI", MP_RED);
            GPU_MARKER(cmdList, L"ReSTIR DI");
            m_Renderer.DispatchRestirDI(&m_Model, m_FrameConstants);
        }

        // ReSTIR GI — indirect illumination, reads GBuffer albedo + normal + depth
        {
            MICROPROFILE_SCOPEI("Render", "ReSTIR_GI", MP_PURPLE);
            MICROPROFILE_SCOPEGPUI("ReSTIR_GI", MP_PURPLE);
            GPU_MARKER(cmdList, L"ReSTIR GI");
            m_Renderer.DispatchRestirGI(&m_Model, m_FrameConstants);
        }

        // HZB mip viewer  — visualize the selected HZB mip as grayscale.
        // Runs after all HZB builds, so it shows this frame's freshest chain; the
        // FullScreenDebug pass then blits FullScreenDebugTex in place of the lighting pass.
        if (m_UseMeshlet && m_HZBDebugMip >= 0)
        {
            GPU_MARKER(cmdList, L"HZB Mip Viewer");
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetFullScreenDebugTex(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            m_Renderer.DispatchHZBDebugView(m_Renderer.GetFullScreenDebugTex().uavIndex,
                                            m_InternalWidth, m_InternalHeight, m_HZBDebugMip);
            D3D12_RESOURCE_BARRIER hzbViewBarrier = CD3DX12_RESOURCE_BARRIER::UAV(m_Renderer.GetFullScreenDebugTex().resource.Get());
            cmdList->ResourceBarrier(1, &hzbViewBarrier);
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetFullScreenDebugTex(),
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }

        // Occluded-rect overlay — draw NDC rects of HZB-rejected
        // instances/meshlets over a dimmed scene-albedo background.
        if (m_UseMeshlet && m_OccludedRectDebug)
        {
            GPU_MARKER(cmdList, L"Occluded Rects Debug");
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetFullScreenDebugTex(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            m_Renderer.DispatchOccludedRectsDebug(m_Renderer.GetFrameGPUAddress(), m_Renderer.GetFullScreenDebugTex(),
                                                  m_InternalWidth, m_InternalHeight);
            GraphicsHelper::TransitionResource(cmdList, m_Renderer.GetFullScreenDebugTex(),
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }

        // Depth-duel labels — producer for the on-screen debug text
        // pass that runs at end of frame. Emits into the shared text buffer.
        if (m_UseMeshlet && m_DebugScreenText && m_DebugDepthLabels)
        {
            GPU_MARKER(cmdList, L"Depth Readout");
            m_Renderer.DispatchDepthReadout(m_OutputWidth, m_OutputHeight);
        }

        // Cull stats overlay — per-phase culling counters on-screen table
        if (m_UseMeshlet && m_DebugScreenText && m_CullStatsOverlay)
        {
            GPU_MARKER(cmdList, L"Cull Stats");
            m_Renderer.DispatchEmitCullStats(
                static_cast<uint32_t>(m_Model.GetInstanceCount()),
                static_cast<uint32_t>(m_Model.GetTotalMeshletCount()),
                m_OutputWidth, m_OutputHeight);
        }

        const bool rasterTaaActive = (m_AntiAliasingMode == AA_MODE_TAA) && m_Renderer.IsTaaEnabled() && !m_DebugShadowMap;

        // Determine if any full-screen debug mode is active.
        // When true, FullScreenDebug.hlsl replaces Lighting.hlsl entirely.
        const bool debugActive =
            (m_Renderer.GetMeshletDebugMode() > 0) ||
            (m_UseMeshlet && m_HZBDebugMip >= 0) ||
            (m_UseMeshlet && m_OccludedRectDebug) ||
            (m_FrameConstants.sharcDebug != 0) ||
            (m_FrameConstants.restirReservoirDebugMode != RESTIR_RESERVOIR_DEBUG_OFF) ||
            (m_FrameConstants.restirDIDebugMode != RESTIR_DI_DEBUG_OFF);

        // Lighting Pass (or FullScreenDebug Pass when debug is active)
        // Reads GBuffer SRVs + FinalDiffuse/FinalSpecular from ReSTIR passes above.
        // When TAA is active: renders to internal-res RasterHdrOutputTex (no tonemapping).
        // When TAA is off:    renders directly to output-res back buffer (with tonemapping).
        m_Renderer.ExecuteLightingPass(&m_Model, m_FrameConstants, rasterTaaActive, debugActive,
                                        m_DebugShadowMap, m_OutputWidth, m_OutputHeight);

        // Transparency Pass (Forward)
        // Runs BEFORE TAA so that transparent geometry is temporally accumulated.
        // In the TAA path: renders into RasterHdrOutputTex at internal resolution,
        //   depth-tested against the G-buffer depth (also at internal resolution).
        // In the non-TAA path: renders directly to the back buffer at output resolution.
        m_Renderer.ExecuteTransparencyPass(&m_Model, frustum, rasterTaaActive, m_OutputWidth, m_OutputHeight);

        // TAA post-processing (shared by both meshlet and non-meshlet paths)
        if (rasterTaaActive)
        {
            // Generate motion vectors from depth + viewProj matrices
            {
                MICROPROFILE_SCOPEI("Render", "MotionVectors", MP_GREEN);
                MICROPROFILE_SCOPEGPUI("MotionVectors", MP_GREEN);
                GPU_MARKER(cmdList, L"Motion Vectors");
                m_Renderer.GenerateMotionVectors(m_FrameConstants);
            }
            // Run TAA on the HDR output (which now includes transparency),
            // then copy TAA output to back buffer
            {
                MICROPROFILE_SCOPEI("Render", "TAA", MP_YELLOW);
                MICROPROFILE_SCOPEGPUI("TAA", MP_YELLOW);
                GPU_MARKER(cmdList, L"TAA");
                m_Renderer.DispatchNaiveTsr(m_FrameConstants, m_Renderer.GetRasterHdrOutputTex());
            }
            {
                MICROPROFILE_SCOPEI("Render", "CopyToBackBuffer", MP_WHITE);
                GPU_MARKER(cmdList, L"Copy To BackBuffer");
                m_Renderer.CopyTextureToBackBuffer(m_Renderer.GetTaaOutputTex());
            }
        }
        else
        {
            // Non-TAA: copy HDR output directly to back buffer.
            MICROPROFILE_SCOPEI("Render", "CopyToBackBuffer", MP_WHITE);
            GPU_MARKER(cmdList, L"Copy To BackBuffer");
            m_Renderer.CopyTextureToBackBuffer(m_Renderer.GetRasterHdrOutputTex());
        }
    } // closes raster (non-path-tracer) branch


    // Prepare back buffer for ImGui rendering at full output resolution.
    // Rebind the back-buffer RTV *without* a DSV so that the stale G-buffer
    // depth (which is at internal resolution) does not clip ImGui draws.
    {
        D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = m_Renderer.GetCurrentBackBufferRTV();
        cmdList->OMSetRenderTargets(1, &rtvHandle, FALSE, nullptr);

        D3D12_VIEWPORT outputViewport = CD3DX12_VIEWPORT(0.0f, 0.0f, static_cast<float>(m_OutputWidth), static_cast<float>(m_OutputHeight));
        D3D12_RECT outputScissor = CD3DX12_RECT(0, 0, m_OutputWidth, m_OutputHeight);
        cmdList->RSSetViewports(1, &outputViewport);
        cmdList->RSSetScissorRects(1, &outputScissor);
    }

    // ---- Join the worker chunk ----
    // All the heavy main-thread recording (culling, GBuffer, lighting, TAA,
    // composite) is done by here; the overlays and ImGui that follow are
    // trivial. Joining BEFORE RenderImGui also keeps the fold writeback and
    // the sun replacement on the main thread ahead of any UI reads — no
    // UI-thread races at all.
    if (m_MTWorkerSubmitted)
    {
        {
            MICROPROFILE_SCOPEI("MTRecord", "ChunkB_Join", MP_CYAN);
            TaskScheduler::Get().WaitIdle();
        }
        // Copy the worker's GPU timestamps onto their own MicroProfile queue
        // before EndFrame, and before MicroProfileFlip zeroes that log's cursor.
        m_Renderer.SubmitWorkerGpuTimestamps();

        // The fold's state writeback (the ST path does this inline). mtFoldRuns
        // was computed from the same immutable inputs the worker saw.
        if (mtFoldRuns)
        {
            m_ProbeFoldWanted = false;
            m_ProbeFoldHour   = m_GIHour; // what the resident lit table was folded for
            m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
        }
    }

    // Baked GI probe debug overlay — post-composite LDR (after TAA / tonemap,
    // before on-screen text): display-referred colors, no taaEnabled branching,
    // manual reverse-Z occlusion against the GBuffer depth. Includes the
    // fullscreen Backface Leak Map (drawn first, under the probe views).
    if (!usePathTracingFrame && m_FrameConstants.bakedGIMode != 0 &&
        m_FrameConstants.bakedGIValid != 0 &&
        (m_BakedGIDebugView != 0 || m_FrameConstants.bakedGILeakDebug != 0))
        m_Renderer.DrawBakedGIProbeDebug(&m_Model, m_FrameConstants, m_OutputWidth, m_OutputHeight);

    const bool probeIndexLabels =
        !usePathTracingFrame &&
        m_BakedGIDebugView == 1 &&
        m_ProbeIndexLabels &&
        m_FrameConstants.bakedGIMode != 0 &&
        m_FrameConstants.bakedGIValid != 0;
    if (probeIndexLabels)
    {
        GPU_MARKER(cmdList, L"Probe Index Labels");
        m_Renderer.DispatchBakedGIProbeIndexLabels(m_OutputWidth, m_OutputHeight);
    }

    // DDGI debug overlay — same post-composite slot as the probe overlay above.
    if (!usePathTracingFrame && m_FrameConstants.ddgiMode != 0 &&
        m_FrameConstants.ddgiValid != 0 && m_DDGIDebugView != 0)
        m_Renderer.DrawDDGIDebug(m_FrameConstants, m_OutputWidth, m_OutputHeight);

    // GPU on-screen debug text/lines — draw on top of the final image, under ImGui.
    // Placement probe-index labels rasterize here even when the HZB master
    // switch is off, so the Placement checkbox is enough to see them.
    if (m_Renderer.HasPickedSurface())
    {
        GPU_MARKER(cmdList, L"Picking Sphere");
        m_Renderer.DispatchPickSphere(m_Renderer.GetFrameGPUAddress());
    }

    if (m_DebugScreenText || probeIndexLabels || m_Renderer.HasPickedSurface())
    {
        GPU_MARKER(cmdList, L"Debug Text Overlay");
        m_Renderer.RenderDebugTextOverlay(m_Renderer.GetFrameGPUAddress(),
                                          m_Renderer.GetCurrentBackBufferRTV(),
                                          m_OutputWidth, m_OutputHeight);
    }

    // Start the Dear ImGui frame
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplSDL2_NewFrame();

    ImGui::NewFrame();

    // Render ImGui UI
    {
        MICROPROFILE_SCOPEI("UI", "ImGui", MP_YELLOW);
        RenderImGui();
    }

    // Render ImGui draw data
    ImGui::Render();
    ID3D12DescriptorHeap* descriptorHeaps[] = { m_ImGuiDescriptorHeap.Get() };
    m_Renderer.GetCommandList()->SetDescriptorHeaps(_countof(descriptorHeaps), descriptorHeaps);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), m_Renderer.GetCommandList());

    // ---- Phase 0 readout: recording vs full frame, every 60 frames. ----
    const auto mtT1 = std::chrono::high_resolution_clock::now();

    // End frame rendering (closes cmdList, executes on m_CommandQueue, presents, waits for GPU)
    m_Renderer.EndFrame();

    m_HasDisplayedFrame = true;

    const auto mtT2 = std::chrono::high_resolution_clock::now();
    {
        static uint64_t s_Frames = 0;
        static double   s_RecMs = 0.0, s_FullMs = 0.0;
        s_RecMs  += std::chrono::duration<double, std::milli>(mtT1 - mtT0).count();
        s_FullMs += std::chrono::duration<double, std::milli>(mtT2 - mtT0).count();
        if (++s_Frames % 60u == 0u)
        {
            // std::cout << "[MT-Research] frame recording: " << (s_RecMs / 60.0)
            //           << " ms avg | full frame (record+execute+present+GPU wait): "
            //           << (s_FullMs / 60.0) << " ms avg"
            //           << (m_MultithreadedRecording ? "  [MT recording ON]" : "  [ST]")
            //           << std::endl;
            s_RecMs = s_FullMs = 0.0;
        }
    }

    // MicroProfileFlip submits its own internal ResolveQueryData command list to the
    // same m_CommandQueue. It must run AFTER EndFrame() has already submitted (and the
    // GPU has finished) the main command list that contains all the EndQuery calls.
    // Passing nullptr because MicroProfile D3D12 uses its own internal command list.
    MicroProfileFlip(nullptr);
}

// Method 3 traces ONE direction, so the help text of the views below describes a
// fold it does not run. Printed as a line above the widget rather than folded into
// the tooltip: the tooltip literals stay untouched, so the remaining methods'
// output is byte-identical by construction, not by careful editing.
static const char* kMethod3WordingCaveat =
    "Probe (Baked Sun) bakes 17 hour states and blends the two that bracket Hour. "
    "The help text below describes a 16-direction SUN fold that this method does not run.";

void Application::RenderImGui()
{
    // Create a simple debug window
    ImGui::Begin("Renderer Debug");

    // RGB Color Picker for background
    ImGui::ColorEdit3("Background Color", m_Renderer.m_BackgroundColor);

    // Multithreaded-recording research switch. The console prints the
    // recording/full-frame averages every 60 frames either way, so the ST
    // and MT numbers are directly comparable.
    if (ImGui::Checkbox("MT Recording (research)", &m_MultithreadedRecording))
    {
        std::cout << "[MT-Research] recording mode -> "
                  << (m_MultithreadedRecording ? "multithreaded (worker chunk)" : "single-threaded")
                  << std::endl;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Records Sky (+ BakedGI fold) and DDGI on two worker command\n"
                          "lists at the same time, while the main thread records\n"
                          "culling/GBuffer/lighting. The console prints the recording time\n"
                          "every 60 frames; a MicroProfile dump shows the overlap.");

    ImGui::Checkbox("Enable Depth Pre-Pass", &m_EnableDepthPrePass);

    ImGui::Separator();
    ImGui::Text("Picking");
    const bool pickingPathTracer = m_UsePathTracer && m_Renderer.IsRayTracingSupported();
    if (pickingPathTracer)
        ImGui::TextDisabled("Disabled in path tracer mode.");
    else
        ImGui::TextDisabled("Shift+left-click a surface. Plain left-click is Path Visualization.");
    if (m_Renderer.HasPickedSurface())
    {
        const PickedSurface& pick = m_Renderer.GetPickedSurface();
        ImGui::Text("Pixel: (%u, %u)", pick.pixelX, pick.pixelY);
        ImGui::Text("Position: %.3f  %.3f  %.3f",
                    pick.worldPosition[0], pick.worldPosition[1], pick.worldPosition[2]);
        ImGui::Text("Normal: %.3f  %.3f  %.3f",
                    pick.worldNormal[0], pick.worldNormal[1], pick.worldNormal[2]);
        ImGui::Text("View: %.3f  %.3f  %.3f",
                    pick.viewDirection[0], pick.viewDirection[1], pick.viewDirection[2]);
        ImGui::Text("Albedo: %.3f  %.3f  %.3f",
                    pick.albedo[0], pick.albedo[1], pick.albedo[2]);
        ImGui::Text("Roughness %.3f   Metallic %.3f", pick.roughness, pick.metallic);
        if (ImGui::Button("Clear Pick"))
        {
            m_Renderer.ClearPick();
            m_LastPickMissed = false;
        }
    }
    else if (m_LastPickMissed)
    {
        ImGui::TextDisabled("Last pick missed the scene");
    }
    else
    {
        ImGui::TextDisabled("No surface picked");
    }

    ImGui::Checkbox("Debug Shadow Map", &m_DebugShadowMap);

    ImGui::Separator();
    ImGui::Checkbox("Use Meshlet Rendering", &m_UseMeshlet);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Forward render using meshlet pipeline (GPU frustum culling + vertex pulling).\nOff = standard vertex-buffer deferred path.");

    if (m_UseMeshlet)
    {
        ImGui::Checkbox("Use Visibility Buffer", &m_UseVisibilityBuffer);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("On = MeshletRasterizeMS writes only a visibility token; GBuffer is\nreconstructed by the VisibilityGBuffer full-screen resolve pass.\nOff = MeshletRasterizeGBufferMS shades GBuffer directly per-fragment\n(classic path, no resolve pass) — useful for A/B comparison.");

        ImGui::Checkbox("Two-Pass Occlusion (Phase 1+2)", &m_EnableTwoPassCulling);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Two-phase HZB occlusion: Phase 1 vs prev-frame HZB → rasterize → rebuild HZB → Phase 2 retest.\nOff = single-pass (Phase 1 only, cheaper, fewer draw calls).");

        ImGui::Checkbox("Occlusion Culling (HZB)", &m_EnableOcclusionCulling);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Use HZB for occlusion culling.");

        ImGui::Checkbox("Freeze Culling", &m_FreezeCulling);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Freeze the culling frustum/HZB at the current view while the render camera keeps moving.\nMeshlets culled by the frozen view pop in/out as you fly away — verifies instance/meshlet culling works.");

        float moveSpeed = m_Camera.GetMoveSpeed();
        if (ImGui::SliderFloat("Camera Speed", &moveSpeed, 0.5f, 50.0f, "%.1f"))
            m_Camera.SetMoveSpeed(moveSpeed);

        ImGui::Separator();
        ImGui::Checkbox("FPS Limiter", &m_FPSLimitEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##TargetFPS", &m_TargetFPS, 10.0f, 240.0f, "%.0f FPS");
    }

    if (m_UseMeshlet && m_Model.IsMeshletReady())
    {
        const char* debugModes[] = { "Off", "InstanceID", "MeshletID", "PrimitiveID", "HZB Mip Tint" };
        int debugMode = m_Renderer.GetMeshletDebugMode();
        if (ImGui::Combo("Meshlet Debug View", &debugMode, debugModes, IM_ARRAYSIZE(debugModes)))
        {
            m_Renderer.SetMeshletDebugMode(debugMode);
            // Mip-tint sideband — the cull shader writes one mip per visible
            // meshlet slot; the flag must be forwarded to GPUCulling before dispatch.
            m_Renderer.SetDebugRecordMip(debugMode == 4);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Overlay meshlet debug visualization.\nInstanceID = random color per instance\nMeshletID = random color per meshlet\nPrimitiveID = random color per triangle (wireframe)\nHZB Mip Tint = color by the HZB mip each meshlet's occlusion test used\n  (blue = fine mip / small object, red = coarse mip / large object,\n   gray = no occlusion test ran — enable Occlusion Culling for this mode)");

        int hzbMipMax = (int)m_Renderer.GetHZBMips() - 1;
        ImGui::SliderInt("HZB Mip Viewer", &m_HZBDebugMip, -1, hzbMipMax, m_HZBDebugMip < 0 ? "Off" : "Mip %d");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Visualize one HZB mip as grayscale (reverse-Z: white = near, black = far/sky).\nDisplayed via the FullScreenDebug pass (replaces lighting).\nOverrides the Meshlet Debug View overlay when both are active.");

        ImGui::Checkbox("Occluded Rects Overlay", &m_OccludedRectDebug);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Draws the screen-space rects of instances/meshlets rejected by HZBCull,\nover a dimmed scene background (via the FullScreenDebug pass).\nMeshlet: red = occluded phase 1, orange = phase 2.\nInstance: purple = phase 1, cyan = phase 2.");

        ImGui::Checkbox("On-Screen Debug Text", &m_DebugScreenText);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Rasterize GPU-recorded debug text/lines onto the final image (under ImGui).\nMaster switch — pair it with the options below that emit text.");
        ImGui::Checkbox("Occluded Depth Labels", &m_DebugDepthLabels);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Print the HZB depth duel (nearestDepth<hzbDepth m<mip>) above each\noccluded instance/meshlet, directly on the scene.\nRequires On-Screen Debug Text + Occlusion Culling (Phase 1+2).");
        ImGui::Checkbox("Cull Stats Overlay", &m_CullStatsOverlay);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("On-screen table: total instance/meshlet counts, per-phase occluded\ninstance/meshlet counts, and derived visible totals.\nRequires On-Screen Debug Text + Occlusion Culling (Phase 1+2).");
    }
    else if (m_Renderer.GetMeshletDebugMode() != 0 || m_HZBDebugMip >= 0 || m_OccludedRectDebug
             || m_DebugScreenText || m_DebugDepthLabels || m_CullStatsOverlay)
    {
        m_Renderer.SetMeshletDebugMode(0); // Reset debug when meshlet is disabled
        m_HZBDebugMip = -1;
        m_OccludedRectDebug = false;
        m_DebugScreenText = false;
        m_DebugDepthLabels = false;
        m_CullStatsOverlay = false;
    }

    if (m_Renderer.IsRayTracingSupported())
    {
        if (ImGui::Checkbox("Use Path Tracer", &m_UsePathTracer))
        {
            m_FrameConstants.frameIndex = 0;
        }

        if (m_UsePathTracer)
        {
            ImGui::Indent();
            bool enableRestir = (m_FrameConstants.enableRestir != 0);
            if (ImGui::Checkbox("Enable ReSTIR GI", &enableRestir))
            {
                m_FrameConstants.enableRestir = enableRestir ? 1 : 0;
                m_FrameConstants.frameIndex = 0;
            }

            bool useRTXDI = (m_FrameConstants.useRTXDI != 0);
            if (ImGui::Checkbox("Use NVIDIA RTXDI", &useRTXDI))
            {
                m_FrameConstants.useRTXDI = useRTXDI ? 1 : 0;
                m_FrameConstants.frameIndex = 0;
            }
            
            // Local-light sampling mode. The main directional light remains exact and shadowed.
            const char* samplingModes[] = { "Uniform Local", "Importance Local (LUT)", "All Local Lights (Brute Force)" };
            int currentMode = (int)m_FrameConstants.lightSamplingMode;
            if (ImGui::Combo("Local Light Sampling", &currentMode, samplingModes, IM_ARRAYSIZE(samplingModes)))
            {
                m_FrameConstants.lightSamplingMode = (uint32_t)currentMode;
                m_FrameConstants.frameIndex = 0;
            }

            // Path Visualization
            if (m_FrameConstants.enableRestir && !m_FrameConstants.useRTXDI)
            {
                ImGui::Separator();
                ImGui::Text("Path Visualization");
                if (m_PathVizEverCaptured)
                {
                    ImGui::Text("Captured at pixel (%u, %u)",
                        m_FrameConstants.mouseSelectedPixelX,
                        m_FrameConstants.mouseSelectedPixelY);
                    if (ImGui::Button("Clear Capture"))
                        m_PathVizEverCaptured = false;
                }
                else
                {
                    ImGui::TextDisabled("Left-click viewport to capture a path");
                }
            }

            ImGui::Unindent();
        }
    }
    else
    {
        ImGui::TextDisabled("Path Tracer (DXR not supported)");
    }

    ImGui::Separator();
    ImGui::Text("Light Editor");
    
    std::vector<LightConstants>& lights = m_Scene.GetLights();
    if (!lights.empty())
    {
        std::vector<std::string> lightNames;
        for (size_t i = 0; i < lights.size(); ++i) {
            std::string type = (lights[i].direction.w < 0.5f) ? "Dir" : "Spot";
            lightNames.push_back("Light " + std::to_string(i) + " (" + type + ")");
        }

        if (ImGui::BeginCombo("Select Light", lightNames[m_SelectedLightIndex].c_str()))
        {
            for (int i = 0; i < (int)lights.size(); ++i)
            {
                bool isSelected = (m_SelectedLightIndex == i);
                if (ImGui::Selectable(lightNames[i].c_str(), isSelected))
                {
                    m_SelectedLightIndex = i;
                }
                if (isSelected)
                {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        LightConstants& selectedLight = lights[m_SelectedLightIndex];
        bool changed = false;

        if (selectedLight.direction.w < 0.5f) // Directional
        {
            // Directional-light colour/intensity are driven by the Hosek-Wilkie
            // solar irradiance (Sky::ComputeSunIrradiance).  The values shown here
            // are read-only and updated each frame.
            DirectX::XMFLOAT3 si = m_Renderer.GetSunIrradiance();
            float irradianceRGB[3] = { si.x, si.y, si.z };
            ImGui::Text("Sun Irradiance (auto)");
            ImGui::InputFloat3("##irradiance", irradianceRGB, "%.3f", ImGuiInputTextFlags_ReadOnly);

            // The sun is not a free direction any more: it is one number, the
            // hour of true solar time. This control replaces the direction drag,
            // and the direction below is the DERIVED value, shown read-only so the
            // two can never disagree.
            //
            // It lives here rather than only in the Indirect GI panel because the
            // sun must stay adjustable under the path tracer and under ReSTIR GI,
            // where that panel is not drawn.
            //
            // TWO widgets edit m_GIHour: this one and the copy in the Indirect GI
            // panel. Sharing the float is intended. Sharing the LABEL is not:
            // ImGui derives a widget ID from its label plus the
            // ID stack, so two widgets with the same label in one scope get the SAME
            // ID. Both then believe they are active, and each maps the mouse against
            // its own rect, so a drag past the far widget's track clamps to the range
            // maximum and snaps the hour to 24. PushID gives each a
            // distinct ID while the visible label stays identical.
            ImGui::PushID("HourLightEditor");
            ImGui::SliderFloat("Hour (0-24)", &m_GIHour, 0.0f, 24.0f, "%.2f");
            ImGui::PopID();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Sun position as an hour of TRUE SOLAR TIME: 6 is sunrise, 12 is\n"
                                  "solar noon, 18 is sunset. The date is fixed at the equinox and the\n"
                                  "latitude at %.5f degrees, so the hour is the whole sun input.\n"
                                  "Hour 12 reproduces the scene's authored sun to 1e-9.",
                                  BakedGI::kEquinoxLatitudeDeg);
            {
                const DirectX::XMFLOAT3 toSun = BakedGI::SunDirectionAtHour(m_GIHour);
                float dirReadOnly[3] = { -toSun.x, -toSun.y, -toSun.z }; // travel, not to-sun
                ImGui::BeginDisabled();
                ImGui::InputFloat3("Direction (derived)", dirReadOnly, "%.4f", ImGuiInputTextFlags_ReadOnly);
                ImGui::EndDisabled();
            }
        }
        else // Point/Spot
        {
            if (ImGui::DragFloat3("Position", &selectedLight.position.x, 0.1f))
            {
                changed = true;
            }
            
            // If it's a spot light (direction is used)
            if (ImGui::DragFloat3("Direction", &selectedLight.direction.x, 0.01f, -1.0f, 1.0f))
            {
                DirectX::XMVECTOR lightDir = DirectX::XMLoadFloat4(&selectedLight.direction);
                lightDir = DirectX::XMVector3Normalize(lightDir);
                DirectX::XMStoreFloat4(&selectedLight.direction, lightDir);
                changed = true;
            }

            // Draw wireframe sphere around selected light
            ImDrawList* drawList = ImGui::GetBackgroundDrawList();
            
            auto Project = [&](const DirectX::XMVECTOR& pos3D) -> ImVec2 {
                DirectX::XMVECTOR pos2D = DirectX::XMVector3Project(pos3D, 0, 0, WINDOW_WIDTH, WINDOW_HEIGHT, 0.0f, 1.0f, m_Camera.GetProjMatrix(), m_Camera.GetViewMatrix(), DirectX::XMMatrixIdentity());
                return ImVec2(DirectX::XMVectorGetX(pos2D), DirectX::XMVectorGetY(pos2D));
            };

            float radius = 0.5f;
            ImU32 color = IM_COL32(255, 255, 0, 255); // Yellow
            int segments = 16;

            for (int plane = 0; plane < 3; ++plane)
            {
                ImVec2 prevPoint;
                bool prevValid = false;
                for (int i = 0; i <= segments; ++i)
                {
                    float angle = (float)i / segments * DirectX::XM_2PI;
                    float c = cosf(angle) * radius;
                    float s = sinf(angle) * radius;
                    
                    DirectX::XMVECTOR point3D;
                    if (plane == 0) point3D = DirectX::XMVectorSet(selectedLight.position.x + c, selectedLight.position.y + s, selectedLight.position.z, 1.0f);
                    else if (plane == 1) point3D = DirectX::XMVectorSet(selectedLight.position.x, selectedLight.position.y + c, selectedLight.position.z + s, 1.0f);
                    else point3D = DirectX::XMVectorSet(selectedLight.position.x + c, selectedLight.position.y, selectedLight.position.z + s, 1.0f);
                    
                    DirectX::XMVECTOR viewPos = DirectX::XMVector3Transform(point3D, m_Camera.GetViewMatrix());
                    bool valid = DirectX::XMVectorGetZ(viewPos) >= 0.1f;

                    if (valid)
                    {
                        ImVec2 p = Project(point3D);
                        if (i > 0 && prevValid)
                        {
                            drawList->AddLine(prevPoint, p, color, 2.0f);
                        }
                        prevPoint = p;
                    }
                    prevValid = valid;
                }
            }
        }

        if (changed)
        {
            m_FrameConstants.frameIndex = 0; // Reset path tracer if light changes
            // Trigger 4: a light parameter moved, and it scales sunE, which
            // multiplies the whole sun term. This is the flag the editor already
            // sets; a second detector would be a second thing to keep in step.
            //
            // It over-triggers on a SPOT light edit, which does not enter the
            // baked probe field at all. One redundant fold on a UI action is
            // cheaper than a stale one, and under-triggering is silent.
            m_ProbeFoldWanted = true;
            m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;
        }
    }
    else
    {
        ImGui::Text("No lights in scene.");
    }
    
    if (ImGui::DragFloat("Exposure", &m_Exposure, 0.01f, -24.0f, 24.0f))
    {
        // exposure doesn't require reset as it's just post-process
    }

    if (!m_UsePathTracer)
    {
        // Indirect GI — master checkbox, then the exclusive method enum
        // (Probe default). The UI state (enabled, method) is the single
        // source of truth; the engine flags are synced from it every frame.
        const bool wasGIEnabled = m_IndirectGIEnabled;
        ImGui::Checkbox("Enable Indirect GI", &m_IndirectGIEnabled);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Indirect (bounced) lighting for the raster path.\nDirect sun and local lights are always analytic regardless of this switch.");

        if (m_IndirectGIEnabled)
        {
            ImGui::Indent();

            // "Probe (Baked Sun)" is index 2; the combo order matches the enum in
            // Application.h. Nothing persists: m_IndirectGIMethod is a plain member
            // with a default initialiser, not a scene field and not an ini key.
            const char* giMethods[] = { "ReSTIR GI", "DDGI", "Probe (Baked Sun)" };
            const bool methodChanged = ImGui::Combo("Indirect GI Method", &m_IndirectGIMethod, giMethods, IM_ARRAYSIZE(giMethods));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Exclusive methods.\nReSTIR GI: spatiotemporal resampling with the SHaRC irradiance cache.\nDDGI: a runtime ray-traced octahedral irradiance probe volume. Re-traces every frame (no bake, no sun gating); sun light enters the probes through frontface hits only, so the probes store indirect light.\nProbe (Baked Sun): the grid stores 17 baked sun responses, one for each hour state along the equinox arc, and the per-frame fold interpolates the two that bracket Hour. Direct sun stays runtime-exact; the sky quadrature stays live.");

            // Exactly one of the three engine flags is ever set.
            m_FrameConstants.bakedGIMode            = ProbeMethodActive() ? 1u : 0u;
            m_FrameConstants.enableRestirGI = (m_IndirectGIMethod == kIndirectMethodRestirGI) ? 1u : 0u;
            m_FrameConstants.ddgiMode      = (m_IndirectGIMethod == kIndirectMethodDDGI) ? 1u : 0u;

            // -----------------------------------------------------------------
            // A METHOD CHANGE IS AN EVENT, NOT A STATE. Service it here, once,
            // unconditionally.
            //
            // The request must NOT sit inside "if (!gi.IsValid())", two blocks
            // further down: a bake that already exists skips that branch, nothing
            // arms the fold, the fold's gate evaluates false, and Lit keeps
            // whatever the previous method wrote. It must NOT be gated on
            // "!m_PendingGIProbeBake" either: a pending request is idempotent, so
            // that gate can swallow the only retry.
            // -----------------------------------------------------------------
            if (methodChanged || !wasGIEnabled)
            {
                // Trigger 3: the method changed, so the lit table belongs to a
                // pass that is not drawn. Fold again as soon as the probe
                // method is the live one again, even if nothing else moved. The
                // comment above records the fault this prevents.
                m_ProbeFoldWanted = true;
                m_ProbeFoldHour   = -1.0f;
                m_ProbeFoldSingleIndex = BakedGI::kSingleProbeNone;

                if (ProbeMethodActive())
                {
                    // The fold needs the baked tables, and they are hourly, so an
                    // existing bake needs nothing at all: the hour never
                    // invalidates it because all 17 states are resident.
                    if (!m_Renderer.GetBakedGI().HasSunResponseFor(m_GIHour))
                    {
                        m_PendingGIProbeBake = true;
                        m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::LoadFromDisk;
                    }
                }
                // DDGI is deliberately NOT re-fitted here. Its grid depends on the
                // scene bounds, not on the method, so a valid grid is already
                // correct and re-fitting would cost a rebuild on every swap. Its
                // guard further down is structurally identical to the probe one
                // but cannot leave method-dependent stale data behind.
            }

            // The sun input, repeated here because this is the panel the GI work
            // is configured from. The two widgets share the float, so they cannot
            // disagree about the VALUE — but they must not share an ID, so each is
            // wrapped in its own PushID. See the note at the Light Editor copy.
            ImGui::SetNextItemWidth(220.f);
            ImGui::PushID("HourGIPanel");
            ImGui::SliderFloat("Hour (0-24)", &m_GIHour, 0.0f, 24.0f, "%.2f");
            ImGui::PopID();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Sun position as an hour of TRUE SOLAR TIME. The probe grid holds\n"
                                  "17 baked sun responses along the equinox arc, and the fold blends\n"
                                  "the two that bracket this hour.");

            ImGui::Checkbox("Indirect Only View", &m_GIIndirectOnly);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Draw only the indirect-GI contribution and nothing else: the direct sun,\n"
                                  "the local lights, the reservoir composition and indirect specular are all\n"
                                  "skipped, and sky pixels render black. Use it to see what the indirect path\n"
                                  "actually adds to the scene.\n"
                                  "Probe, DDGI and ReSTIR GI are supported. ReSTIR GI reads its resolved\n"
                                  "diffuse intermediate before ReSTIR DI is added, so the direct and indirect\n"
                                  "reservoir contributions stay separate.");

            if (m_GIIndirectOnly)
            {
                ImGui::Indent();
                // Both probe methods write the sky/sun split buffers.
                const bool splitAvailable = ProbeMethodActive();
                ImGui::BeginDisabled(!splitAvailable);
                const char* indirectSources[] = { "Full (Sky + Sun)", "Sky Only", "Sun Only" };
                ImGui::SetNextItemWidth(180.f);
                ImGui::Combo("Indirect Source", &m_GIIndirectOnlySource, indirectSources, IM_ARRAYSIZE(indirectSources));
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Which half of the indirect light to show.\n"
                                      "The update pass bakes the total, the sky-sourced and the sun-sourced SH9\n"
                                      "tables separately, and total = sky + sun exactly, so the three views\n"
                                      "are directly comparable.\n"
                                      "Sky Only: sky bounces + occluded first-bounce sky (V_i gated).\n"
                                      "Sun Only: sun bounces only — the direct sun never enters the probes.\n"
                                      "The split exists only for Probe (Baked); DDGI stores one unsplit field.");

                const char* indirectAlbedos[] = { "Surface Albedo", "All White" };
                ImGui::SetNextItemWidth(180.f);
                ImGui::Combo("Indirect Albedo", &m_GIIndirectOnlyAlbedo, indirectAlbedos, IM_ARRAYSIZE(indirectAlbedos));
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Albedo applied by the indirect-only view.\n"
                                      "Surface Albedo: the material's albedo texture, as in the normal image.\n"
                                      "All White: the albedo is forced to 1 in every channel, so the image is the\n"
                                      "indirect light field alone — no texture detail modulates it, which makes a\n"
                                      "lighting change easy to tell apart from an albedo change.\n"
                                      "Both modes keep the Lambert 1/PI, so they differ only by the albedo factor.");
                ImGui::Unindent();
            }

            if (ProbeMethodActive())
            {
                // The DDGI panel has a widget with the same label bound to a
                // DIFFERENT float. PushID keeps the two IDs apart, so a drag can
                // never write the other method's spacing.
                ImGui::PushID("ProbeSpacingBaked");
                ImGui::SliderFloat("Probe Spacing", &m_BakedGISpacing, 0.5f, 8.0f, "%.1f m");
                ImGui::PopID();
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Grid spacing used by the next \"Rebuild GI Probes\" (auto-grows to fit the probe cap).");

                if (ImGui::Button("Rebuild GI Probes"))
                {
                    m_PendingGIProbeBake = true;
                    m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::PreserveInMemory;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Re-bake the transport tables. Voids the photon map: its deposit\n"
                                      "grid keys on the probe grid, so press \"Bake Photon Map\" again\n"
                                      "after a rebuild. Keeps in-memory probe offsets when the grid is unchanged.");

                {
                    BakedGI& gi = m_Renderer.GetBakedGI();
                    ImGui::InputInt("Offset Probe Index", &m_ProbeOffsetEditIndex);
                    ImGui::InputFloat3("Probe Offset", m_ProbeOffsetEdit);
                    const bool canEdit = gi.IsValid();
                    if (!canEdit)
                        ImGui::BeginDisabled();
                    if (ImGui::Button("Apply Probe Offset"))
                    {
                        const uint32_t probe = (uint32_t)std::max(0, m_ProbeOffsetEditIndex);
                        DirectX::XMFLOAT3 applied = {};
                        bool clamped = false;
                        if (gi.SetProbeOffset(probe, { m_ProbeOffsetEdit[0], m_ProbeOffsetEdit[1], m_ProbeOffsetEdit[2] },
                                              &applied, &clamped))
                        {
                            m_ProbeOffsetEdit[0] = applied.x;
                            m_ProbeOffsetEdit[1] = applied.y;
                            m_ProbeOffsetEdit[2] = applied.z;
                            m_RebakeProbeIndex = (int)probe;
                            m_PendingPartialGIBake = true;
                            if (clamped)
                                std::cout << "[BakedGI] Probe " << probe << " offset clamped to the 0.45 spacing sphere" << std::endl;
                        }
                    }
                    if (!canEdit)
                        ImGui::EndDisabled();
                    if (ImGui::Button("Save Probe Offsets"))
                        gi.SaveProbeLayout(m_Model.GetSourcePath());
                    ImGui::SameLine();
                    if (ImGui::Button("Reload Probe Offsets"))
                    {
                        m_PendingGIProbeBake = true;
                        m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::LoadFromDisk;
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Reset Probe Offsets"))
                    {
                        m_PendingGIProbeBake = true;
                        m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::Zero;
                    }
                    ImGui::Text("Offsets: %u non-zero%s",
                                gi.CountNonZeroProbeOffsets(),
                                gi.HasUnsavedProbeOffsets() ? " (unsaved)" : "");
                }

                ImGui::SetNextItemWidth(180.f);
                ImGui::SliderFloat("Active Radius (m)", &m_BakedGIActiveRadius, 0.5f, 20.0f, "%.2f");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Sphere around the camera. Active Region paints these probes orange.\n"
                                      "The list caps at 4096 probes and keeps the closest ones.");
                ImGui::Checkbox("Frustum", &m_BakedGIActiveFrustum);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Also require the camera frustum, expanded by 1.5 probe spacings.\n"
                                      "The radius test still applies.");
                ImGui::InputInt("Rebake Probe Index", &m_RebakeProbeIndex);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Probe index for \"Rebake Probe\".\n"
                                      "Index = x + y*dimX + z*dimX*dimY.\n"
                                      "Read nearby indices from Placement with Probe Index Labels.");
                {
                    const bool canPartial = m_Renderer.GetBakedGI().IsValid();
                    if (!canPartial)
                        ImGui::BeginDisabled();
                    if (ImGui::Button("Rebake Probe"))
                        m_PendingPartialGIBake = true;
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("Rebake visibility, sky, and every sun hour for one probe.\n"
                                          "Every other probe is left unchanged.\n"
                                          "Needs a completed full bake.");
                    if (!canPartial)
                        ImGui::EndDisabled();
                }

                // --- Photon map: first-bounce sun deposits (debug-first) ---
                // The transport bake reads nothing from this map. It exists so
                // the "Photon Map" view can show where the sun's first-bounce
                // flux lands for ONE hour state, before any decision to replace
                // the gather's direct term with a photon gather.
                ImGui::Separator();
                ImGui::Text("Photon Map (first bounce)");
                {
                    const BakedGI& pgi = m_Renderer.GetBakedGI();

                    ImGui::SetNextItemWidth(180.f);
                    ImGui::SliderInt("Photon Sun State", &m_PhotonSunState, 0,
                                     (int)BakedGI::kSunStates - 1, "state %d");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("The hour state the next \"Bake Photon Map\" emits toward.\n"
                                          "Hour = 6 + 0.75 x state (TRUE SOLAR TIME, the equinox arc the\n"
                                          "17-state table bakes), so state 8 is noon. The emission direction\n"
                                          "comes from the state, exactly like the bake's sun pass.");

                    ImGui::SetNextItemWidth(180.f);
                    ImGui::SliderInt("Photon Rays / Axis", &m_PhotonRays, 64, 2048, "%d");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Emission grid resolution per axis; the total is the square.\n"
                                          "Each ray carries an equal share of the quad's flux, so more rays\n"
                                          "mean denser deposits and less cap pressure, never more flux.\n"
                                          "512 x 512 = 262,144 rays is the default; Sponza-scale scenes\n"
                                          "hold a few deposits per probe cell at that count.");

                    ImGui::BeginDisabled(!pgi.IsValid());
                    if (ImGui::Button("Bake Photon Map"))
                        m_PendingPhotonBake = true;
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("Emit first-bounce sun photons for the selected hour state.\n"
                                          "One parallel-ray grid leaves a quad covering the scene's sun-side\n"
                                          "projection; every first frontface hit is sunlit BY CONSTRUCTION\n"
                                          "(no shadow ray) and deposits albedo x quadArea / N of flux under\n"
                                          "the unit-delta convention. Needs a valid probe bake first — the\n"
                                          "deposit grid keys on the probe grid. Debug only: the transport\n"
                                          "bake is untouched.");

                    if (pgi.HasPhotonMap())
                    {
                        const float hour = BakedGI::kSunStateHour0
                                         + BakedGI::kSunStateStepHours * (float)pgi.GetPhotonSunState();
                        ImGui::Text("Resident map: state %u (hour %.2f), %u deposits, %u dropped,",
                                    pgi.GetPhotonSunState(), hour,
                                    pgi.GetPhotonTotal(), pgi.GetPhotonDropped());
                        ImGui::Text("%u / %u cells covered", pgi.GetPhotonCellsCovered(),
                                    pgi.GetProbeCount());
                    }
                    else
                    {
                        ImGui::TextDisabled("No photon map. Bake the probes, then bake the map.");
                    }
                }

                // --- Diagnostic: pair the sun's RNG seed with the dominant bin ---
                // The bake seeds from the direction index, so the sun pass (dir 0)
                // Ray-debug tool: re-trace ONE probe and print the evidence.
                ImGui::InputInt("Ray Debug Probe", &m_RayDebugProbeIndex);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Probe index for the ray-debug dump.\n"
                                      "Index = x + y*dimX + z*dimX*dimY, clamped to the grid.\n"
                                      "Do not derive this by hand: read it off Placement with\n"
                                      "Probe Index Labels enabled.\n"
                                      "The dump re-traces the 64 gather rays of this probe's selected\n"
                                      "delta source and prints the 64-ray ranking and a self-check\n"
                                      "that compares the re-trace with the stored record.\n"
                                      "The Ray Fan debug view draws the same probe, so the picture and\n"
                                      "the text always describe one probe.\n"
                                      "Classify Rays draws this probe's 32 validation rays live.");

                // --- WHICH BAKED TABLE the next dump replays ---
                // Two entries, and the index IS BakedGI::RayDebugSource, so the
                // three spellings of the value cannot drift. The selection is read
                // only here, by the dump; the Ray Fan and the Cage Trace write their
                // labels from BakedGI's RECORDED source, so a change here can never
                // relabel records that already exist.
                const char* rayDebugSources[] = { "Sun", "Sky" };
                ImGui::SetNextItemWidth(180.f);
                ImGui::Combo("Ray Debug Source", &m_BakedGIRayDebugSource,
                             rayDebugSources, IM_ARRAYSIZE(rayDebugSources));
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Which baked response table the next dump replays. It applies to the\n"
                                      "next \"Dump Probe Ray Debug\" and to nothing else — no re-bake.\n"
                                      "Sun: ONE hour state of the SUN table (17 records for each probe),\n"
                                      "traced toward that state's own direction. This is the original tool.\n"
                                      "Sky: ALL 16 fibonacci bins of the SKY quadrature table (16 records\n"
                                      "for each probe), each traced toward its own direction with the sky\n"
                                      "feedback at the hit. One dump therefore fills every record group, and\n"
                                      "the Ray Fan can then show any bin with no further dump.\n"
                                      "The record channels, the self-check and the Ray Fan then all name\n"
                                      "the source that was recorded, so a sky record is never labelled sun.");
                if (m_BakedGIRayDebugSource == (int)BakedGI::RayDebugSource::Sky)
                {
                    // No bin control here any more. ONE sky dump records ALL sixteen
                    // bins, so "which bin to dump" is not a question. The bin that is
                    // shown is chosen in the Ray Fan section, where the records it
                    // names are on screen. A second control here would be a second
                    // value for one fact, and the two could disagree.
                    ImGui::TextDisabled("  One dump records all %u sky bins; pick the one to show "
                                        "in the Ray Fan section.",
                                        (unsigned)BakedGI::kDirections);
                }

                if (ImGui::Button("Dump Probe Ray Debug"))
                    m_PendingRayDebug = true;
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Re-traces one probe's gather rays and prints the readout to the console.\n"
                                      "Debug only, on demand — no per-frame cost. See the log section\n"
                                      "[BakedGI RayDebug].\n"
                                      "SUN: one hour state, so one record group. SKY: all 16 bins in the\n"
                                      "same dispatch, so this click costs about 16x the GPU work and then\n"
                                      "records every bin for browsing.");
                // The selection above and the buffer below are two different facts.
                // Say so when they differ, instead of leaving a label that describes
                // a source the resident records were not traced from.
                //
                // The sky BIN is not part of this test any more: a SKY dump records
                // every bin, so a moved bin describes records that ARE in the buffer.
                // The bin browser writes BakedGI directly, so there is no second value
                // to compare.
                {
                    const BakedGI& selGI = m_Renderer.GetBakedGI();
                    if (selGI.HasRayDebugBuffer())
                    {
                        const bool selSky = (m_BakedGIRayDebugSource == (int)BakedGI::RayDebugSource::Sky);
                        const bool recSky = (selGI.GetRayDebugSource() == BakedGI::RayDebugSource::Sky);
                        if (selSky != recSky)
                        {
                            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                            ImGui::TextWrapped("The buffer still holds the %s record. Press Dump Probe Ray "
                                               "Debug to record the selected source.",
                                               recSky ? "SKY" : "SUN");
                            ImGui::PopStyleColor();
                        }
                    }
                }

                ImGui::Separator();

                // The 16 sun-direction boxes are the Ray Fan's DeltaDirections
                // channel: the same 16 boxes and the same weight ramp, at the one
                // cell the fan is already at.
                // Probe debug views. The table SKIPS views 3 and 4, which draw
                // nothing: 3 was the Sky Visibility view, retired with its
                // SkyVisSH data source (2026-11-06), and 4 was never a view.
                // The shader, the renderer and every `m_BakedGIDebugView == N`
                // test below name a view by number, so the numbers 5..12 must
                // not move down to fill the gap.
                struct ProbeViewEntry { const char* label; int view; };
                static constexpr ProbeViewEntry kProbeViews[] = {
                    { "Off",                    0 },
                    { "Placement",              1 },
                    { "Lit Irradiance",         2 },
                    { "Lit Sky Source",         5 },
                    { "Lit Sun Source",         6 },
                    { "Ray Fan",                7 },
                    { "Efb Contribution",       8 },
                    { "Cage Trace",             9 },
                    { "Photon Map",            10 },
                    { "Chebyshev Visibility",  11 },
                    { "Active Region",         12 },
                    { "Classify Rays",         13 },
                };
                constexpr int kProbeViewCount = (int)IM_ARRAYSIZE(kProbeViews);

                // An unknown number shows Off and is coerced to Off, so a stale
                // value never lands on a live view.
                int viewEntry = 0;
                for (int i = 0; i < kProbeViewCount; ++i)
                    if (kProbeViews[i].view == m_BakedGIDebugView)
                    {
                        viewEntry = i;
                        break;
                    }
                if (kProbeViews[viewEntry].view != m_BakedGIDebugView)
                {
                    viewEntry = 0;
                    m_BakedGIDebugView = kProbeViews[viewEntry].view;
                }

                if (ProbeMethodActive())
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.75f, 0.30f, 1.0f));
                    ImGui::TextWrapped("%s", kMethod3WordingCaveat);
                    ImGui::PopStyleColor();
                }
                ImGui::SetNextItemWidth(180.f);
                if (ImGui::BeginCombo("Probe Debug View", kProbeViews[viewEntry].label))
                {
                    for (int i = 0; i < kProbeViewCount; ++i)
                        if (ImGui::Selectable(kProbeViews[i].label, i == viewEntry))
                            m_BakedGIDebugView = kProbeViews[i].view;
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Post-composite overlay, depth-tested against the GBuffer.\n"
                                      "Placement: cube per cell.\n"
                                      "Green = valid (fewer than 25% of 32 stable rays hit a backface).\n"
                                      "Red = dead backface.\n"
                                      "Active Region: the same cubes. Orange (slightly larger) marks the probes\n"
                                      "inside the radius around the camera. The rest keep the Placement colours.\n"
                                      "A red cube inside the radius has a valid face neighbour whose irradiance\n"
                                      "differs by the gap ratio (default 20:1). The check runs only on in-radius probes.\n"
                                      "Frustum also requires the camera frustum expanded by 1.5 spacings.\n"
                                      "Lit Irradiance: SH ball per probe — each sphere point evaluates the probe's lit SH9 at its own normal (directional structure of the baked+lit field).\n"
                                      "Lit Sky / Lit Sun Source: same ball reading the update-pass SPLIT buffers —\n"
                                      "sky = sky bounces + occluded sky direct (V-gated), sun = sun bounces only (direct sun never enters probes).\n"
                                      "The three lit views always sum: total = sky + sun.\n"
                                      "Ray Fan: the 64 gather rays of ONE delta record of one probe (the Ray Debug Probe above), as thin boxes.\n"
                                      "  The record is the one the last dump replayed: the sun hour state (Ray Debug Source Sun) or\n"
                                      "  one of the 16 fibonacci sky bins (Ray Debug Source Sky, which records ALL 16 in one\n"
                                      "  dump). The line under the channel combo names the record on screen.\n"
                                      "It draws the records of the LAST dump, so press \"Dump Probe Ray Debug\" first and again after a rebuild.\n"
                                      "Its DeltaDirections channel swaps the geometry: the 16 sky-quadrature directions of that same\n"
                                      "probe, grayscale by the weight in the sun fold (uniform, so all white), plus one thicker ORANGE\n"
                                      "box along the REAL sun. In Ray Debug Source Sky the DISPLAYED bin is thicker and CYAN, so the bin\n"
                                      "the records describe is identifiable. That channel reads no record, so it works before any dump.\n"
                                      "Its VHit Ray channel swaps the geometry to the SECONDARY ray of each shaded gather ray: one thin\n"
                                      "segment from that ray's hit toward the active delta direction. CYAN = open (Vhit 1, drawn to the\n"
                                      "length cap), RED = blocked (Vhit 0, ends at the recorded first RT hit). A cyan line that crosses\n"
                                      "visible geometry exposes a mismatch between the RT scene and the raster scene.\n"
                                      "Efb Contribution: SH ball per probe of the SERIES-FEEDBACK contribution — the selected\n"
                                      "bake term's response ball minus term 1's (the no-feedback baseline), so it is exactly what\n"
                                      "the Efb term added, and where. The ball's DC reads as the feedback's share of that term's\n"
                                      "transport. Term 1 is black by construction: the bake gates feedback off there. Needs a bake\n"
                                      "from the dispatch path; a Probes/ cache load has no per-term tables and draws nothing.\n"
                                      "Cage Trace: ONE probe (the Ray Debug Probe above). It derives the chain — the record\n"
                                      "group on screen (the sun hour state, or the displayed sky bin), that record's largest\n"
                                      "FEEDBACK-DOMINATED ray (a shaded ray whose Efb term\n"
                                      "beats its NdotD*Vhit term), a line from the probe to that ray's hit, and the 8 trilinear\n"
                                      "cage probes the bake's feedback gather actually sampled at that hit. GREEN = the largest\n"
                                      "share of the gather, AMBER = middle, RED = smallest or a member the backface test culled.\n"
                                      "The dim wireframe is the trilinear cell of the PUSHED read point (hit + n*0.1*spacing);\n"
                                      "a cage face swapped for another cell means the push crossed that box. X-RAY: this view\n"
                                      "skips the depth test. Needs a bake AND a dump — press \"Dump Probe Ray Debug\" first.\n"
                                      "Photon Map: one small cube per first-bounce sun deposit of the RESIDENT map (press\n"
                                      "\"Bake Photon Map\" first; a re-bake voids the map). Dot spacing = deposit density, so\n"
                                      "the view answers where the sun's flux lands and how dense the coverage is. Colour = the\n"
                                      "deposit's diffuse albedo (power x rays / quadArea — physical, no gain), so a dot that\n"
                                      "disagrees with the surface under it is a placement defect. Deposits sit ON surfaces, so\n"
                                      "the depth test keeps each cube's front half. Needs a bake; the hour state is the one\n"
                                      "the map was baked for, named under the button.\n"
                                      "Chebyshev Visibility: the depth-moment maps as one ball per probe, sampled by the\n"
                                      "runtime fetch's OWN bilinear (the exact gating input, seam-correct). Invalid probes\n"
                                      "are red balls. Cycle the three channels with the combo below: Mean (white = the\n"
                                      "2x-spacing sky clamp, black = contact geometry — sky is the reference maximum,\n"
                                      "inverted vs Adria's 3x ramp on purpose), Variance (bright = the mixed-depth texels\n"
                                      "that soften the rejection — the penumbra signal), Chebyshev at 1x spacing (the\n"
                                      "weight a receiver one spacing away would get: the leak-hunting channel — a\n"
                                      "corner-band or seam artifact reads as an unexpected bright direction).\n"
                                      "Classify Rays: the 32 validation rays of ONE probe (the Ray Debug Probe above).\n"
                                      "RED = backface hit (normal points along the ray). GREEN = miss or frontface.\n"
                                      "DEAD_BACKFACE when at least 8 of the 32 rays are red. Live retrace, no dump.\n"
                                      "X-RAY: this view skips the depth test.");

                if (m_BakedGIDebugView == 1)
                {
                    ImGui::Checkbox("Probe Index Labels", &m_ProbeIndexLabels);
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Print the probe index on nearby Placement cubes.\n"
                                          "Uses Active Radius. Digits are black so they stay readable\n"
                                          "on the green and red Placement cubes.\n"
                                          "Keeps the closest 256 probes so the overlay stays readable.");
                    ImGui::Text("%u nearby probe labels", m_Renderer.GetBakedGI().GetProbeIndexLabelCount());
                }

                if (m_BakedGIDebugView == 12)
                {
                    const BakedGI& regionGI = m_Renderer.GetBakedGI();
                    ImGui::Text("%u probes in the active list (orange)", regionGI.GetActiveProbeCount());
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("The radius and the Frustum checkbox sit above, next to\n"
                                          "\"Rebake Probe\".");
                    ImGui::SetNextItemWidth(180.f);
                    ImGui::SliderFloat("Gap Ratio", &m_BakedGIIrradianceGapRatio, 2.0f, 100.0f, "%.0f:1");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Active Region paints an in-radius probe red when a valid\n"
                                          "face neighbour's irradiance differs by at least this ratio.\n"
                                          "Irradiance is lit SH9 DC plus this probe's own sky ambient.");
                    if (m_BakedGIIrradianceGapRatio < 2.0f)
                        m_BakedGIIrradianceGapRatio = 2.0f;
                }

                if (m_BakedGIDebugView == 13)
                {
                    ImGui::Text("Probe %d: red = backface hit, green = miss or frontface",
                                std::max(0, m_RayDebugProbeIndex));
                    ImGui::TextDisabled("DEAD_BACKFACE when at least 8 of the 32 rays are red");
                    ImGui::SliderFloat("Ray Length (spacings)", &m_BakedGIRayDebugLength, 0.5f, 32.0f, "%.1f");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Length cap in probe spacings. A hit shorter than the cap draws\n"
                                          "at its true distance. A longer hit and a miss draw at the cap.");
                }

                if (m_BakedGIDebugView == 11)
                {
                    // Chebyshev Visibility colour channel — the Ray Fan channel
                    // pattern: one combo, one int member, one FrameConstants
                    // uint the shader branches on.
                    const char* momentsChannels[] = { "Mean (M1)", "Variance", "Chebyshev @ 1x" };
                    ImGui::SetNextItemWidth(180.f);
                    ImGui::Combo("Moments Channel", &m_BakedGIMomentsChannel, momentsChannels,
                                 IM_ARRAYSIZE(momentsChannels));
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Mean: M1 / (2 x spacing), no clamp — the bake's sky clamp IS 2x\n"
                                          "spacing, so white means open sky and black means contact geometry.\n"
                                          "Variance: (M2 - M1^2) / spacing^2, saturated — grey is one clean\n"
                                          "depth, bright is a texel mixing depths (window frames, foliage),\n"
                                          "which is what softens the Chebyshev rejection into a penumbra.\n"
                                          "Chebyshev @ 1x: the cubed one-sided bound the fetch evaluates at\n"
                                          "one spacing of receiver distance. Bright = the probe stays a\n"
                                          "strong contributor to a receiver there; an unexpected bright\n"
                                          "direction at a wall or seam is a leak.");
                }

                if (m_BakedGIDebugView == 2 || m_BakedGIDebugView == 5 || m_BakedGIDebugView == 6 ||
                    m_BakedGIDebugView == 8)
                {
                    ImGui::SliderFloat("Lit Gain", &m_BakedGIDebugScale, 0.1f, 10.0f, "%.2f");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Gain on the DC-normalized ball shading: the probe's mean irradiance\n"
                                          "maps to ~1.0 x gain, band structure swings around it. Same normalization\n"
                                          "reference (the total buffer's DC) for the Irradiance / Sky / Sun views.\n"
                                          "The Efb Contribution view normalizes by the SELECTED term's own ball DC\n"
                                          "instead, so its DC reads as the feedback's share of that term's transport.");
                }

                if (m_BakedGIDebugView == 8)
                {
                    // Efb Contribution: which bake term to show. The bake runs
                    // exactly kBakeIterations terms and the capture stores a ball
                    // for each, so the combo's entry count is that constant — the
                    // static_assert in the constants block above is what keeps the
                    // two in step. The label is 1-based and the member 0-based:
                    // the field is called "iteration" in the bake (0 = no
                    // feedback, BakedGI_Bake.hlsl:236), and a "Term 0" label on a
                    // view that cannot draw anything would invite the reader to
                    // think it is broken.
                    const char* efbIters[] = { "1", "2", "3" };
                    ImGui::SetNextItemWidth(180.f);
                    ImGui::Combo("Iteration", &m_BakedGIEfbIter, efbIters, IM_ARRAYSIZE(efbIters));
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Which bake term's series-feedback (Efb) contribution to show.\n"
                                          "The bake runs 3 terms (%u = kBakeIterations, 3 series bounces).\n"
                                          "1: feedback is GATED OFF, so this view is black by construction —\n"
                                          "   a check that the gate works, not an empty view.\n"
                                          "2: the first feedback term, and 3: the last (the converged one).\n"
                                          "The baseline is always term 1, so the ball is what the feedback added.",
                                          (unsigned)BakedGI::kBakeIterations);

                    // Which delta direction the ball covers. Entry 0 is "All" and
                    // maps to the member's -1, so the combo index IS the direction
                    // + 1 — one binding, no translation table. The list is
                    // BakedGI::kDirections + 1 entries; the fill helper clamps, so
                    // a mismatch can never publish a direction that does not exist.
                    const char* efbDirs[] = { "All (16-dir fold)", "0", "1", "2", "3", "4", "5", "6", "7",
                                              "8", "9", "10", "11", "12", "13", "14", "15" };
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(180.f);
                    ImGui::Combo("Direction", &m_BakedGIEfbDir, efbDirs, IM_ARRAYSIZE(efbDirs));
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Which delta direction the ball covers.\n"
                                          "\"All\" folds all 16 into the ball — the summed view.\n"
                                          "A single direction reads that ONE direction of the two transport\n"
                                          "tables instead, so its own colour is not averaged against 15\n"
                                          "others. Use it when a per-direction tint (a red bounce, say) is\n"
                                          "swamped by the fold: red on 1 of 16 directions stays invisible.\n"
                                          "Both modes normalise by the selected term's own DC (that\n"
                                          "direction's DC in single mode), so the ball keeps one reading:\n"
                                          "DC(diff)/DC(term) cannot exceed 1, the contribution being\n"
                                          "non-negative and additive.");

                    const BakedGI& efbGI = m_Renderer.GetBakedGI();
                    if (!efbGI.HasEfbBalls())
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                        ImGui::TextWrapped("No per-term capture. Press \"Rebuild GI Probes\": the response "
                                           "balls are folded on the bake's dispatch path, and a Probes/ cache "
                                           "load restores only the final table.");
                        ImGui::PopStyleColor();
                    }
                    else if (m_BakedGIEfbIter == 0)
                    {
                        ImGui::TextDisabled("Term 1 has no feedback term (the bake gates it off), so every ball "
                                            "here is black by construction.");
                    }
                }

                if (m_BakedGIDebugView == 7)
                {
                    // Ray Fan: same probe as the text dump, so the two reads agree.
                    // The DeltaDirections entry must stay at index
                    // BakedGI::kRayFanChannelDeltaDirs and VHit Ray at
                    // BakedGI::kRayFanChannelVHitRay: the renderer reads the channel
                    // to choose the instance count, and the shader reads it to choose
                    // the geometry. Three places, one value.
                    const char* rayFanChannels[] = { "Status", "Albedo", "NdotD", "Vhit", "Efb",
                                                     "Hit Distance", "Direct vs Efb", "DeltaDirections",
                                                     "VHit Ray" };
                    if (ProbeMethodActive())
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.75f, 0.30f, 1.0f));
                        ImGui::TextWrapped("%s", kMethod3WordingCaveat);
                        ImGui::PopStyleColor();
                    }
                    ImGui::SetNextItemWidth(180.f);
                    ImGui::Combo("Ray Fan Channel", &m_BakedGIRayDebugChannel, rayFanChannels, IM_ARRAYSIZE(rayFanChannels));
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Colour of each box. Channels 0..6 colour the 64 gather rays of the\n"
                                          "RECORDED delta source (see the line below): the sun hour state for\n"
                                          "source SUN, the DISPLAYED fibonacci sky bin for source SKY.\n"
                                          "Status: grey = sky miss, blue = backface reject, orange = shaded.\n"
                                          "NdotD: cos(hit normal, the SELECTED delta direction) drawn straight —\n"
                                          "1 is white, 0 is black. That direction is the sun at the replayed\n"
                                          "hour state, or the displayed fibonacci bin.\n"
                                          "Albedo / Vhit / Efb: the record fields.\n"
                                          "Hit Distance: log ramp, sky miss near black.\n"
                                          "Direct vs Efb: green = NdotD*Vhit dominates, red = Efb dominates.\n"
                                          "DeltaDirections: swaps the geometry — the 16 sky-quadrature\n"
                                          "directions of the same probe, one box each, drawn with the NdotD\n"
                                          "channel's straight grayscale on the fold weight divided by the\n"
                                          "largest of the 16 (uniform, so all white). One more box, thicker\n"
                                          "and ORANGE, points along the REAL sun: the angle between it and the\n"
                                          "bin boxes is the fold's angular error. It does not draw with no\n"
                                          "sun, or with the sun below the horizon. In SKY source the DISPLAYED\n"
                                          "bin is drawn thicker and CYAN, so the bin the records describe is\n"
                                          "identifiable. It reads no record, so it needs no dump.\n"
                                          "VHit Ray: swaps the geometry to the SECONDARY visibility ray of\n"
                                          "each shaded gather ray — the shadow ray that produces Vhit. One\n"
                                          "thin segment for each record with NdotD > 0, from that ray's hit\n"
                                          "toward the active delta direction W of the record on screen.\n"
                                          "CYAN = the ray is OPEN: nothing blocked it, so Vhit is 1 and the\n"
                                          "segment runs to the Ray Length cap. A cyan line that crosses\n"
                                          "visible ceiling or wall geometry is the defect this channel\n"
                                          "exists for: the RT scene and the raster scene disagree there.\n"
                                          "RED = the ray is BLOCKED: Vhit is 0 and the segment ends at the\n"
                                          "recorded first RT hit (its distance, instance and primitive are\n"
                                          "in the text readout, step 2d). Records with no secondary ray\n"
                                          "draw nothing. Needs a dump, and it follows the Sky Bin browser\n"
                                          "with no new dump.");

                    // DeltaDirections is the one channel that draws fixed-length
                    // bin boxes and reads no record, so it takes the treatment its
                    // geometry needs: no Sky Bin browser, no Ray Length slider and no
                    // invalid-probe dim. Channels 0..6 and 8 read records; they need
                    // a dump and they follow the Sky Bin browser.
                    const bool deltaDirs =
                        ((uint32_t)m_BakedGIRayDebugChannel == BakedGI::kRayFanChannelDeltaDirs);
                    const bool binGeometry = deltaDirs;
                    // WHICH RECORD the fan draws. The SOURCE and the PROBE come from
                    // the DUMP: the records in the buffer were traced from the source
                    // the dump used, and a label that followed the combo would rename
                    // them. The sky BIN is different — a SKY dump recorded every bin,
                    // so the bin is the displayed group and the browser below owns it.
                    const BakedGI& fanGI = m_Renderer.GetBakedGI();
                    const bool fanSky = (fanGI.GetRayDebugSource() == BakedGI::RayDebugSource::Sky);
                    const char* fanSourceName = BakedGI::RayDebugSourceName(fanGI.GetRayDebugSource());
                    if (fanSky)
                    {
                        ImGui::Text("Ray Fan: probe %u, source %s, sky bin %u of %u (displayed)",
                                    fanGI.GetRayDebugProbe(), fanSourceName,
                                    fanGI.GetRayDebugSkyDirection(), BakedGI::kDirections);
                    }
                    else
                    {
                        ImGui::Text("Ray Fan: probe %u, source %s, sun hour state %u (hour %.2f)",
                                    fanGI.GetRayDebugProbe(), fanSourceName,
                                    fanGI.GetRayDebugSunState(),
                                    BakedGI::kSunStateHour0 +
                                        BakedGI::kSunStateStepHours * (float)fanGI.GetRayDebugSunState());
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("The records on screen belong to this probe and this source.\n"
                                          "SUN: the dump replayed the first of the two hour states the fold\n"
                                          "interpolates, so every drawn ray belongs to a bake the current\n"
                                          "hour reads.\n"
                                          "SKY: ONE dump recorded ALL %u fibonacci bins, each traced toward\n"
                                          "its own direction with the sky feedback at the hit. The bin named\n"
                                          "here is the one ON DISPLAY, and the Sky Bin control moves it with\n"
                                          "no dump and no wait.\n"
                                          "Press \"Dump Probe Ray Debug\" after a bake or a source change.",
                                          (unsigned)BakedGI::kDirections);

                    // --- Sky Bin browser (SKY source, record channels only) ---
                    // Every sky bin is already in the buffer, so this control is a
                    // pure view switch. SetRayDebugSkyDirection touches CPU state and
                    // nothing else: no dispatch, no readback, no Map, no wait, and no
                    // bake. The channels, the labels, the DeltaDirections cyan marker
                    // and the Cage Trace pool all read the same one value, so the
                    // number here and the rays on screen cannot disagree.
                    //
                    // DeltaDirections needs no browser: it draws the bins themselves.
                    // It DOES follow this value for the cyan marker, so that channel
                    // shows the number read-only below.
                    if (fanSky && !binGeometry)
                    {
                        const uint32_t shownBin = fanGI.GetRayDebugSkyDirection();
                        int bin = (shownBin < BakedGI::kDirections) ? (int)shownBin : 0;
                        bool moved = false;
                        ImGui::SetNextItemWidth(140.f);
                        if (ImGui::SliderInt("Sky Bin", &bin, 0, (int)BakedGI::kDirections - 1))
                            moved = true;
                        if (ImGui::IsItemHovered())
                            ImGui::SetTooltip("Which recorded sky bin the 64 rays belong to, 0..%d.\n"
                                              "ALL bins were recorded by the last dump, so this only changes\n"
                                              "which group is read: no dump, no GPU wait, no re-bake.\n"
                                              "The label above, the channels, the self-check readout and the\n"
                                              "Cage Trace pool follow it, and the DeltaDirections channel\n"
                                              "moves its thicker CYAN box to the same bin.\n"
                                              "Direction = BakedGIDeltaDirection(bin) in BakedGI.hlsli:\n"
                                              "y = (bin+0.5)/16, phi = bin*2.39996323 (golden angle),\n"
                                              "r = sqrt(1-y*y).",
                                              (int)BakedGI::kDirections - 1);
                        ImGui::SameLine();
                        if (ImGui::Button("Prev##skybin"))
                        {
                            bin = (bin + (int)BakedGI::kDirections - 1) % (int)BakedGI::kDirections;
                            moved = true;
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Next##skybin"))
                        {
                            bin = (bin + 1) % (int)BakedGI::kDirections;
                            moved = true;
                        }
                        if (moved)
                        {
                            // Read the bin back from BakedGI for the member and for
                            // the label: the setter can refuse, and a label must never
                            // describe a state the buffer is not in.
                            m_Renderer.GetBakedGI().SetRayDebugSkyDirection((uint32_t)bin);
                            m_BakedGIRayDebugSkyDir = (int)fanGI.GetRayDebugSkyDirection();
                            // Publish at once, so the frame after this one draws the
                            // new group and the new cyan bin.
                            FillRayDebugConstants();
                        }
                        const uint32_t shownNow = fanGI.GetRayDebugSkyDirection();
                        const DirectX::XMFLOAT3 sd =
                            BakedGI::DeltaDirection((shownNow < BakedGI::kDirections) ? shownNow : 0u);
                        ImGui::TextDisabled("  bin %u of %u, direction (%.4f, %.4f, %.4f) — no dump needed",
                                            shownNow, (unsigned)BakedGI::kDirections, sd.x, sd.y, sd.z);
                    }
                    else if (fanSky && deltaDirs)
                    {
                        const uint32_t shownBin = fanGI.GetRayDebugSkyDirection();
                        ImGui::TextDisabled("  the CYAN bin box follows the displayed sky bin (%u); set it in "
                                            "a record channel",
                                            shownBin);
                    }

                    // Both widgets below describe the RECORD channels only.
                    // DeltaDirections reads no record and draws fixed-length boxes,
                    // so neither applies. Offering a ray-length slider that changes
                    // nothing is the kind of dead control this panel has been
                    // shedding, and it would also suggest the 16 boxes are rays.
                    if (!binGeometry)
                    {
                        // The dump zeroes an invalid probe's stored table, so the
                        // channels that read that table are degenerate. The fan dims
                        // them (BAKED_GI_RAYFAN_INVALID_DIM). Say which ones here too.
                        if (fanGI.HasRayDebugBuffer() && fanGI.GetRayDebugKnownInvalid())
                        {
                            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                            ImGui::TextWrapped("Warning: the dumped probe is INVALID. Channels 4 "
                                               "(Efb) and 6 (Direct vs Efb) are degenerate and drawn "
                                               "dimmed.");
                            ImGui::PopStyleColor();
                        }

                        ImGui::SliderFloat("Ray Length (spacings)", &m_BakedGIRayDebugLength, 0.5f, 32.0f, "%.1f");
                        if (ImGui::IsItemHovered())
                            ImGui::SetTooltip("Ray length cap in probe spacings. A hit shorter than the cap draws\n"
                                              "at its true distance; a longer hit and a sky miss draw at the cap.\n"
                                              "The VHit Ray channel uses it for its OPEN (cyan) segments: an open\n"
                                              "secondary ray has no hit to stop at, so it runs to the cap.\n"
                                              "The leak the fan is chasing spans about 6 spacings.");
                    }
                }

                if (m_BakedGIDebugView == 9)
                {
                    // Cage Trace. The panel says WHICH probe and WHICH ray will be
                    // traced. The probe is the dump's; the ray is either the
                    // shader's own argmax or a row of the pool below.
                    //
                    // The pool is the dump's OWN readback (BakedGI::GetRayCandidates),
                    // so its numbers are the trace's numbers rather than a second
                    // computation. Its lists cover every group: a SKY dump fills all
                    // 16, a SUN dump fills group 0 and leaves the rest empty. So the
                    // lookup is by the DISPLAYED group index, and moving the Sky Bin
                    // control re-lists at once, from the same readback.
                    const BakedGI& cageGI = m_Renderer.GetBakedGI();
                    if (!cageGI.IsValid())
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                        ImGui::TextWrapped("No bake. The trace reads the baked depth moments for the "
                                           "Chebyshev weight — press \"Rebuild GI Probes\".");
                        ImGui::PopStyleColor();
                    }
                    else if (!cageGI.HasRayDebugBuffer())
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                        ImGui::TextWrapped("No ray dump. Press \"Dump Probe Ray Debug\" above — the trace "
                                           "follows the dumped probe's records.");
                        ImGui::PopStyleColor();
                    }
                    else
                    {
                        // The DISPLAYED record GROUP is the pool that describes the
                        // trace: group 0 for the SUN source, the displayed bin's own
                        // group for the SKY source. One lookup, used by the label and
                        // by both pool reads below, so the panel cannot describe one
                        // group and read another. The Sky Bin browser moves this value
                        // and the label with it.
                        const uint32_t cageGroup = cageGI.GetRayDebugDir();
                        const bool cageSky = (cageGI.GetRayDebugSource() == BakedGI::RayDebugSource::Sky);
                        if (cageSky)
                        {
                            ImGui::Text("Cage Trace: probe %u, source SKY, displayed sky bin %u — picks from group %u",
                                        cageGI.GetRayDebugProbe(), cageGI.GetRayDebugSkyDirection(), cageGroup);
                        }
                        else
                        {
                            ImGui::Text("Cage Trace: probe %u, source SUN, hour state %u — picks from group %u",
                                        cageGI.GetRayDebugProbe(), cageGI.GetRayDebugSunState(), cageGroup);
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetTooltip("The probe and the source are the dump's own values. The record\n"
                                              "group is the DISPLAYED one: group 0 for SUN, the Sky Bin the Ray\n"
                                              "Fan shows for SKY, so this line and the trace describe one group\n"
                                              "and the Sky Bin control moves both. What the\n"
                                              "trace draws:\n"
                                              "  the probe -> hit segment, then the 8 trilinear cage probes the\n"
                                              "  bake's feedback gather actually sampled at that hit, then the\n"
                                              "  trilinear CELL of the pushed read point (hit + n*0.1*spacing) as a\n"
                                              "  dim wireframe — a cage face falling into another cell means that\n"
                                              "  push crossed the box.\n"
                                              "GREEN = the largest share of the 8-probe gather, AMBER = the middle,\n"
                                              "RED = the smallest or a backface-culled member (share 0). The ramp\n"
                                              "is scaled by the LARGEST share, so a collapsed cage still reads —\n"
                                              "the absolute level is the dump's readout, not this colour.\n"
                                              "X-RAY: the view skips the depth test.");

                        if (cageGI.GetRayCandidateDirs() == 0u)
                        {
                            // A ray-debug buffer exists, so a dump happened. The pool is
                            // filled by that dump's readout, so an empty one means the
                            // readout did not complete — not that the rule found nothing.
                            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.62f, 0.15f, 1.0f));
                            ImGui::TextWrapped("No picker pool: the last dump's readout did not complete "
                                               "(the readback could not be mapped), so the ray cannot be "
                                               "steered and the trace is the shader's own pick.");
                            ImGui::PopStyleColor();
                        }
                        else
                        {
                            const uint32_t dir = cageGroup;
                            const auto& pool = cageGI.GetRayCandidates(dir);

                            const BakedGI::RayCandidate* sel = nullptr;
                            for (const BakedGI::RayCandidate& c : pool)
                            {
                                if ((int)c.ray == m_BakedGIRayDebugRay) { sel = &c; break; }
                            }

                            char preview[192];
                            if (m_BakedGIRayDebugRay < 0)
                                snprintf(preview, sizeof(preview),
                                         "Auto - largest carried Efb (%zu in pool)", pool.size());
                            else if (sel)
                                snprintf(preview, sizeof(preview), "ray %u  efb %.3f  direct %.3f",
                                         sel->ray, sel->efbLum, sel->directLum);
                            else
                                snprintf(preview, sizeof(preview), "ray %d  (not in this pool)",
                                         m_BakedGIRayDebugRay);

                            ImGui::SetNextItemWidth(300.f);
                            if (ImGui::BeginCombo("Cage Ray", preview))
                            {
                                if (ImGui::Selectable("Auto - largest carried Efb", m_BakedGIRayDebugRay < 0))
                                    m_BakedGIRayDebugRay = -1;
                                for (const BakedGI::RayCandidate& c : pool)
                                {
                                    char label[192];
                                    snprintf(label, sizeof(label),
                                             "ray %2u   score %.3f   efb %.3f   direct %.3f   alb %.3f",
                                             c.ray, c.score, c.efbLum, c.directLum, c.albedoLum);
                                    if (ImGui::Selectable(label, (int)c.ray == m_BakedGIRayDebugRay))
                                        m_BakedGIRayDebugRay = (int)c.ray;
                                }
                                if (pool.empty())
                                    ImGui::TextDisabled("(no feedback-dominated ray here)");
                                ImGui::EndCombo();
                            }
                            if (ImGui::IsItemHovered())
                                ImGui::SetTooltip("Which gather ray of direction %u to trace. The pool is every SHADED\n"
                                                  "ray of that direction whose Efb term beats its NdotD*Vhit term —\n"
                                                  "\"direct < Efb\" — enumerated from the dump's own readback, so these\n"
                                                  "numbers ARE the record's.\n"
                                                  "score = luminance(diffAlbedo * Efb), the trace's ranking key: the\n"
                                                  "bake's band-0 coefficient is one constant times the ray's radiance,\n"
                                                  "and diffAlbedo stays inside the product because a ray onto a dark or\n"
                                                  "blue surface carries a large Efb and contributes almost nothing.\n"
                                                  "Auto leaves the pick to the shader's argmax, which is this list's\n"
                                                  "largest score. The rows are in RAY order; the printed step-2c table\n"
                                                  "is the score order of the same list.\n"
                                                  "The pick survives a dump on purpose (it keeps tracking one ray index\n"
                                                  "while the probe changes). A pick that is not in the current\n"
                                                  "direction's pool is drawn MAGENTA.", dir);
                        }

                        if (m_BakedGIRayDebugRay >= 0)
                        {
                            const auto& check = cageGI.GetRayCandidates(cageGroup);
                            bool inPool = false;
                            for (const BakedGI::RayCandidate& c : check)
                                if ((int)c.ray == m_BakedGIRayDebugRay) { inPool = true; break; }

                            if (!inPool)
                            {
                                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.87f, 0.18f, 0.87f, 1.0f));
                                ImGui::TextWrapped("ray %d is not in this direction's pool. The shader still "
                                                   "traces it when it is a shaded ray — the probe->hit segment "
                                                   "is then MAGENTA, marking that its hit is not an Efb "
                                                   "borrow. A sky miss or a backface reject draws nothing.",
                                                   m_BakedGIRayDebugRay);
                                ImGui::PopStyleColor();
                            }
                        }
                    }
                }

                bool leakMap = (m_FrameConstants.bakedGILeakDebug != 0);
                if (ImGui::Checkbox("Backface Leak Map", &leakMap))
                    m_FrameConstants.bakedGILeakDebug = leakMap ? 1u : 0u;
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Fullscreen map drawn over the tonemapped scene (sky passes through; probe views draw on top).\n"
                                      "Per surface: fraction of the trilinear probe blend coming from probes BEHIND the\n"
                                      "receiver's tangent plane — the wrong-side-of-wall leak that backface rejection would remove.\n"
                                      "Green = clean cage, red ramp = contamination, blue = no valid probes (dark-leak risk).");

                ImGui::Checkbox("Visibility Check (Chebyshev)", &m_BakedGIVisCheck);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("A/B the step-3 probe-fetch upgrade. Instant per-frame toggle — no re-bake needed.\n"
                                      "ON:  unified self-shadow bias + backface weight + Chebyshev occlusion from\n"
                                      "     the baked per-probe depth moments (wall/roof geometry rejects wrong-side\n"
                                      "     cage probes for that receiver only).\n"
                                      "OFF: plain validity-renormalized trilinear (the step-1 fetch).");

                const BakedGI& gi = m_Renderer.GetBakedGI();
                if (gi.IsValid())
                    ImGui::Text("Grid %ux%ux%u @ %.2fm  (%u probes)",
                                gi.GetDimX(), gi.GetDimY(), gi.GetDimZ(), gi.GetSpacing(), gi.GetProbeCount());
                else
                {
                    ImGui::TextDisabled("No bake yet");
                    // Probe method just became active without data — request
                    // the bake automatically (parity with scene-load auto-bake).
                    // The method-change half of this moved to the event handler
                    // right after the combo. What is left is the per-frame "no
                    // bake yet" net, and a pending request needs no guard because
                    // setting it twice is idempotent.
                    if (!wasGIEnabled)
                    {
                        m_PendingGIProbeBake = true;
                        m_PendingGIProbeOffsetMode = BakedGI::ProbeOffsetBakeMode::LoadFromDisk;
                    }
                }
            }
            else if (m_IndirectGIMethod == kIndirectMethodDDGI)
            {
                // Same label as the probe panel's control, and a DIFFERENT float.
                // PushID: see the note at the other copy.
                ImGui::PushID("ProbeSpacingDDGI");
                ImGui::SliderFloat("Probe Spacing", &m_DDGISpacing, 0.5f, 8.0f, "%.1f m");
                ImGui::PopID();
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Grid spacing used by the next \"Rebuild DDGI Grid\" (auto-grows to fit the probe cap).");

                if (ImGui::Button("Rebuild DDGI Grid"))
                    m_PendingDDGISetup = true;
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Re-fit the probe grid to the scene bounds and clear the atlas.\n"

                                      "The next frame starts a fresh temporal history.");

                const char* ddgiViews[] = { "Off", "Irradiance", "Probe States", "Depth" };
                ImGui::SetNextItemWidth(180.f);
                ImGui::Combo("DDGI Debug View", &m_DDGIDebugView, ddgiViews, IM_ARRAYSIZE(ddgiViews));
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Post-composite overlay, depth-tested against the GBuffer.\n"
                                      "Irradiance: one sphere per probe — each point samples the atlas at its own\n"
                                      "normal, so the directional structure of the field is visible.\n"
                                      "Probe States: sphere per probe; magenta marks an inactive (relocated out) probe.\n"
                                      "Depth: sphere per probe, shaded by the mean hit distance.");

                if (m_DDGIDebugView != 0)
                {
                    ImGui::SliderFloat("Debug Gain", &m_DDGIDebugScale, 0.1f, 10.0f, "%.2f");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Gain on the debug spheres. The irradiance view removes the stored gamma\n"
                                          "and divides by 2*PI before this gain is applied.");
                }

                const DDGI& ddgi = m_Renderer.GetDDGI();
                if (ddgi.IsValid())
                    ImGui::Text("Grid %ux%ux%u @ %.2fm  (%u probes, %u rays)",
                                ddgi.GetDimX(), ddgi.GetDimY(), ddgi.GetDimZ(), ddgi.GetSpacing(),
                                ddgi.GetProbeCount(), (uint32_t)DDGI::kRaysPerProbe);
                else
                {
                    ImGui::TextDisabled("No grid yet");
                    // DDGI just became active without a grid — fit one now
                    // (parity with the probe-method auto-bake above).
                    if (!wasGIEnabled)
                        m_PendingDDGISetup = true;
                }
            }
            else
            {
                ImGui::TextDisabled("SHaRC + reservoir debug: see sections below");
            }

            ImGui::Unindent();
        }
        else
        {
            m_FrameConstants.bakedGIMode            = 0u;
            m_FrameConstants.enableRestirGI = 0u;
            m_FrameConstants.ddgiMode      = 0u;
        }

        bool enableRestirDI = (m_FrameConstants.enableRestirDI != 0);
        if (ImGui::Checkbox("Enable ReSTIR DI (Local Lights)", &enableRestirDI))
        {
            m_FrameConstants.enableRestirDI = enableRestirDI ? 1 : 0;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Spatiotemporal reservoir resampling for local light direct illumination.\nWhen off, falls back to single-frame RIS (4 candidates).");

        if (enableRestirDI)
        {
            ImGui::Indent();
            const char* diDebugModes[] = {
                "Off",
                "Light Index",
                "M Count",
                "Weight (W)",
                "Visibility Age"
            };
            int diDebugMode = static_cast<int>(m_FrameConstants.restirDIDebugMode);
            ImGui::SetNextItemWidth(180.f);
            if (ImGui::Combo("DI Debug Vis", &diDebugMode, diDebugModes, IM_ARRAYSIZE(diDebugModes)))
            {
                m_FrameConstants.restirDIDebugMode = static_cast<uint32_t>(diDebugMode);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Visualize ReSTIR DI reservoir fields.\nOff = normal rendering.\nLight Index = selected light (normalized).\nM Count = history length.\nWeight (W) = unbiased RIS weight.\nVisibility Age = stale visibility counter.");
            ImGui::Unindent();
        }
        else
        {
            // Reset debug mode when DI is disabled
            m_FrameConstants.restirDIDebugMode = RESTIR_DI_DEBUG_OFF;
        }
        // NRD RELAX is available when either ReSTIR GI or ReSTIR DI is enabled
        const bool anyRestirActive = (m_FrameConstants.enableRestirGI != 0) || (m_FrameConstants.enableRestirDI != 0);
        if (anyRestirActive)
        {
            bool enableNrdRelax = (m_FrameConstants.enableNrdRelax != 0);
            if (ImGui::Checkbox("Enable NRD RELAX", &enableNrdRelax))
            {
                m_FrameConstants.enableNrdRelax = enableNrdRelax ? 1 : 0;
                m_FrameConstants.frameIndex = 0;
            }

            bool enableNrdValidation = (m_FrameConstants.enableNrdValidation != 0);
            if (!enableNrdRelax)
                ImGui::BeginDisabled();
            if (ImGui::Checkbox("NRD Validation Debug", &enableNrdValidation))
            {
                m_FrameConstants.enableNrdValidation = enableNrdValidation ? 1 : 0;
                m_FrameConstants.frameIndex = 0;
            }
            if (!enableNrdRelax)
                ImGui::EndDisabled();
        }
        if (m_FrameConstants.enableRestirGI != 0)
        {
            const char* sharcDebugModes[] = { "Off", "SHaRC Output", "Bounce Heatmap" };
            int sharcDebugMode = (int)m_FrameConstants.sharcDebug;
            ImGui::SetNextItemWidth(180.f);
            if (ImGui::Combo("Debug Vis Mode", &sharcDebugMode, sharcDebugModes, 3))
                m_FrameConstants.sharcDebug = (uint32_t)sharcDebugMode;
        }
    }

    // Shared Indirect GI options — apply to both path tracer and raster indirect GI
    //if (ImGui::CollapsingHeader("Tracing Options"))
    ImGui::SeparatorText("Tracing Options");
    {
        bool avoidCaustics = (m_FrameConstants.enableAvoidCaustics != 0);
        if (ImGui::Checkbox("Avoid Caustic Paths", &avoidCaustics))
        {
            m_FrameConstants.enableAvoidCaustics = avoidCaustics ? 1 : 0;
            m_FrameConstants.frameIndex = 0;
        }

        bool enableIndirectSpecular = (m_FrameConstants.enableIndirectSpecular != 0);
        if (ImGui::Checkbox("Enable Indirect Specular", &enableIndirectSpecular))
        {
            m_FrameConstants.enableIndirectSpecular = enableIndirectSpecular ? 1 : 0;
            m_FrameConstants.frameIndex = 0;
        }

        bool enableReservoirLobeCheck = (m_FrameConstants.enableReservoirLobeCheck != 0);
        if (ImGui::Checkbox("Reservoir Lobe Check (Temporal+Spatial)", &enableReservoirLobeCheck))
        {
            m_FrameConstants.enableReservoirLobeCheck = enableReservoirLobeCheck ? 1 : 0;
            m_FrameConstants.frameIndex = 0;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Lobe-matched target PDF, roughness-scaled Jacobian/history caps.\nDisable to compare against unguarded reuse.");

        if (ImGui::SliderFloat("RTR Rough Reuse Threshold", &m_FrameConstants.rtrRoughReuseThreshold, 0.3f, 1.0f, "%.2f"))
        {
            m_FrameConstants.frameIndex = 0;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Roughness above which specular pass reuses diffuse candidate ray\ninstead of tracing its own VNDF ray (Kajiya strategy).");
    }

    ImGui::SeparatorText("Reservoir Debug");
    {
        const bool supportsReservoirDebug =
            (m_UsePathTracer && (m_FrameConstants.enableRestir || m_FrameConstants.useRTXDI)) ||
            (!m_UsePathTracer && m_FrameConstants.enableRestirGI);

        if (!supportsReservoirDebug)
        {
            ImGui::BeginDisabled();
        }

        const char* reservoirDebugModes[] = {
            "Off",
            "Position",
            "Normal",
            "Radiance",
            "WeightSum",
            "Source PDF (Collect)",
            "Target PDF (Collect)",
            "Target Shape (Collect)",
            "Target PDF (Temporal)",
            "Target PDF (Spatial)",
            "W"
        };

        int debugMode = static_cast<int>(m_FrameConstants.restirReservoirDebugMode);
        if (ImGui::Combo("Reservoir Field", &debugMode, reservoirDebugModes, IM_ARRAYSIZE(reservoirDebugModes)))
        {
            m_FrameConstants.restirReservoirDebugMode = static_cast<uint32_t>(debugMode);
            m_FrameConstants.frameIndex = 0;
        }

        if (!supportsReservoirDebug)
        {
            ImGui::EndDisabled();
            ImGui::TextDisabled("Enable ReSTIR path tracing or Raster Indirect GI to view reservoir fields.");
        }
    }

    // Anti-Aliasing / Post-Processing mode
    ImGui::SeparatorText("Anti-Aliasing");
    {
        const char* aaModes[] = { "No AA", "Accumulation", "TAAU" };
        if (ImGui::Combo("AA Mode", &m_AntiAliasingMode, aaModes, IM_ARRAYSIZE(aaModes)))
        {
            m_TaaResetHistory = true;
            m_FrameConstants.frameIndex = 0;

            // Internal resolution must match output resolution when TAA is off
            // (no upscaler available). When TAA is re-enabled, restore the
            // upsampling-factor-derived resolution.
            const bool nowTaa = (m_AntiAliasingMode == AA_MODE_TAA);
            uint32_t newW = nowTaa ? std::max(320u, std::min((uint32_t)(m_OutputWidth  / m_TaaUpsamplingFactor), m_OutputWidth))  : m_OutputWidth;
            uint32_t newH = nowTaa ? std::max(180u, std::min((uint32_t)(m_OutputHeight / m_TaaUpsamplingFactor), m_OutputHeight)) : m_OutputHeight;
            if (newW != m_InternalWidth || newH != m_InternalHeight)
            {
                m_PendingResolutionChange = true;
                m_PendingInternalWidth  = newW;
                m_PendingInternalHeight = newH;
            }
        }
        if (ImGui::IsItemHovered())
        {
            const char* tooltips[] = {
                "No anti-aliasing. Single sample per pixel, no accumulation.",
                "Progressive accumulation. Path tracer converges over time when camera is still.",
                "Temporal Anti-Aliasing Upsample with sub-pixel jitter. TAA handles temporal accumulation."
            };
            ImGui::SetTooltip("%s", tooltips[m_AntiAliasingMode]);
        }

        // TAA-specific options (only enabled when AA mode is TAA)
        const bool isTaaMode = (m_AntiAliasingMode == AA_MODE_TAA);
        if (!isTaaMode)
            ImGui::BeginDisabled();

        float prevFactor = m_TaaUpsamplingFactor;
        if (ImGui::SliderFloat("Upsampling Factor", &m_TaaUpsamplingFactor, 1.0f, 4.0f, "%.1f"))
        {
            // Defer resource recreation to the start of the next frame
            // to avoid destroying GPU resources mid-frame (causes ImGui crash)
            uint32_t newW = std::max(320u, std::min((uint32_t)(m_OutputWidth / m_TaaUpsamplingFactor), m_OutputWidth));
            uint32_t newH = std::max(180u, std::min((uint32_t)(m_OutputHeight / m_TaaUpsamplingFactor), m_OutputHeight));
            if (newW != m_InternalWidth || newH != m_InternalHeight)
            {
                m_PendingResolutionChange = true;
                m_PendingInternalWidth = newW;
                m_PendingInternalHeight = newH;
            }
            m_TaaResetHistory = true;
        }
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("Internal render resolution: %ux%u (factor %.1fx)",
                m_InternalWidth, m_InternalHeight, m_TaaUpsamplingFactor);
        }

        ImGui::Text("Internal: %ux%u -> Output: %ux%u [Naive TSR]",
            m_InternalWidth, m_InternalHeight,
            m_OutputWidth, m_OutputHeight);

        if (!isTaaMode)
            ImGui::EndDisabled();

        // Debug info (collapsible, always available)
        if (ImGui::TreeNode("AA Debug"))
        {
            ImGui::Text("Mode: %s", aaModes[m_AntiAliasingMode]);
            ImGui::Text("Jitter: (%.4f, %.4f) px", m_FrameConstants.taaJitter.x, m_FrameConstants.taaJitter.y);
            if (isTaaMode)
            {
                uint32_t N = (uint32_t)std::max(8.0f, std::ceil(m_TaaUpsamplingFactor * m_TaaUpsamplingFactor));
                ImGui::Text("Halton sequence length: %u", N);
                ImGui::Text("TAA history index: %d", m_Renderer.IsTaaEnabled() ? 1 : 0);
            }
            ImGui::Text("Frame index: %u", m_FrameConstants.frameIndex);
            const char* accumState = "N/A";
            if (m_AntiAliasingMode == AA_MODE_NONE)          accumState = "DISABLED (No AA)";
            else if (m_AntiAliasingMode == AA_MODE_ACCUMULATION) accumState = "ENABLED (converging)";
            else if (m_AntiAliasingMode == AA_MODE_TAA)      accumState = "DISABLED (TAA active)";
            ImGui::Text("PT accumulation: %s", accumState);
            ImGui::TreePop();
        }
    }

    ImGui::Separator();

    // --- Profiler section ---
    ImGui::SeparatorText("Profiler");

    static bool profilerEnabled = true;
    if (ImGui::Checkbox("Enable Microprofile", &profilerEnabled))
    {
        MicroProfileSetEnableAllGroups(profilerEnabled);
    }

    if (!profilerEnabled)
    {
        ImGui::TextDisabled("Profiling disabled (zero overhead)");
    }

    // --- RenderDoc GPU capture section ---
    RenderRenderDocSection();

    ImGui::Separator();
    ImGui::Checkbox("Show ImGui Demo Window", &m_ShowDemoWindow);

    ImGui::End();

    // --- Separate MicroProfile Stats window ---
    if (profilerEnabled)
    {
        ImGui::SetNextWindowSize(ImVec2(320, 180), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("MicroProfile Stats", &profilerEnabled))
        {
            float gpuMs = MicroProfileGetTime("GPU", "FrameGpu");
            float cpuMs = MicroProfileGetTime("Render", "FrameCpu");
            float totalMs = gpuMs + cpuMs;

            ImGui::Text("GPU frame: %.2f ms", gpuMs);
            ImGui::Text("CPU frame: %.2f ms", cpuMs);
            ImGui::Text("Total:      %.2f ms", totalMs);
            float fps = totalMs > 0.0f ? 1000.0f / totalMs : 0.0f;
            ImGui::Text("FPS:        %.1f", fps);

            ImGui::Separator();

            float safeTotal = totalMs > 0.0f ? totalMs : 1.0f;
            ImGui::ProgressBar(gpuMs / safeTotal, ImVec2(-1, 0), "GPU");
            ImGui::ProgressBar(cpuMs / safeTotal, ImVec2(-1, 0), "CPU");

            ImGui::Separator();

            if (ImGui::Button("Dump Frame to HTML"))
            {
                MicroProfileDumpFileImmediately("microprofile_dump.html", 32, nullptr, 0, nullptr);
            }
            ImGui::SameLine();
            ImGui::TextDisabled("(saves to Bin/)");
        }
        ImGui::End();
    }

    if (m_ShowDemoWindow)
        ImGui::ShowDemoWindow(&m_ShowDemoWindow);
}

void Application::RenderRenderDocSection()
{
    ImGui::SeparatorText("RenderDoc");

    // RenderDoc is absent. A capture is impossible from this process, because
    // RenderDoc must enter the process before the D3D12 device exists. This
    // section only reports the state, and it offers no button.
    if (!m_RenderDoc.IsAvailable())
    {
        ImGui::TextDisabled("RenderDoc is not loaded in this process.");
        ImGui::TextWrapped("RenderDoc must enter the process before the D3D12 device exists. "
                           "Start the program with the argument \"-autoattach\", or start it "
                           "from RenderDoc.");
        return;
    }

    ImGui::Text("Connected: RenderDoc %s", m_RenderDoc.VersionString().c_str());

    // One-frame dump. The click is inside the frame, so this frame is captured.
    if (ImGui::Button("Capture Frame"))
    {
        m_RenderDoc.TriggerCapture();
        m_RenderDocStatus = "Dumped this frame.";
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Dumps the frame that contains this click to a .rdc file.\nRenderDoc writes the file when the frame ends.");

    ImGui::Text("Captures this session: %u", m_RenderDoc.CaptureCount());
    const std::string lastCapture = m_RenderDoc.LastCapturePath();
    if (!lastCapture.empty())
        ImGui::TextWrapped("Last file: %s", lastCapture.c_str());

    // The capture path is fixed at compile time. The line reports the value that
    // RenderDoc holds.
    ImGui::TextDisabled("Capture path: %s (fixed)", m_RenderDoc.CapturePathTemplate().c_str());

    if (ImGui::Button("Open Last Capture"))
    {
        m_RenderDocStatus = m_RenderDoc.LaunchReplayUI()
            ? "Replay UI opened."
            : "The replay UI did not start.";
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Opens the RenderDoc replay user interface for the last capture.");

    if (!m_RenderDocStatus.empty())
        ImGui::TextWrapped("%s", m_RenderDocStatus.c_str());
}