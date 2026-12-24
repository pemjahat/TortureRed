# TortureRed

_D3D12 renderer with a raster path, a DXR path tracer, Probe GI, and MCP diagnostics_

---

TortureRed is a Windows DirectX 12 research renderer. The default view is a meshlet rasterizer with baked Probe GI. A DXR path tracer is available as a reference and as a host for ReSTIR. Probe GI lighting issues can be inspected through MCP and the project skill.

---

## 📋 Table of contents

- [Quick start](#-quick-start)
- [Raster and path tracer](#-raster-and-path-tracer)
- [MCP and Probe GI skill](#-mcp-and-probe-gi-skill)
- [Troubleshooting](#-troubleshooting)
- [References](#-references)

---

## 🚀 Quick start

### Prerequisites

| Requirement | Version | Check command |
| --- | --- | --- |
| Windows 10/11 | 64-bit | — |
| Visual Studio 2022 | MSVC x64, Windows SDK | `where cl` from a VS developer prompt |
| CMake | ≥ 3.20 | `cmake --version` |
| Git | any recent | `git --version` |
| Python | ≥ 3.10, for MCP | `python --version` |
| DXR-capable GPU | required for path tracing and Probe GI bake | — |

CMake downloads the remaining libraries into `ThirdParty/` on the first configure.

### Grab Sponza

`Content/` is not fully versioned. The engine loads `Content/Scenes/bistro.scene.json`, and that scene currently points at `Content/Sponza/Sponza.gltf`.

Place a glTF 2.0 Sponza so this file exists:

```
Content/Sponza/Sponza.gltf
```

Keep the matching `.bin` and texture files beside it. One public source is the Khronos Sponza sample.[^1]

```powershell
# From the repository root
New-Item -ItemType Directory -Force -Path Content\Sponza | Out-Null
# Copy Sponza.gltf, Sponza.bin, and the texture folder into Content\Sponza
Test-Path Content\Sponza\Sponza.gltf
```

The last command must print `True`.

### Configure and compile

```powershell
cmake --preset msvc-debug
cmake --build --preset msvc-debug
```

Release uses `msvc-release`. LLVM presets are `llvm-debug` and `llvm-release`.

The first configure downloads SDL2, DXC, the Agility SDK, ImGui, NRD, and the other FetchContent packages. Later builds reuse `ThirdParty/`.

**Verify the build:**

```powershell
Test-Path Bin\Debug\TortureRed.exe
Test-Path Bin\Debug\Content\Sponza\Sponza.gltf
```

The post-build step copies `Content/` into `Bin/Debug/Content/`.

### Run

Start the executable with `Bin/Debug` as the working directory. The loader uses relative `Content/` paths.

```powershell
cd Bin\Debug
.\TortureRed.exe
```

Optional arguments:

| Argument | Effect |
| --- | --- |
| `-autoattach` | Load RenderDoc before the D3D12 device is created |
| `-no-mcp` | Disable the engine MCP server |
| `-mcp-port 47100` | Change the MCP listen port |

Hold the right mouse button and use `W` `A` `S` `D` to fly. The mouse wheel changes speed. Escape quits.

On startup the console should print `TortureRed application initialized successfully!` and, unless MCP is disabled, `[MCP] listening on 127.0.0.1:47100`.

_Build and launch flow from a clean checkout to a running Sponza frame_

```mermaid
flowchart LR
    sponza[📦 Place Sponza] --> configure[🔧 cmake --preset]
    configure --> build[⚙️ cmake --build]
    build --> run[🚀 Bin/Debug/TortureRed.exe]
    run --> bake[💡 Probe GI bake]
    bake --> diagnose[🔍 MCP diagnostics]
```

---

## 🎮 Raster and path tracer

The renderer starts in raster mode. **Use Path Tracer** appears only when the GPU supports DXR.

_Raster and path-tracer frames share the scene, sky, and sun, then diverge_

```mermaid
flowchart TB
    scene[📦 Scene and sky] --> mode{🎮 Use Path Tracer?}
    mode -->|Off| raster[🖼️ Meshlet G-buffer]
    raster --> direct[☀️ Direct sun and local lights]
    direct --> gi[💡 Probe, DDGI, or ReSTIR GI]
    mode -->|On| trace[🔦 PathTracer.hlsl]
    trace --> restir[♻️ Optional ReSTIR GI or RTXDI]
```

### Raster features

Raster is the default. Meshlet rendering is on at startup.

| Feature | Notes |
| --- | --- |
| Meshlet rendering | Off uses the vertex-buffer deferred path |
| Visibility buffer | Meshlet path only |
| Two-pass occlusion and HZB culling | Meshlet path only |
| Depth pre-pass | Optional extra depth pass |
| Direct sun and local lights | Analytic, independent of indirect GI |
| Indirect GI | Exclusive methods: Probe (Baked Sun), DDGI, ReSTIR GI |
| Probe GI | Auto-bakes after scene load |
| ReSTIR DI and NRD RELAX | Local-light resampling |

Probe GI stores 17 baked sun states and folds the live hour and sky each frame. Direct sun stays runtime-exact.

### Path tracer features

**Use Path Tracer** replaces the raster G-buffer and lighting pass with `PathTracer.hlsl`. The path tracer traces a primary ray, then up to four indirect bounces with Russian roulette.

| Feature | Notes |
| --- | --- |
| Naive path tracing | Progressive accumulation when the camera is still |
| ReSTIR GI | Spatiotemporal resampling of indirect paths |
| NVIDIA RTXDI | RTXDI path under the path tracer |
| Local Light Sampling | Uniform Local, Importance Local (LUT), or All Local Lights |
| Probe GI, DDGI, raster ReSTIR GI | Raster indirect methods are not drawn |

---

## 🔌 MCP and Probe GI skill

The engine exposes an MCP server on `127.0.0.1:47100`. Cursor uses [`.cursor/mcp.json`](.cursor/mcp.json) and [`tools/torturered-mcp/server.py`](tools/torturered-mcp/server.py) to talk to that server. The project skill [`.cursor/skills/probe-gi-diagnostics/SKILL.md`](.cursor/skills/probe-gi-diagnostics/SKILL.md) is there to diagnose Probe GI issues from a picked surface.

```powershell
python -m pip install -r tools\torturered-mcp\requirements.txt
```

If the repository is not at `D:\TortureRed`, edit the path in `.cursor/mcp.json`. Start TortureRed first, stay in raster mode, Shift+left-click a surface, then ask the model to diagnose the pick.

---

## 🔧 Troubleshooting

### `Failed to load GLTF model`

**Cause:** `Content/Sponza/Sponza.gltf` is missing, or the executable was started from the wrong working directory.

**Fix:** Place Sponza under `Content/Sponza/`, rebuild so the post-build copy runs, then start `Bin\Debug\TortureRed.exe` from `Bin\Debug`.

### Path tracer checkbox is missing

**Cause:** The GPU or driver does not report DXR support. The UI then shows `Path Tracer (DXR not supported)`.

**Fix:** Use a DXR-capable GPU and a current driver. Raster Probe GI still needs ray tracing for the bake.

### MCP tools return `ENGINE_UNAVAILABLE`

**Cause:** TortureRed is not running, MCP was disabled with `-no-mcp`, or another process holds port 47100.

**Fix:** Start the engine, confirm `[MCP] listening on 127.0.0.1:47100`, then reload the Cursor MCP server.

### MCP cannot inspect a picked surface

**Cause:** No surface is picked, or the path tracer is active so picking is disabled.

**Fix:** Turn off **Use Path Tracer**, Shift+left-click a surface, then ask for the diagnosis again.

### CMake cannot find a compiler

**Cause:** The Visual Studio 2022 C++ workload or Windows SDK is missing.

**Fix:** Install **Desktop development with C++**, then rerun `cmake --preset msvc-debug` from a fresh shell.

---

## 🔗 References

- [Khronos Group Sponza sample](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza) — glTF 2.0 Sponza used by the startup scene

[^1]: Khronos Group. "Sponza glTF Sample Assets." https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza
