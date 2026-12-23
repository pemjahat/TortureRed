cmake_minimum_required(VERSION 3.20)
project(TortureRed VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set output directories
# Runtime artifacts (exe/DLLs) go to the shared Bin so the app, Content, and DLLs
# stay in one run location. Static/import libs stay inside each preset's own
# build tree — sharing them across toolchains/configs let different builds
# silently overwrite each other's .lib files in Build/<config>/.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/Bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/Lib)

# Set build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Enable FetchContent
include(FetchContent)

# Download and configure SDL2
FetchContent_Declare(
    SDL2
    URL https://github.com/libsdl-org/SDL/releases/download/release-2.30.0/SDL2-2.30.0.zip
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/SDL2
)

# Configure SDL2 build options
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_TEST OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(SDL2)

# Download DirectX Headers
FetchContent_Declare(
    directx_headers
    GIT_REPOSITORY https://github.com/microsoft/DirectX-Headers.git
    GIT_TAG v1.614.0
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/DirectX-Headers
)
FetchContent_MakeAvailable(directx_headers)

# Download and configure DXC (DirectX Shader Compiler)
FetchContent_Declare(
    dxc
    URL https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/dxc_2025_07_14.zip    
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/DXC
)
FetchContent_MakeAvailable(dxc)

# Download DirectX Agility SDK
FetchContent_Declare(
    agility_sdk
    URL https://www.nuget.org/api/v2/package/Microsoft.Direct3D.D3D12/1.618.5
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/AgilitySDK
)
FetchContent_MakeAvailable(agility_sdk)

# Download ImGui
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.89.9
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/ImGui
)
FetchContent_MakeAvailable(imgui)

# Download cgltf (GLTF loader)
FetchContent_Declare(
    cgltf
    GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git
    GIT_TAG v1.13
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/cgltf
)
FetchContent_MakeAvailable(cgltf)

# Download DirectXTex
FetchContent_Declare(
    directxtex
    GIT_REPOSITORY https://github.com/microsoft/DirectXTex.git
    GIT_TAG jun2023
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/DirectXTex
)
FetchContent_MakeAvailable(directxtex)

# RTXDI-Library (Inlined in Externals/)
add_subdirectory(Externals/rtxdi-library)

# NRD + NRI
set(NRD_SOURCE_DIR "${CMAKE_SOURCE_DIR}/ThirdParty/NRD")
set(NRD_NRI ON CACHE BOOL "" FORCE)
set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(NRD_EMBEDS_DXIL_SHADERS ON CACHE BOOL "" FORCE)
set(NRD_EMBEDS_DXBC_SHADERS OFF CACHE BOOL "" FORCE)
set(NRD_EMBEDS_SPIRV_SHADERS OFF CACHE BOOL "" FORCE)
#set(NRI_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(NRD_NORMAL_ENCODING "2" CACHE STRING "") # Use R10G10B10A2_UNORM normal+roughness packing
set(NRD_ROUGHNESS_ENCODING "1" CACHE STRING "") # Store linear roughness in the packed alpha channel

FetchContent_Declare(
    nrd
    URL https://github.com/NVIDIA-RTX/NRD/archive/refs/tags/v4.17.2.zip
    SOURCE_DIR ${NRD_SOURCE_DIR}
)
FetchContent_MakeAvailable(nrd)

# Microprofile — embeddable CPU+GPU profiler
# Use FetchContent_Populate (not MakeAvailable) to download without running
# microprofile's own CMakeLists.txt, which would create a conflicting target.
FetchContent_Declare(
    microprofile
    GIT_REPOSITORY https://github.com/jonasmr/microprofile.git
    GIT_TAG master
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/microprofile
)
FetchContent_GetProperties(microprofile)
if(NOT microprofile_POPULATED)
    FetchContent_Populate(microprofile)
endif()

# Microprofile static library (microprofile.cpp must be compiled exactly once)
add_library(microprofile STATIC
    ${CMAKE_SOURCE_DIR}/ThirdParty/microprofile/microprofile.cpp
)
target_include_directories(microprofile PUBLIC
    ${CMAKE_SOURCE_DIR}/ThirdParty/microprofile
)
if(WIN32)
    # microprofile uses Winsock for socket-based dump (MicroProfileSocketDumpState)
    target_link_libraries(microprofile PUBLIC ws2_32.lib)
endif()
if(MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # microprofile.cpp is large; disable some warnings to keep build output clean
    target_compile_options(microprofile PRIVATE /W0 /bigobj)
endif()

# SHaRC (Inlined in Externals/)
# Since SHaRC is header-only and we've manually placed it, we don't add_subdirectory

# Helper: download and extract a package only when the version changes
function(CheckAndDownloadPackage NAME VERSION LOCAL_PATH URL)
    if(NOT EXISTS ${LOCAL_PATH}/${VERSION}.ver)
        if(EXISTS ${LOCAL_PATH})
            message(STATUS "Deleting old " ${NAME})
            file(REMOVE_RECURSE ${LOCAL_PATH})
        endif()
        message(STATUS "Obtaining " ${NAME} " " ${VERSION})
        file(DOWNLOAD ${URL} ${LOCAL_PATH}.zip)
        message(STATUS "Extracting " ${NAME})
        file(ARCHIVE_EXTRACT INPUT ${LOCAL_PATH}.zip DESTINATION ${LOCAL_PATH})
        file(REMOVE ${LOCAL_PATH}.zip)
        file(WRITE ${LOCAL_PATH}/${VERSION}.ver)
    endif()
endfunction()

# Download meshoptimizer (meshlet generation + mesh optimization)
FetchContent_Declare(
    meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG v0.23
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/meshoptimizer
)
FetchContent_MakeAvailable(meshoptimizer)

# Download AMD FidelityFX SPD (Single Pass Downsampler) — used to build the HZB mip chain
FetchContent_Declare(
    fidelityfx_spd
    GIT_REPOSITORY https://github.com/GPUOpen-Effects/FidelityFX-SPD.git
    GIT_TAG v2.0
    GIT_SUBMODULES ""
    SOURCE_DIR ${CMAKE_SOURCE_DIR}/ThirdParty/FidelityFX-SPD
)

FetchContent_GetProperties(fidelityfx_spd)
if(NOT fidelityfx_spd_POPULATED)
    FetchContent_Populate(fidelityfx_spd)
endif()

# Download jsmn (header-only JSON parser)
CheckAndDownloadPackage(
    "jsmn"
    "v1.1.0"
    "${CMAKE_SOURCE_DIR}/ThirdParty/jsmn"
    "https://github.com/zserge/jsmn/archive/refs/tags/v1.1.0.zip"
)

# Create ImGui library
set(IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp
)

add_library(ImGui STATIC ${IMGUI_SOURCES})
target_include_directories(ImGui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(ImGui PUBLIC
    d3d12.lib
    dxgi.lib
)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/Sources)
include_directories(${sdl2_SOURCE_DIR}/include)
include_directories(${directx_headers_SOURCE_DIR}/include)
include_directories(${imgui_SOURCE_DIR})
include_directories(${imgui_SOURCE_DIR}/backends)
include_directories(${cgltf_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/ThirdParty/jsmn/jsmn-1.1.0)
include_directories(${directxtex_SOURCE_DIR}/DirectXTex)
include_directories(${CMAKE_SOURCE_DIR}/Externals/rtxdi-library/Include)
include_directories(${CMAKE_SOURCE_DIR}/Externals/sharc/include)
include_directories(${CMAKE_SOURCE_DIR}/Externals/HosekSky)
# renderdoc_app.h — the public RenderDoc in-application API header
include_directories(${CMAKE_SOURCE_DIR}/Externals/renderdoc)
include_directories(${fidelityfx_spd_SOURCE_DIR}/ffx-spd)
include_directories(${microprofile_SOURCE_DIR})
include_directories(${meshoptimizer_SOURCE_DIR}/src)

# Collect source files
file(GLOB_RECURSE SOURCES
    "${CMAKE_SOURCE_DIR}/Sources/*.cpp"
    "${CMAKE_SOURCE_DIR}/Sources/*.h"
    "${CMAKE_SOURCE_DIR}/Sources/*.hpp"
)

# Collect shader files separately (don't include in SOURCES to avoid MSBuild compilation)
file(GLOB_RECURSE SHADER_SOURCES
    "${CMAKE_SOURCE_DIR}/Sources/Shaders/*.hlsl"
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES})

target_precompile_headers(${PROJECT_NAME} PRIVATE Sources/pch.h)

# ArHosekSkyModel.cpp excludes PCH — it includes its own standard headers directly.
set_source_files_properties("${CMAKE_SOURCE_DIR}/Externals/HosekSky/ArHosekSkyModel.cpp"
    PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
target_sources(${PROJECT_NAME} PRIVATE "${CMAKE_SOURCE_DIR}/Externals/HosekSky/ArHosekSkyModel.cpp")

# Set RTXDI include path for shaders
target_compile_definitions(${PROJECT_NAME} PRIVATE
    RTXDI_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/Externals/rtxdi-library/Include"
    SHADER_SOURCE_DIR="${CMAKE_SOURCE_DIR}/Sources/Shaders"
    SHARC_INCLUDE_DIR="${CMAKE_SOURCE_DIR}/Externals/sharc/include"
    SPD_INCLUDE_DIR="${fidelityfx_spd_SOURCE_DIR}/ffx-spd"
    NRD_SHADER_INCLUDE_DIR="${NRD_SOURCE_DIR}/Shaders"
)

# Link libraries
target_link_libraries(${PROJECT_NAME}
    SDL2::SDL2
    SDL2::SDL2main
    d3d12.lib
    dxgi.lib
    dxguid.lib
    dxcompiler.lib
    ImGui
    DirectXTex
    Rtxdi
    NRD
    NRDIntegration
    NRI
    microprofile
    meshoptimizer
    ws2_32
)

# Create hardlinks for DLLs to Bin directory (symlinks require admin privileges on Windows)
if(WIN32)
    # Remove existing DLLs first to avoid conflicts
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE_DIR:${PROJECT_NAME}>/SDL2.dll
        COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE_DIR:${PROJECT_NAME}>/dxcompiler.dll
        COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE_DIR:${PROJECT_NAME}>/dxil.dll
    )

    # Create hardlinks using PowerShell (works without admin privileges)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND powershell -Command "New-Item -ItemType HardLink -Path '$<TARGET_FILE_DIR:${PROJECT_NAME}>/SDL2.dll' -Target '$<TARGET_FILE:SDL2::SDL2>' -Force"
    )

    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND powershell -Command "New-Item -ItemType HardLink -Path '$<TARGET_FILE_DIR:${PROJECT_NAME}>/dxcompiler.dll' -Target '${dxc_SOURCE_DIR}/bin/x64/dxcompiler.dll' -Force"
    )

    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND powershell -Command "New-Item -ItemType HardLink -Path '$<TARGET_FILE_DIR:${PROJECT_NAME}>/dxil.dll' -Target '${dxc_SOURCE_DIR}/bin/x64/dxil.dll' -Force"
    )

    # Copy Agility SDK DLLs
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12
        COMMAND ${CMAKE_COMMAND} -E copy ${agility_sdk_SOURCE_DIR}/build/native/bin/x64/D3D12Core.dll $<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12/D3D12Core.dll
        COMMAND ${CMAKE_COMMAND} -E copy ${agility_sdk_SOURCE_DIR}/build/native/bin/x64/d3d12sdklayers.dll $<TARGET_FILE_DIR:${PROJECT_NAME}>/D3D12/d3d12sdklayers.dll
    )
endif()

# Windows specific settings
if(WIN32)
    # Link additional Windows libraries needed for DirectX
    target_link_libraries(${PROJECT_NAME}
        d3dcompiler.lib
    )
endif()

# Copy content folder to output directory — incremental (robocopy /XO copies
# only changed files; an unconditional copy_directory would rewrite all 2.4 GB
# of Content on every rebuild). /XO is purely a build-speed optimization.
# robocopy exit codes 0-7 are success variants (1 = files copied); >= 8 is a
# real failure. NOTE: add_custom_command(TARGET) has no COMMAND_ERROR_IS_ANY —
# it would leak into the command line as a robocopy file spec (a silent no-op:
# matched zero files, copied nothing). And the raw exit code would fail the
# post-build event on every copied file, so normalize it in PowerShell:
# exit nonzero only when robocopy reports >= 8.
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND powershell -Command "robocopy '${CMAKE_SOURCE_DIR}/Content' '$<TARGET_FILE_DIR:${PROJECT_NAME}>/Content' /E /XO /NJH /NJS /NDL /NFL; if ($LASTEXITCODE -ge 8) { exit 1 } else { exit 0 }"
)

# Compiler warnings
if(MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Print configuration summary
message(STATUS "=== TortureRed Build Configuration ===")
message(STATUS "Project: ${PROJECT_NAME}")
message(STATUS "Version: ${PROJECT_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Dependencies: SDL2, DirectX Headers, DXC, ImGui, cgltf, DirectXTex")
message(STATUS "Externals: RTXDI-Library, NRD, SHaRC")
message(STATUS "Windowing: SDL2")
message(STATUS "Rendering: DirectX 12")
message(STATUS "Debugging: ImGui")
message(STATUS "ThirdParty Directory: ${CMAKE_SOURCE_DIR}/ThirdParty")
message(STATUS "Output Directory: ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "Runtime Shader Compilation: Triangle.hlsl -> VS/PS shaders (SM 6.5)")
message(STATUS "=====================================")