"""TortureRed MCP adapter. Speaks MCP over stdio and forwards to the engine."""

from __future__ import annotations

import os
import sys

from mcp.server.mcpserver import MCPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine_client import EngineClient, EngineUnavailable

HOST = os.environ.get("TORTURERED_MCP_HOST", "127.0.0.1")
PORT = int(os.environ.get("TORTURERED_MCP_PORT", "47100"))

#step 1 : declare mcp server name
mcp = MCPServer("torturered")
client = EngineClient(HOST, PORT)


def _call(cmd: str, params: dict | None = None, timeout_ms: int = 5000) -> dict:
    try:
        return client.call(cmd, params, timeout_ms)
    except EngineUnavailable as exc:
        return {"ok": False, "error": {"code": "ENGINE_UNAVAILABLE", "message": str(exc)}}
    except Exception as exc:  # noqa: BLE001 - tool results must stay structured
        return {"ok": False, "error": {"code": "ENGINE_ERROR", "message": str(exc)}}

#step 2 : register tools/list
@mcp.tool()
def ping() -> dict:
    """Check that the running TortureRed process answers on the main thread."""
    return _call("ping")


@mcp.tool()
def get_camera() -> dict:
    """Return the live TortureRed camera pose: position, yaw, pitch, look direction, and FOV."""
    return _call("get_camera")


@mcp.tool()
def get_gi_probe_grid() -> dict:
    """Return the live BakedGI probe grid: spacing, dimensions, origin, probe count, and offset limit."""
    return _call("get_gi_probe_grid")


@mcp.tool()
def get_gi_probes_near_camera(radius_m: float = 0.0, max_count: int = 32, use_frustum: bool = False) -> dict:
    """Return GI probe indexes near the camera, with offsets, world positions, cells, and validity.

    Pass radius_m <= 0 to use the live Active Radius. max_count is clamped to 1..256.
    Set use_frustum to keep only probes inside the live camera frustum, expanded by 1.5 spacings.
    """
    params: dict = {"max_count": max_count, "use_frustum": use_frustum}
    if radius_m > 0.0:
        params["radius_m"] = radius_m
    return _call("get_gi_probes_near_camera", params)


@mcp.tool()
def get_gi_probe_irradiance(
    probe_indices: list[int] | None = None,
    radius_m: float = 0.0,
    max_count: int = 32,
    use_frustum: bool = False,
) -> dict:
    """Return live folded lighting for named GI probes or the camera region.

    Pass probe_indices to read those probes and skip the camera walk.
    Otherwise pass radius_m <= 0 to use the live Active Radius. max_count is clamped to 1..256.
    Set use_frustum to keep only probes inside the live camera frustum, expanded by 1.5 spacings.
    """
    params: dict = {}
    if probe_indices is not None:
        params["probe_indices"] = probe_indices
    else:
        params["max_count"] = max_count
        params["use_frustum"] = use_frustum
        if radius_m > 0.0:
            params["radius_m"] = radius_m
    return _call("get_gi_probe_irradiance", params)


@mcp.tool()
def get_gi_probe_directional_irradiance(
    probe_indices: list[int] | None = None,
    normal: list[float] | None = None,
    include_sky_bins: bool = True,
    radius_m: float = 0.0,
    max_count: int = 32,
    use_frustum: bool = False,
) -> dict:
    """Return sky bounce, sun bounce, and sky ambient inside named GI probes, evaluated at a normal.

    Pass probe_indices to read those probes and skip the camera walk.
    Otherwise pass radius_m <= 0 to use the live Active Radius. max_count is clamped to 1..256.
    Set use_frustum to keep only probes inside the live camera frustum, expanded by 1.5 spacings.
    Pass normal as [x, y, z], or omit it to use the stored pick normal.
    Set include_sky_bins to attach the 16 sky-visibility bins and per-bin ambient.
    """
    params: dict = {"include_sky_bins": include_sky_bins}
    if probe_indices is not None:
        params["probe_indices"] = probe_indices
    else:
        params["max_count"] = max_count
        params["use_frustum"] = use_frustum
        if radius_m > 0.0:
            params["radius_m"] = radius_m
    if normal is not None:
        params["normal"] = normal
    return _call("get_gi_probe_directional_irradiance", params)


@mcp.tool()
def get_gi_probe_geometry(
    probe_indices: list[int] | None = None,
    radius_m: float = 0.0,
    max_count: int = 32,
    use_frustum: bool = False,
    include_rays: bool = False,
) -> dict:
    """Return placement, classification replay, and six-axis clearance for GI probes.

    Pass probe_indices to read those probes and skip the camera walk.
    Otherwise pass radius_m <= 0 to use the live Active Radius. max_count is clamped to 1..256.
    Set use_frustum to keep only probes inside the live camera frustum, expanded by 1.5 spacings.
    Set include_rays to attach the 32 classification records; that requires at most 8 probes.
    """
    params: dict = {"include_rays": include_rays}
    if probe_indices is not None:
        params["probe_indices"] = probe_indices
    else:
        params["max_count"] = max_count
        params["use_frustum"] = use_frustum
        if radius_m > 0.0:
            params["radius_m"] = radius_m
    return _call("get_gi_probe_geometry", params)


@mcp.tool()
def evaluate_gi_probe_offsets(probe_index: int, candidate_offsets: list[list[float]]) -> dict:
    """Evaluate hypothetical GI probe offsets without moving the live probe.

    Each candidate is an absolute lattice offset in meters, not a delta from the
    current position. Offsets longer than 0.45 * spacing are rejected.
    Returns the current position as baseline, then candidates in request order.
    When a surface is picked, each position also reports receiver distance,
    facing, and line of sight.
    """
    return _call(
        "evaluate_gi_probe_offsets",
        {"probe_index": probe_index, "candidate_offsets": candidate_offsets},
    )


@mcp.tool()
def set_gi_probe_offset(probe_index: int, offset: list[float]) -> dict:
    """Move one GI probe to an absolute lattice offset and rebake that probe.

    offset is [x, y, z] in meters from the lattice point, not a delta from the
    current position. Offsets longer than 0.45 * spacing are rejected.
    After this returns, validate with get_gi_probe_geometry and
    get_gi_receiver_weights. The change stays in memory until save_gi_probe_offsets.
    """
    return _call(
        "set_gi_probe_offset",
        {"probe_index": probe_index, "offset": offset},
        timeout_ms=60000,
    )


@mcp.tool()
def restore_gi_probe_offsets(probe_indices: list[int] | None = None) -> dict:
    """Restore GI probes to the offsets they had before the first MCP set.

    Omit probe_indices to restore every probe mutated by set_gi_probe_offset
    since the last bake, load, or save. Each restored probe is rebaked.
    """
    params: dict = {}
    if probe_indices is not None:
        params["probe_indices"] = probe_indices
    return _call("restore_gi_probe_offsets", params, timeout_ms=120000)


@mcp.tool()
def save_gi_probe_offsets(confirm: bool) -> dict:
    """Write the live GI probe offsets to the authored layout file.

    Requires confirm=true. Save only after the user has approved keeping the
    current offsets. This does not rebake.
    """
    return _call("save_gi_probe_offsets", {"confirm": confirm})


@mcp.tool()
def get_gi_receiver() -> dict:
    """Return the stored picked surface and the baked GI evaluated at that receiver.

    Requires a Shift+left-click pick in the engine. Uses the pick-time world
    position, shading normal, and view direction. Does not read the current cursor.
    """
    return _call("get_gi_receiver")


@mcp.tool()
def get_gi_receiver_weights() -> dict:
    """Return the picked receiver's eight cage rows from the production baked-GI fetch.

    Requires a Shift+left-click pick in the engine. Includes rejected members,
    displaced probe positions, trilinear and backface factors, sampled moments,
    Chebyshev, selected-tier weights, and signed RGB contributions.
    """
    return _call("get_gi_receiver_weights")

#step 3: run mcp server - hand over to SDK
if __name__ == "__main__":
    mcp.run(transport="stdio")
