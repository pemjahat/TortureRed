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


def _call(cmd: str, params: dict | None = None) -> dict:
    try:
        return client.call(cmd, params)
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
