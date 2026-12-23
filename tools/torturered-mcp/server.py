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
def get_gi_probes_near_camera(radius_m: float = 0.0, max_count: int = 32) -> dict:
    """Return GI probe indexes near the camera, with offsets, world positions, cells, and validity.

    Pass radius_m <= 0 to use the live Active Radius. max_count is clamped to 1..256.
    """
    params: dict = {"max_count": max_count}
    if radius_m > 0.0:
        params["radius_m"] = radius_m
    return _call("get_gi_probes_near_camera", params)

#step 3: run mcp server - hand over to SDK
if __name__ == "__main__":
    mcp.run(transport="stdio")
