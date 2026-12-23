"""Localhost NDJSON client for the TortureRed engine server."""

from __future__ import annotations

import json
import socket
from typing import Any


class EngineUnavailable(RuntimeError):
    pass


class EngineClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 47100) -> None:
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._next_id = 1

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _connect(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(7.0)
        try:
            sock.connect((self.host, self.port))
        except OSError as exc:
            sock.close()
            raise EngineUnavailable(f"ENGINE_UNAVAILABLE: {exc}") from exc
        self._sock = sock
        return sock

    def call(self, cmd: str, params: dict[str, Any] | None = None, timeout_ms: int = 5000) -> dict[str, Any]:
        request_id = f"c-{self._next_id:04d}"
        self._next_id += 1
        payload = {
            "id": request_id,
            "cmd": cmd,
            "params": params or {},
            "timeout_ms": timeout_ms,
        }
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        sock = self._connect()
        sock.settimeout(timeout_ms / 1000.0 + 2.0)
        try:
            sock.sendall(line.encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    self.close()
                    raise EngineUnavailable("ENGINE_UNAVAILABLE: engine closed the connection")
                buf += chunk
        except OSError as exc:
            self.close()
            raise EngineUnavailable(f"ENGINE_UNAVAILABLE: {exc}") from exc

        response = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
        if not response.get("ok"):
            error = response.get("error") or {}
            raise RuntimeError(f"{error.get('code', 'ENGINE_ERROR')}: {error.get('message', 'request failed')}")
        return response.get("result") or {}
