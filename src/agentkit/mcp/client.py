"""A minimal, synchronous MCP client: JSON-RPC 2.0 over stdio or Streamable HTTP.

Only what the harness needs: initialize, tools/list, tools/call. Server-initiated requests
(sampling, roots, elicitation) are answered with "method not found"; notifications are
ignored. No dependency on the official SDK, so it stays small and readable.
"""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "agentkit", "version": "0.1"}


class McpError(Exception):
    """A protocol or tool error reported by the server."""


@dataclass
class McpTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool | None = None  # annotations.readOnlyHint
    destructive: bool | None = None  # annotations.destructiveHint
    title: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "McpTool":
        ann = d.get("annotations") or {}
        return cls(
            name=d["name"],
            description=d.get("description") or "",
            input_schema=d.get("inputSchema") or {"type": "object", "properties": {}},
            read_only=ann.get("readOnlyHint"),
            destructive=ann.get("destructiveHint"),
            title=d.get("title") or ann.get("title") or "",
        )


# ------------------------------------------------------------------------------ transports


class StdioTransport:
    """Spawn a server process and exchange newline-delimited JSON on its stdin/stdout."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 60.0,
    ):
        self.timeout = timeout
        full_env = {**os.environ, **(env or {})}
        argv = [*shlex.split(command), *(args or [])] if " " in command else [command, *(args or [])]
        try:
            self.proc = subprocess.Popen(  # noqa: S603 - the command comes from the user's own config
                argv,
                cwd=cwd,
                env=full_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except FileNotFoundError as e:
            raise McpError(f"cannot start MCP server: {e}") from e
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.stderr_tail: deque[str] = deque(maxlen=30)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._queue.put(json.loads(line))
            except json.JSONDecodeError:
                self.stderr_tail.append(f"[stdout, not JSON] {line[:200]}")
        self._queue.put(None)  # EOF

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())

    def send(self, message: dict[str, Any]) -> None:
        if self.proc.poll() is not None:
            raise McpError(f"MCP server exited with code {self.proc.returncode}: {' | '.join(self.stderr_tail)}")
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def receive(self, timeout: float | None = None) -> dict[str, Any]:
        try:
            msg = self._queue.get(timeout=timeout or self.timeout)
        except queue.Empty:
            raise McpError(f"MCP server did not answer within {timeout or self.timeout:.0f} s") from None
        if msg is None:
            raise McpError(f"MCP server closed the connection: {' | '.join(self.stderr_tail)}")
        return msg

    def request(self, message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """Send a request and wait for the response with the same id, handling other traffic."""
        self.send(message)
        want = message["id"]
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(f"MCP server did not answer request {want} within {timeout or self.timeout:.0f} s")
            msg = self.receive(timeout=remaining)
            if "method" in msg:
                if "id" in msg:  # a request from the server: not supported here
                    self.send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "not supported by this client"}})
                continue  # notification: ignore
            if msg.get("id") == want:
                return msg

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                self.proc.kill()


class HttpTransport:
    """Streamable HTTP: POST each message; answers arrive as JSON or as an SSE stream."""

    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.session_id: str | None = None
        self._closed = False
        base = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        self.client = httpx.Client(headers={**base, **(headers or {})}, timeout=timeout, follow_redirects=True)

    def _headers(self) -> dict[str, str]:
        h = {"MCP-Protocol-Version": PROTOCOL_VERSION}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def send(self, message: dict[str, Any]) -> None:
        """Notification: fire and forget (the server answers 202)."""
        r = self.client.post(self.url, json=message, headers=self._headers())
        if r.status_code >= 400:
            raise McpError(f"MCP server returned HTTP {r.status_code} for {message.get('method')}: {r.text[:200]}")

    def request(self, message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        want = message["id"]
        try:
            with self.client.stream("POST", self.url, json=message, headers=self._headers(), timeout=timeout or self.timeout) as r:
                if r.status_code == 401 or r.status_code == 403:
                    raise McpError(f"MCP server refused the credentials (HTTP {r.status_code}). Check the token in config/mcp.yaml.")
                if r.status_code >= 400:
                    r.read()
                    raise McpError(f"MCP server returned HTTP {r.status_code}: {r.text[:300]}")
                sid = r.headers.get("mcp-session-id")
                if sid:
                    self.session_id = sid
                ctype = r.headers.get("content-type", "")
                if ctype.startswith("text/event-stream"):
                    data_lines: list[str] = []
                    for line in r.iter_lines():
                        if line.startswith("data:"):
                            data_lines.append(line[5:].strip())
                        elif line == "" and data_lines:
                            msg = _parse_json("\n".join(data_lines))
                            data_lines = []
                            if isinstance(msg, dict) and msg.get("id") == want and "method" not in msg:
                                return msg
                    if data_lines:
                        msg = _parse_json("\n".join(data_lines))
                        if isinstance(msg, dict) and msg.get("id") == want:
                            return msg
                    raise McpError(f"MCP server stream ended without a response to request {want}")
                r.read()
                msg = _parse_json(r.text)
                if isinstance(msg, list):  # batch
                    msg = next((m for m in msg if m.get("id") == want), None)
                if not isinstance(msg, dict):
                    raise McpError(f"MCP server sent an unexpected body: {r.text[:200]}")
                return msg
        except httpx.HTTPError as e:
            raise McpError(f"MCP network error: {e}") from e

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.session_id:
            try:
                self.client.delete(self.url, headers=self._headers(), timeout=5)
            except (httpx.HTTPError, RuntimeError):
                pass
        self.client.close()


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise McpError(f"MCP server sent invalid JSON: {e}: {text[:200]}") from e


# --------------------------------------------------------------------------------- client


@dataclass
class McpClient:
    name: str
    transport: StdioTransport | HttpTransport
    server_info: dict[str, Any] = field(default_factory=dict)
    protocol_version: str = ""
    _next_id: int = 0

    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _call(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id(), "method": method}
        if params is not None:
            msg["params"] = params
        reply = self.transport.request(msg, timeout=timeout)
        if "error" in reply:
            err = reply["error"] or {}
            raise McpError(f"{method}: {err.get('message', 'error')} (code {err.get('code')})")
        return reply.get("result")

    def initialize(self) -> dict[str, Any]:
        result = self._call(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
        )
        self.server_info = (result or {}).get("serverInfo") or {}
        self.protocol_version = (result or {}).get("protocolVersion") or ""
        self.transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result or {}

    def list_tools(self) -> list[McpTool]:
        tools: list[McpTool] = []
        cursor: str | None = None
        for _ in range(50):  # pages
            params = {"cursor": cursor} if cursor else {}
            result = self._call("tools/list", params) or {}
            tools.extend(McpTool.from_dict(t) for t in result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, timeout: float | None = None) -> str:
        """Call a tool and return its text content. A tool-level error raises McpError."""
        result = self._call("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout) or {}
        parts: list[str] = []
        for item in result.get("content", []):
            kind = item.get("type")
            if kind == "text":
                parts.append(item.get("text", ""))
            elif kind == "resource":
                res = item.get("resource") or {}
                parts.append(res.get("text") or f"[resource {res.get('uri', '')}]")
            elif kind in ("image", "audio"):
                parts.append(f"[{kind} {item.get('mimeType', '')}, {len(item.get('data', ''))} base64 chars]")
            else:
                parts.append(json.dumps(item)[:500])
        if not parts and "structuredContent" in result:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        text = "\n".join(parts).strip()
        if result.get("isError"):
            raise McpError(text or f"{name} failed")
        return text

    def close(self) -> None:
        self.transport.close()
