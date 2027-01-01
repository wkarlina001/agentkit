"""OpenAI-compatible HTTP API: every agent is a "model". Open WebUI, LibreChat, Continue and
most chat clients can then talk to the suite with a base URL and no custom code.

Standard library only (ThreadingHTTPServer), because this runs on a laptop for one user.
Set AGENTKIT_API_KEY to require a bearer token; leave it unset on localhost.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..config import ConfigError
from .core import Services, history_from_openai, log_stderr

MODEL_PREFIX = "agentkit/"


def _json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _error(message: str, code: str = "invalid_request_error", status: int = 400) -> tuple[int, dict[str, Any]]:
    return status, {"error": {"message": message, "type": code, "code": code}}


class ApiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], services: Services, *, api_key: str | None = None, quiet: bool = False):
        super().__init__(address, Handler)
        self.services = services
        self.api_key = api_key
        self.quiet = quiet
        self.started = time.time()
        self.lock = threading.Lock()  # one agent run at a time: a local model serves one request anyway


class Handler(BaseHTTPRequestHandler):
    server: ApiServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------- helpers

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401 - quieter default log
        if not self.server.quiet:
            log_stderr(f"{self.address_string()} {fmt % args}")

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = _json(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        key = self.server.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {key}"

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        return body

    def _models(self) -> list[dict[str, Any]]:
        now = int(self.server.started)
        return [{"id": name, "object": "model", "created": now, "owned_by": "agentkit"} for name in self.server.services.agent_names()]

    # ---------------------------------------------------------------- GET

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/health"):
            info = self.server.services.describe()
            self._send(200, {"status": "ok", **info, "uptime_seconds": round(time.time() - self.server.started)})
            return
        if not self._authorized():
            self._send(*_error("invalid or missing bearer token", "invalid_api_key", 401))
            return
        if path == "/v1/models":
            self._send(200, {"object": "list", "data": self._models()})
            return
        if path.startswith("/v1/models/"):
            name = path[len("/v1/models/") :].removeprefix(MODEL_PREFIX)
            for m in self._models():
                if m["id"] == name:
                    self._send(200, m)
                    return
            self._send(*_error(f"model '{name}' not found", "model_not_found", 404))
            return
        self._send(*_error(f"no route for GET {path}", "not_found", 404))

    # --------------------------------------------------------------- POST

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        if not self._authorized():
            self._send(*_error("invalid or missing bearer token", "invalid_api_key", 401))
            return
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send(*_error(f"no route for POST {path}", "not_found", 404))
            return
        try:
            body = self._read_json()
            agent_name = str(body.get("model") or "assistant").removeprefix(MODEL_PREFIX)
            history, user_text, extra_system = history_from_openai(list(body.get("messages") or []))
        except (ValueError, json.JSONDecodeError) as e:
            self._send(*_error(f"bad request: {e}"))
            return
        services = self.server.services
        if agent_name not in services.agent_names():
            self._send(*_error(f"model '{agent_name}' not found; available: {', '.join(services.agent_names())}", "model_not_found", 404))
            return
        if extra_system:
            # Client system prompts ride along as the first user turn, so the agent's own prompt stays intact.
            from ..llm.base import Message

            history = [Message(role="user", content=f"Context from the client:\n{extra_system}"), Message(role="assistant", content="Understood."), *history]
        stream = bool(body.get("stream"))
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        if stream:
            self._stream(cid, created, agent_name, history, user_text)
        else:
            self._complete(cid, created, agent_name, history, user_text)

    def _run(self, agent_name: str, history: list[Any], user_text: str, on_event: Any = None) -> Any:
        with self.server.lock:
            return self.server.services.run(agent_name, user_text, history=history, on_event=on_event, source="api")

    def _complete(self, cid: str, created: int, agent_name: str, history: list[Any], user_text: str) -> None:
        try:
            res = self._run(agent_name, history, user_text)
        except ConfigError as e:
            self._send(*_error(str(e)))
            return
        except Exception as e:  # noqa: BLE001 - report provider failures as API errors
            self._send(*_error(f"{type(e).__name__}: {e}", "server_error", 500))
            return
        u = res.usage
        self._send(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": agent_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": res.text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens, "total_tokens": u.input_tokens + u.output_tokens},
                "agentkit": {"steps": res.steps, "tools": [c.name for c in res.tool_calls], "stop_reason": res.stop_reason},
            },
        )

    def _stream(self, cid: str, created: int, agent_name: str, history: list[Any], user_text: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def chunk(delta: dict[str, Any], finish: str | None = None) -> None:
            payload = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": agent_name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(b"data: " + _json(payload) + b"\n\n")
            self.wfile.flush()

        def on_event(kind: str, payload: dict[str, Any]) -> None:
            # Keep the connection alive while tools run; comments are ignored by clients.
            if kind == "tool_call":
                try:
                    self.wfile.write(f": tool {payload['call'].name}\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    pass

        try:
            chunk({"role": "assistant", "content": ""})
            res = self._run(agent_name, history, user_text, on_event)
            text = res.text or ""
            for i in range(0, len(text), 400):
                chunk({"content": text[i : i + 400]})
            chunk({}, "stop")
            u = res.usage
            final = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": agent_name, "choices": [],
                     "usage": {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens, "total_tokens": u.input_tokens + u.output_tokens}}
            self.wfile.write(b"data: " + _json(final) + b"\n\n")
        except Exception as e:  # noqa: BLE001
            chunk({"content": f"\n\n[agentkit error: {type(e).__name__}: {e}]"}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def make_server(services: Services, host: str = "127.0.0.1", port: int = 8765, *, api_key: str | None = None, quiet: bool = False) -> ApiServer:
    key = api_key if api_key is not None else (os.environ.get("AGENTKIT_API_KEY") or None)
    return ApiServer((host, port), services, api_key=key, quiet=quiet)


def serve_forever(server: ApiServer) -> None:
    host, port = server.server_address[:2]
    info = server.services.describe()
    log_stderr(
        f"agentkit api on http://{host}:{port}/v1 · agents as models: {', '.join(server.services.agent_names())} · "
        f"profile={info['default_profile']} ({info['model']}) · auth={'bearer' if server.api_key else 'none (localhost)'}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("", file=sys.stderr)
    finally:
        server.server_close()
