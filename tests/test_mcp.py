import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agentkit.config import AgentConfig
from agentkit.harness.loop import run_agent
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Response, ToolCall, Usage
from agentkit.mcp import (
    HttpTransport,
    McpClient,
    McpError,
    McpServerSpec,
    StdioTransport,
    connect_for_patterns,
    connect_server,
    mcp_tool_name,
    parse_mcp_config,
    servers_for_patterns,
)
from agentkit.mcp.config import resolve_secrets

FAKE = str(Path(__file__).parent / "fake_mcp_server.py")


def stdio_spec(**kw) -> McpServerSpec:
    return McpServerSpec(name="fake", command=sys.executable, args=[FAKE], timeout=10, **kw)


def test_stdio_client_lists_pages_and_calls_tools():
    client = McpClient("fake", StdioTransport(sys.executable, [FAKE], timeout=10))
    try:
        client.initialize()
        assert client.server_info["name"] == "fake"
        tools = client.list_tools()
        assert [t.name for t in tools] == ["echo", "delete_everything"]
        assert tools[0].read_only is True and tools[1].read_only is None
        # notification and server request are skipped; the matching response is returned
        assert client.call_tool("echo", {"text": "hi"}) == "echo: hi"
        with pytest.raises(McpError, match="refused"):
            client.call_tool("delete_everything")
        with pytest.raises(McpError, match="unknown tool"):
            client.call_tool("nope")
    finally:
        client.close()


def test_bridge_registers_tools_with_confirmation_rules():
    reg = ToolRegistry()
    conn = connect_server(stdio_spec(), reg)
    try:
        assert conn.registered == ["fake_echo", "fake_delete_everything"]
        echo = reg.get("fake_echo")
        assert echo.spec.read_only and not echo.spec.requires_confirmation
        assert echo.spec.untrusted  # an external server's output is external content
        assert "MCP server: fake" in echo.spec.description
        assert echo.spec.parameters["required"] == ["text"]
        delete = reg.get("fake_delete_everything")
        assert delete.spec.requires_confirmation and not delete.spec.read_only
        assert reg.call("fake_echo", {"text": "yo"}).content == "echo: yo"
        res = reg.call("fake_delete_everything", {})
        assert res.is_error and "refused" in res.content
    finally:
        conn.close()


def test_bridge_tool_filter_and_glob_resolution():
    reg = ToolRegistry()
    conn = connect_server(stdio_spec(tools=["echo"]), reg)
    try:
        assert reg.names() == ["fake_echo"]
        assert reg.resolve(["fake_*"]) == ["fake_echo"]
        assert reg.resolve(["nothing_*"]) == []  # a glob matching nothing is not an error
        with pytest.raises(KeyError):
            reg.resolve(["missing"])
    finally:
        conn.close()


def test_agent_loop_uses_mcp_tool():
    class Fake:
        name = "fake"
        model = "fake"
        capabilities = Capabilities()

        def __init__(self):
            self.n = 0

        def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
            self.n += 1
            if self.n == 1:
                assert [t.name for t in tools] == ["fake_echo"]
                return Response("", [ToolCall("1", "fake_echo", {"text": "ping"})], Usage(), "tool_use")
            assert messages[-1].role == "tool" and messages[-1].content == "echo: ping"
            return Response("done", [], Usage(), "end_turn")

    reg = ToolRegistry()
    conn = connect_server(stdio_spec(tools=["echo"]), reg)
    try:
        agent = AgentConfig(name="t", system="s", tools=["fake_*"], max_steps=3)
        result = run_agent(agent, Fake(), reg, "go")
        assert result.text == "done" and result.steps == 2
    finally:
        conn.close()


def test_config_parsing_secrets_and_pattern_matching(monkeypatch, tmp_path):
    monkeypatch.delenv("TEST_MCP_TOKEN", raising=False)
    raw = {
        "secret_commands": {"TEST_MCP_TOKEN": f"{sys.executable} -c \"print('tok-123')\""},
        "servers": {
            "github": {"url": "https://example.test/mcp", "headers": {"Authorization": "Bearer ${TEST_MCP_TOKEN}"}, "tools": ["issue_read"]},
            "fs": {"command": "npx", "args": ["-y", "server-fs"], "enabled": False},
        },
    }
    cfg = parse_mcp_config(raw)
    assert cfg.servers["github"].headers["Authorization"] == "Bearer tok-123"
    assert cfg.servers["github"].transport == "http" and cfg.servers["fs"].transport == "stdio"
    assert [s.name for s in cfg.enabled()] == ["github"]
    assert [s.name for s in servers_for_patterns(cfg, ["read_file", "github_*"])] == ["github"]
    assert servers_for_patterns(cfg, ["read_file"]) == []
    # only=: secrets run only when a listed server is built
    monkeypatch.delenv("TEST_MCP_TOKEN", raising=False)
    sub = parse_mcp_config(raw, only=["fs"])
    assert list(sub.servers) == ["fs"]
    # a server with neither url nor command is rejected
    from agentkit.config import ConfigError

    with pytest.raises(ConfigError):
        parse_mcp_config({"servers": {"bad": {}}})
    # resolve_secrets never overrides a set variable and skips failing commands
    env = {"A": "keep"}
    out = resolve_secrets({"A": "echo no", "B": f"{sys.executable} -c \"import sys; sys.exit(1)\""}, env=env)
    assert env == {"A": "keep"} and out == {}


def test_connect_for_patterns_reports_failures(tmp_path):
    reg = ToolRegistry()
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "mcp.yaml").write_text(
        "servers:\n  broken:\n    command: /definitely/not/here\n  fake:\n    command: " + sys.executable + "\n    args: ['" + FAKE + "']\n"
    )
    errors = []
    conns = connect_for_patterns(tmp_path, reg, ["broken_*", "fake_echo"], on_error=lambda spec, e: errors.append(spec.name))
    try:
        assert errors == ["broken"]
        assert [c.spec.name for c in conns] == ["fake"]
        assert reg.resolve(["fake_echo"]) == ["fake_echo"]
        assert connect_for_patterns(tmp_path, ToolRegistry(), ["read_file"]) == []
    finally:
        for c in conns:
            c.close()


def test_tool_name_sanitised():
    assert mcp_tool_name("github", "issue_read") == "github_issue_read"
    assert mcp_tool_name("my server", "do.thing/x") == "my_server_do_thing_x"
    assert len(mcp_tool_name("s" * 40, "t" * 40)) == 64


# ---------------------------------------------------------------- Streamable HTTP


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        msg = json.loads(self.rfile.read(length))
        if self.headers.get("Authorization") != "Bearer secret":
            self.send_response(401)
            self.end_headers()
            return
        if "id" not in msg:  # notification
            self.send_response(202)
            self.end_headers()
            return
        rid = msg["id"]
        if msg["method"] == "initialize":
            body = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "http-fake"}}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "sess-1")
            self.end_headers()
            self.wfile.write(body.encode())
        elif msg["method"] == "tools/list":
            assert self.headers.get("Mcp-Session-Id") == "sess-1"
            body = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())
        else:  # tools/call answered over SSE, with an unrelated event first
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            other = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
            reply = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "via sse"}]}})
            self.wfile.write(f"event: message\ndata: {other}\n\nevent: message\ndata: {reply}\n\n".encode())

    def do_DELETE(self):
        self.send_response(200)
        self.end_headers()


@pytest.fixture
def http_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/mcp"
    server.shutdown()


def test_http_transport_json_and_sse(http_server):
    client = McpClient("h", HttpTransport(http_server, headers={"Authorization": "Bearer secret"}, timeout=10))
    try:
        client.initialize()
        assert client.server_info["name"] == "http-fake"
        assert client.transport.session_id == "sess-1"
        assert [t.name for t in client.list_tools()] == ["t"]
        assert client.call_tool("t", {}) == "via sse"
    finally:
        client.close()


def test_http_transport_bad_credentials(http_server):
    client = McpClient("h", HttpTransport(http_server, headers={"Authorization": "Bearer wrong"}, timeout=10))
    with pytest.raises(McpError, match="credentials"):
        client.initialize()
    client.close()
