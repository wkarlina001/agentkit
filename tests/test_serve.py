import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from agentkit.config import load_models
from agentkit.harness.registry import ToolRegistry
from agentkit.llm.base import Capabilities, Response, ToolCall, Usage
from agentkit.mcp.client import McpClient, StdioTransport
from agentkit.serve import Services, history_from_openai
from agentkit.serve.mcp_server import TOOLS, McpServer
from agentkit.serve.openai_api import make_server

REPO = Path(__file__).resolve().parents[1]


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.capabilities = Capabilities()

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.last_messages = list(messages)
        self.last_system = system
        return self.scripted.pop(0)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "config" / "agents").mkdir(parents=True)
    (tmp_path / "config" / "models.yaml").write_text(
        yaml.safe_dump({"default_profile": "fake", "profiles": {"fake": {"provider": "openai_compat", "model": "fake-1", "base_url": "http://localhost:1"}}})
    )
    (tmp_path / "config" / "agents" / "assistant.yaml").write_text(
        yaml.safe_dump({"name": "assistant", "description": "Plain helper.", "system": "Be brief.", "tools": ["ping"], "max_steps": 3})
    )
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "profile.md").write_text("# Profile\n\n- Role: tester.\n")
    (tmp_path / "notes" / "papers").mkdir(parents=True)
    (tmp_path / "notes" / "papers" / "2026-12-31-scope.md").write_text("---\ntitle: SCOPE\ntype: paper\ndate: 2026-12-31\ntags: [atm]\n---\n# SCOPE\n\n**One line:** Readback monitoring.\n")
    return tmp_path


def services_for(root, provider: FakeProvider) -> Services:
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def ping(message: str = "pong") -> str:
        """Echo."""
        return f"ping ok: {message}"

    return Services(root=root, models=load_models(root), registry=reg, provider_factory=lambda prof: provider)


def test_history_from_openai():
    msgs = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "tool", "content": "ignored"},
        {"role": "user", "content": [{"type": "text", "text": "what "}, {"type": "text", "text": "now?"}]},
    ]
    history, last, system = history_from_openai(msgs)
    assert [m.role for m in history] == ["user", "assistant"] and history[1].content == "hello"
    assert last == "what \nnow?" and system == "You are terse."
    with pytest.raises(ValueError):
        history_from_openai([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    with pytest.raises(ValueError):
        history_from_openai([])


def test_mcp_server_handles_requests(root):
    provider = FakeProvider([Response("The answer is 4.", [], Usage(), "end_turn")])
    server = McpServer(services_for(root, provider))

    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "agentkit" and "tools" in init["result"]["capabilities"]
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and server.initialized
    assert server.handle({"jsonrpc": "2.0", "id": 7, "result": {}}) is None

    tools = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"ask_docs", "search_docs", "run_agent", "list_agents", "paper_note", "list_notes", "research", "remember"} <= names
    assert all("inputSchema" in t for t in tools) and tools == TOOLS

    agents = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_agents", "arguments": {}}})["result"]
    assert agents["isError"] is False and "assistant: Plain helper." in agents["content"][0]["text"]

    run = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "run_agent", "arguments": {"agent": "assistant", "input": "2+2?"}}})
    assert run["result"]["content"][0]["text"] == "The answer is 4." and run["result"]["isError"] is False
    assert "Role: tester" in provider.last_system  # memory profile injected

    notes = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_notes", "arguments": {"tag": "atm"}}})["result"]
    assert "SCOPE" in notes["content"][0]["text"] and "Readback monitoring." in notes["content"][0]["text"]

    missing = server.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "run_agent", "arguments": {"agent": "assistant"}}})["result"]
    assert missing["isError"] is True and "missing argument" in missing["content"][0]["text"]
    unknown_agent = server.handle({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "run_agent", "arguments": {"agent": "nope", "input": "x"}}})["result"]
    assert unknown_agent["isError"] is True and "unknown agent" in unknown_agent["content"][0]["text"]
    unknown_tool = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "zap", "arguments": {}}})["result"]
    assert unknown_tool["isError"] is True

    bad = server.handle({"jsonrpc": "2.0", "id": 10, "method": "nothing/here"})
    assert bad["error"]["code"] == -32601

    mem = server.handle({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "remember", "arguments": {"fact": "Likes tea."}}})["result"]
    assert mem["isError"] is False and "remembered" in mem["content"][0]["text"] and "Likes tea." in (root / "memory" / "profile.md").read_text()


def test_mcp_server_resources(root):
    server = McpServer(services_for(root, FakeProvider([])))
    res = server.handle({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})["result"]["resources"]
    assert res == [{"uri": "agentkit://notes/papers/2026-12-31-scope.md", "name": "2026-12-31-scope", "mimeType": "text/markdown"}]
    read = server.handle({"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": res[0]["uri"]}})["result"]["contents"][0]
    assert read["text"].startswith("---\ntitle: SCOPE") and read["mimeType"] == "text/markdown"
    for uri in ("agentkit://notes/../config/models.yaml", "agentkit://secrets/x.md", "file:///etc/passwd", "agentkit://notes/"):
        err = server.handle({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": uri}})
        assert "error" in err and err["error"]["code"] == -32602, uri


def test_mcp_server_over_stdio_with_own_client():
    """The real server process, driven by agentkit's own MCP client. No model is called."""
    transport = StdioTransport(sys.executable, ["-m", "agentkit.serve.mcp_server", "--root", str(REPO)], cwd=str(REPO), timeout=60.0)
    client = McpClient(name="self", transport=transport)
    try:
        info = client.initialize()
        assert client.server_info.get("name") == "agentkit" and info["protocolVersion"] == "2025-06-18"
        tools = client.list_tools()
        assert {t.name for t in tools} >= {"ask_docs", "run_agent", "list_notes"}
        ask = next(t for t in tools if t.name == "ask_docs")
        assert ask.read_only is True
        out = client.call_tool("list_agents", {})
        assert "doc-qa" in out and "paper-notes" in out
    finally:
        transport.close()


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, json.loads(r.read().decode())


def _post(url, body, headers=None, raw=False):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = r.read()
        return r.status, (payload.decode() if raw else json.loads(payload.decode()))


@pytest.fixture
def api(root):
    provider = FakeProvider([])
    server = make_server(services_for(root, provider), "127.0.0.1", 0, api_key=None, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, provider
    server.shutdown()
    server.server_close()


def test_openai_api_models_and_completion(api):
    base, provider = api
    status, health = _get(f"{base}/health")
    assert status == 200 and health["status"] == "ok" and health["model"] == "fake-1"
    status, models = _get(f"{base}/v1/models")
    assert status == 200 and [m["id"] for m in models["data"]] == ["assistant"] and models["data"][0]["owned_by"] == "agentkit"
    status, one = _get(f"{base}/v1/models/agentkit/assistant")
    assert status == 200 and one["id"] == "assistant"

    provider.scripted = [
        Response("", [ToolCall(id="1", name="ping", args={"message": "x"})], Usage(input_tokens=10, output_tokens=2), "tool_use"),
        Response("pong said: ping ok: x", [], Usage(input_tokens=20, output_tokens=5), "end_turn"),
    ]
    body = {"model": "assistant", "messages": [{"role": "system", "content": "Terse."}, {"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "ping x"}]}
    status, out = _post(f"{base}/v1/chat/completions", body)
    assert status == 200 and out["object"] == "chat.completion" and out["model"] == "assistant"
    assert out["choices"][0]["message"]["content"] == "pong said: ping ok: x" and out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37} and out["agentkit"]["tools"] == ["ping"]
    # the client system prompt and the earlier turns reached the model
    contents = [m.content for m in provider.last_messages]
    assert any("Terse." in c for c in contents) and "earlier" in contents


def test_openai_api_streaming_and_errors(api):
    base, provider = api
    provider.scripted = [Response("streamed reply " * 60, [], Usage(input_tokens=5, output_tokens=5), "end_turn")]
    status, text = _post(f"{base}/v1/chat/completions", {"model": "assistant", "stream": True, "messages": [{"role": "user", "content": "go"}]}, raw=True)
    assert status == 200
    events = [ln[6:] for ln in text.splitlines() if ln.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert joined == "streamed reply " * 60 and len([c for c in chunks if c["choices"]]) >= 4
    assert any(c["choices"] and c["choices"][0]["finish_reason"] == "stop" for c in chunks)
    assert chunks[-1]["usage"]["total_tokens"] == 10

    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{base}/v1/chat/completions", {"model": "nope", "messages": [{"role": "user", "content": "x"}]})
    assert e.value.code == 404 and "assistant" in json.loads(e.value.read().decode())["error"]["message"]
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{base}/v1/chat/completions", {"model": "assistant", "messages": []})
    assert e.value.code == 400

    def boom(**kw):
        raise RuntimeError("model down")

    provider.complete = boom
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{base}/v1/chat/completions", {"model": "assistant", "messages": [{"role": "user", "content": "x"}]})
    assert e.value.code == 500 and "model down" in json.loads(e.value.read().decode())["error"]["message"]


def test_openai_api_bearer_auth(root):
    server = make_server(services_for(root, FakeProvider([])), "127.0.0.1", 0, api_key="s3cret", quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(f"{base}/v1/models")
        assert e.value.code == 401
        status, _ = _get(f"{base}/v1/models", headers={"Authorization": "Bearer s3cret"})
        assert status == 200
        status, _ = _get(f"{base}/health")  # health stays open for probes
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()
