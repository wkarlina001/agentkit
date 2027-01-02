"""Expose an MCP server's tools in the harness registry as `<server>_<tool>`."""

from __future__ import annotations

import atexit
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..harness.registry import ToolRegistry
from .client import HttpTransport, McpClient, McpError, McpTool, StdioTransport
from .config import McpConfig, McpServerSpec, parse_mcp_config, read_mcp_yaml, server_names

_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")


def mcp_tool_name(server: str, tool: str) -> str:
    """Registry name for a server tool: letters, digits, _ and -, at most 64 chars (OpenAI's limit)."""
    name = _NAME_RE.sub("_", f"{server}_{tool}")
    return name[:64]


@dataclass
class McpConnection:
    spec: McpServerSpec
    client: McpClient
    tools: list[McpTool]
    registered: list[str] = field(default_factory=list)

    def close(self) -> None:
        self.client.close()


def make_transport(spec: McpServerSpec) -> StdioTransport | HttpTransport:
    if spec.url:
        return HttpTransport(spec.url, headers=spec.headers, timeout=spec.timeout)
    return StdioTransport(spec.command, spec.args, env=spec.env, timeout=spec.timeout)


def _wrap(client: McpClient, tool: McpTool, timeout: float) -> Callable[..., str]:
    def call(**arguments: object) -> str:
        return client.call_tool(tool.name, dict(arguments), timeout=timeout)

    call.__name__ = tool.name
    return call


def select_tools(spec: McpServerSpec, tools: list[McpTool]) -> list[McpTool]:
    chosen = [t for t in tools if (spec.tools is None or t.name in spec.tools) and t.name not in spec.exclude]
    if spec.tools:
        order = {n: i for i, n in enumerate(spec.tools)}
        chosen.sort(key=lambda t: order.get(t.name, len(order)))
    return chosen


def connect_server(spec: McpServerSpec, registry: ToolRegistry | None = None) -> McpConnection:
    """Start or reach the server, list its tools and register the selected ones."""
    client = McpClient(spec.name, make_transport(spec))
    try:
        client.initialize()
        tools = client.list_tools()
    except McpError:
        client.close()
        raise
    conn = McpConnection(spec=spec, client=client, tools=tools)
    if registry is not None:
        for t in select_tools(spec, tools):
            name = mcp_tool_name(spec.name, t.name)
            if registry.get(name) is not None:
                registry.unregister(name)
            read_only = bool(t.read_only)
            desc = t.description.strip() or t.title or t.name
            registry.register_raw(
                name=name,
                description=f"{desc} (MCP server: {spec.name})",
                parameters=t.input_schema,
                fn=_wrap(client, t, spec.timeout),
                read_only=read_only,
                # Anything that is not declared read-only may change the outside world: ask.
                requires_confirmation=spec.confirm_all or not read_only,
                untrusted=True,  # an external server's results are external content
            )
            conn.registered.append(name)
    atexit.register(conn.close)
    return conn


def _mentions(name: str, patterns: list[str]) -> bool:
    prefix = name + "_"
    return any(p.startswith(prefix) or p == name or p == f"{name}*" for p in patterns)


def servers_for_patterns(cfg: McpConfig, patterns: list[str]) -> list[McpServerSpec]:
    """Servers an agent needs: those whose `<name>_` prefix starts one of its tool patterns."""
    return [spec for spec in cfg.enabled() if _mentions(spec.name, patterns)]


def connect_for_patterns(
    root: Path,
    registry: ToolRegistry,
    patterns: list[str],
    *,
    on_error: Callable[[McpServerSpec, Exception], None] | None = None,
    cfg: McpConfig | None = None,
) -> list[McpConnection]:
    """Connect every server the patterns refer to. Failures are reported, not raised.

    Only the servers mentioned are built, so their secret commands run only when needed.
    """
    if cfg is None:
        raw = read_mcp_yaml(root)
        needed = [n for n in server_names(raw) if _mentions(n, patterns)]
        if not needed:
            return []
        cfg = parse_mcp_config(raw, only=needed)
    conns: list[McpConnection] = []
    for spec in servers_for_patterns(cfg, patterns):
        try:
            conns.append(connect_server(spec, registry))
        except Exception as e:  # noqa: BLE001 - one server down must not stop the agent
            if on_error:
                on_error(spec, e)
    return conns
