"""config/mcp.yaml: external tool servers and how to reach them."""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..config import ConfigError, expand_env


@dataclass
class McpServerSpec:
    name: str
    command: str = ""  # stdio server: executable (args separate)
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""  # Streamable HTTP server
    headers: dict[str, str] = field(default_factory=dict)
    tools: list[str] | None = None  # only expose these tool names (None = all)
    exclude: list[str] = field(default_factory=list)
    enabled: bool = True
    timeout: float = 60.0
    confirm_all: bool = False  # ask before every tool, read-only ones included

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"

    def validate(self) -> None:
        if bool(self.url) == bool(self.command):
            raise ConfigError(f"mcp server '{self.name}': give exactly one of `url` or `command`")
        if self.tools is not None and not isinstance(self.tools, list):
            raise ConfigError(f"mcp server '{self.name}': `tools` must be a list")


@dataclass
class McpConfig:
    servers: dict[str, McpServerSpec] = field(default_factory=dict)
    secret_commands: dict[str, str] = field(default_factory=dict)

    def enabled(self) -> list[McpServerSpec]:
        return [s for s in self.servers.values() if s.enabled]

    def get(self, name: str) -> McpServerSpec:
        try:
            return self.servers[name]
        except KeyError:
            raise ConfigError(f"unknown MCP server '{name}'. Known: {', '.join(sorted(self.servers)) or 'none'}") from None


def resolve_secrets(commands: dict[str, str], *, env: dict[str, str] | None = None) -> dict[str, str]:
    """For each VAR not already set, run its command (no shell) and use the output.

    The values are put in the process environment so ${VAR} expands everywhere, including
    for the watcher's GitHub search. Returns what was resolved; a failing command is skipped.
    """
    target = os.environ if env is None else env
    resolved: dict[str, str] = {}
    for var, cmd in commands.items():
        if target.get(var):
            continue
        try:
            out = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=20, check=False)  # noqa: S603
        except (OSError, subprocess.TimeoutExpired, ValueError):
            continue
        value = out.stdout.strip()
        if out.returncode == 0 and value:
            target[var] = value
            resolved[var] = value
    return resolved


def server_names(raw: dict[str, Any]) -> list[str]:
    servers = raw.get("servers") or {} if isinstance(raw, dict) else {}
    return [str(n) for n in servers]


def parse_mcp_config(raw: dict[str, Any], *, only: Collection[str] | None = None) -> McpConfig:
    """Build the config. Secret commands run only when at least one server is being built,
    so agents that use no MCP server never shell out for a token."""
    if not isinstance(raw, dict):
        raise ConfigError("config/mcp.yaml must be a mapping")
    secrets = {str(k): str(v) for k, v in (raw.get("secret_commands") or {}).items()}
    servers_in = raw.get("servers") or {}
    if not isinstance(servers_in, dict):
        raise ConfigError("config/mcp.yaml: `servers` must be a mapping")
    names = [str(n) for n in servers_in if only is None or str(n) in only]
    if names:
        resolve_secrets(secrets)
    servers: dict[str, McpServerSpec] = {}
    for name in names:
        cfg = expand_env(servers_in[name])
        if not isinstance(cfg, dict):
            raise ConfigError(f"mcp server '{name}' must be a mapping")
        spec = McpServerSpec(
            name=str(name),
            command=str(cfg.get("command") or ""),
            args=[str(a) for a in (cfg.get("args") or [])],
            env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
            url=str(cfg.get("url") or ""),
            headers={str(k): str(v) for k, v in (cfg.get("headers") or {}).items()},
            tools=list(cfg["tools"]) if cfg.get("tools") is not None else None,
            exclude=list(cfg.get("exclude") or []),
            enabled=bool(cfg.get("enabled", True)),
            timeout=float(cfg.get("timeout", 60)),
            confirm_all=bool(cfg.get("confirm_all", False)),
        )
        spec.validate()
        servers[spec.name] = spec
    return McpConfig(servers=servers, secret_commands=secrets)


def read_mcp_yaml(root: Path) -> dict[str, Any]:
    path = root / "config" / "mcp.yaml"
    if not path.exists():
        return {}
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"config/mcp.yaml: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError("config/mcp.yaml must be a mapping")
    return raw


def load_mcp_config(root: Path, *, only: Collection[str] | None = None) -> McpConfig:
    return parse_mcp_config(read_mcp_yaml(root), only=only)
