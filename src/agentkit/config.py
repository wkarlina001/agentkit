"""Configuration loading: project root, .env, model profiles, agent files, memory."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(Exception):
    """Raised for missing or invalid configuration."""


# --------------------------------------------------------------------------- root


def project_root() -> Path:
    """Locate the project root.

    AGENTKIT_HOME wins. Otherwise walk up from the current directory until a
    `config/models.yaml` is found. Falls back to the current directory.
    """
    env = os.environ.get("AGENTKIT_HOME")
    if env:
        return Path(env).expanduser().resolve()
    cur = Path.cwd().resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "config" / "models.yaml").exists():
            return candidate
    return cur


def load_dotenv(root: Path) -> None:
    """Load KEY=VALUE lines from `<root>/.env` without overriding existing variables."""
    path = root / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def expand_env(value: Any) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} in strings. Unset vars become ''."""
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            return os.environ.get(name, default if default is not None else "")

        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


# ------------------------------------------------------------------------ models


@dataclass
class ModelProfile:
    name: str
    provider: str  # "anthropic" | "openai_compat"
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    native_tools: bool = True
    max_tokens: int = 4096
    effort: str | None = None
    context_window: int = 32_768
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0
    digest: str | None = None  # optional pin of the model build (Ollama digest prefix); doctor warns when the pulled build differs
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = (
        "provider",
        "model",
        "base_url",
        "api_key_env",
        "native_tools",
        "max_tokens",
        "effort",
        "context_window",
        "input_cost_per_mtok",
        "output_cost_per_mtok",
        "digest",
    )

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "ModelProfile":
        if "provider" not in raw or "model" not in raw:
            raise ConfigError(f"profile '{name}' needs 'provider' and 'model'")
        known = {k: raw[k] for k in cls._KNOWN if k in raw}
        extra = {k: v for k, v in raw.items() if k not in cls._KNOWN}
        return cls(name=name, extra=extra, **known)


@dataclass
class ModelsConfig:
    default_profile: str
    profiles: dict[str, ModelProfile]

    def get(self, name: str) -> ModelProfile:
        try:
            return self.profiles[name]
        except KeyError:
            raise ConfigError(
                f"unknown profile '{name}'. Known: {', '.join(sorted(self.profiles))}"
            ) from None


def load_models(root: Path) -> ModelsConfig:
    path = root / "config" / "models.yaml"
    if not path.exists():
        raise ConfigError(f"missing {path}")
    raw = expand_env(yaml.safe_load(path.read_text()) or {})
    profiles_raw = raw.get("profiles") or {}
    if not profiles_raw:
        raise ConfigError("config/models.yaml defines no profiles")
    profiles = {name: ModelProfile.from_dict(name, cfg) for name, cfg in profiles_raw.items()}
    default = raw.get("default_profile") or next(iter(profiles))
    if default not in profiles:
        raise ConfigError(f"default_profile '{default}' is not a defined profile")
    return ModelsConfig(default_profile=default, profiles=profiles)


def resolve_profile(
    models: ModelsConfig, agent_profile: str | None, cli_profile: str | None
) -> ModelProfile:
    """Precedence: --profile flag > AGENT_PROVIDER env > agent file > default."""
    name = cli_profile or os.environ.get("AGENT_PROVIDER") or agent_profile or models.default_profile
    return models.get(name)


# ------------------------------------------------------------------------ agents


@dataclass
class AgentConfig:
    name: str
    system: str
    description: str = ""
    profile: str | None = None
    tools: list[str] = field(default_factory=list)  # names or globs such as github_*
    max_steps: int = 8
    use_memory: bool = True
    confirm: list[str] = field(default_factory=list)  # always ask before these tools
    auto_approve: list[str] = field(default_factory=list)  # never ask for these, even if the tool asks by default
    skills: list[str] = field(default_factory=list)  # skill names or globs, on top of skills that name this agent
    episodes: bool = True  # recall similar past runs into the prompt
    plan: bool = False  # write a short plan before the first step
    verify: bool = False  # check the final answer against the request; one corrective retry
    compact_at_tokens: int | None = None  # compact the conversation above this; default 60% of the model's window
    escalate_to: str | None = None  # model profile to retry on when a run fails (see harness.context)
    max_tool_result_chars: int = 8000  # longer tool results are shortened to what bears on the request; 0 disables
    # After external content (a file, a page, search results, command output) has entered the
    # conversation, a tool that changes something runs only if the plan named it, auto_approve
    # lists it, or a human confirms it. A blanket --yes does not count. See harness.loop.Guard.
    guard: bool = True


def agents_dir(root: Path) -> Path:
    return root / "config" / "agents"


def list_agents(root: Path) -> list[str]:
    d = agents_dir(root)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


def load_agent(root: Path, name: str) -> AgentConfig:
    path = agents_dir(root) / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"unknown agent '{name}'. Known: {', '.join(list_agents(root)) or 'none'}")
    raw = expand_env(yaml.safe_load(path.read_text()) or {})
    if "system" not in raw:
        raise ConfigError(f"agent '{name}' has no 'system' prompt")
    return AgentConfig(
        name=raw.get("name", name),
        system=str(raw["system"]).strip(),
        description=raw.get("description", ""),
        profile=raw.get("profile"),
        tools=list(raw.get("tools") or []),
        max_steps=int(raw.get("max_steps", 8)),
        use_memory=bool(raw.get("use_memory", True)),
        confirm=list(raw.get("confirm") or []),
        auto_approve=list(raw.get("auto_approve") or []),
        skills=list(raw.get("skills") or []),
        episodes=bool(raw.get("episodes", True)),
        plan=bool(raw.get("plan", False)),
        verify=bool(raw.get("verify", False)),
        compact_at_tokens=int(raw["compact_at_tokens"]) if raw.get("compact_at_tokens") else None,
        escalate_to=raw.get("escalate_to") or None,
        max_tool_result_chars=int(raw.get("max_tool_result_chars", 8000)),
        guard=bool(raw.get("guard", True)),
    )


# ------------------------------------------------------------------------- tools


@dataclass
class SandboxConfig:
    """Where model-written Python runs. Not a security boundary: a subprocess with a scrubbed
    environment, a timeout and its own working folder. `run_python` asks before running."""

    python: str = ""  # interpreter; empty = ~/.venvs/agentkit-sandbox/bin/python if present, else this one
    workspace: str = "data/workspace"  # working directory; files the code writes land here
    timeout_seconds: int = 60
    max_output_chars: int = 8000
    packages: list[str] = field(default_factory=lambda: ["pandas", "pyarrow", "matplotlib", "duckdb"])


@dataclass
class FilesConfig:
    """Which paths the file tools may touch."""

    roots: list[str] = field(default_factory=lambda: [".", "~/Downloads", "~/Desktop", "~/Documents"])
    deny: list[str] = field(
        default_factory=lambda: [".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", ".netrc"]
    )
    max_chars: int = 20_000


@dataclass
class ToolsConfig:
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    files: FilesConfig = field(default_factory=FilesConfig)


def load_tools_config(root: Path) -> ToolsConfig:
    """Read config/tools.yaml; every key is optional and defaults apply when the file is absent."""
    path = root / "config" / "tools.yaml"
    raw = expand_env(yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    if not isinstance(raw, dict):
        raise ConfigError("config/tools.yaml must be a mapping")
    return ToolsConfig(
        sandbox=SandboxConfig(**_pick(raw.get("sandbox") or {}, SandboxConfig)),
        files=FilesConfig(**_pick(raw.get("files") or {}, FilesConfig)),
    )


# --------------------------------------------------------------------------- rag


@dataclass
class EmbeddingsConfig:
    backend: str = "openai_compat"  # openai_compat | sentence_transformers
    model: str = "bge-m3"
    base_url: str | None = None
    api_key_env: str | None = None
    batch_size: int = 32


@dataclass
class RerankerConfig:
    backend: str = "none"  # fastembed | none
    model: str = ""


@dataclass
class RagConfig:
    data_dir: str = "data"
    chunk_chars: int = 1800
    chunk_overlap_paragraphs: int = 1
    candidates: int = 24
    top_k: int = 6
    whole_doc_fraction: float = 0.6
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)


@dataclass
class EpisodesConfig:
    """Episodic memory (harness.episodes). `embed` adds vector recall; off by default because
    embedding every request on a one-model laptop swaps the chat model out of memory."""

    embed: bool = False
    k: int = 3
    min_similarity: float = 0.45


def load_episodes_config(root: Path) -> EpisodesConfig:
    path = root / "config" / "models.yaml"
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    section = (raw or {}).get("episodes") or {}
    return EpisodesConfig(**_pick(section, EpisodesConfig)) if isinstance(section, dict) else EpisodesConfig()


@dataclass
class OpsConfig:
    """Operations (agentkit stats / prune, run logs). `redact_logs` masks emails, credentials and
    home paths in run logs as they are written; `retention_days` is the default for `agentkit prune`."""

    redact_logs: bool = False
    retention_days: int = 90


def load_ops_config(root: Path) -> OpsConfig:
    path = root / "config" / "models.yaml"
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    section = (raw or {}).get("ops") or {}
    return OpsConfig(**_pick(section, OpsConfig)) if isinstance(section, dict) else OpsConfig()


def _pick(raw: dict[str, Any], cls: type) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in names}


def load_rag_config(root: Path) -> RagConfig:
    path = root / "config" / "models.yaml"
    raw = expand_env(yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    rag_raw = dict(raw.get("rag") or {})
    rag_raw.pop("embeddings", None)
    rag_raw.pop("reranker", None)
    return RagConfig(
        **_pick(rag_raw, RagConfig),
        embeddings=EmbeddingsConfig(**_pick(raw.get("embeddings") or {}, EmbeddingsConfig)),
        reranker=RerankerConfig(**_pick(raw.get("reranker") or {}, RerankerConfig)),
    )


# ------------------------------------------------------------------------ memory


def load_memory_profile(root: Path) -> str:
    path = root / "memory" / "profile.md"
    return path.read_text().strip() if path.exists() else ""
