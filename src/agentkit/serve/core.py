"""One object that holds config, providers and tool connections for a serving process, with the
operations the MCP server and the HTTP API expose. Nothing here prints: servers own their output."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from ..config import (
    AgentConfig,
    ConfigError,
    ModelProfile,
    ModelsConfig,
    list_agents,
    load_agent,
    load_dotenv,
    load_memory_profile,
    load_models,
    project_root,
    resolve_profile,
)
from ..harness import RunLog, RunResult, ToolRegistry, default_registry, run_agent
from ..llm import make_provider
from ..llm.base import Message, Provider

EventHandler = Callable[[str, dict[str, Any]], None]


@dataclass
class Services:
    root: Path
    models: ModelsConfig
    registry: ToolRegistry
    profile: str | None = None  # overrides every agent's profile when set
    approve_all: bool = False  # approve gated tools (run_python, write_file, remember...) without asking
    provider_factory: Callable[[ModelProfile], Provider] = make_provider
    _providers: dict[str, Provider] = field(default_factory=dict)
    _connected: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)

    @classmethod
    def open(cls, root: Path | None = None, *, profile: str | None = None, approve_all: bool = False) -> Services:
        root = (root or project_root()).resolve()
        load_dotenv(root)
        import agentkit.tools  # noqa: F401  registers the built-in tools

        return cls(root=root, models=load_models(root), registry=default_registry, profile=profile, approve_all=approve_all)

    # ------------------------------------------------------------------ agents

    def agent_names(self) -> list[str]:
        return list_agents(self.root)

    def agent(self, name: str) -> AgentConfig:
        return load_agent(self.root, name)

    def provider_for(self, agent: AgentConfig | None = None) -> Provider:
        prof = resolve_profile(self.models, agent.profile if agent else None, self.profile)
        key = f"{prof.name}:{prof.model}"
        if key not in self._providers:
            self._providers[key] = self.provider_factory(prof)
        return self._providers[key]

    def connect_tools(self, agent: AgentConfig) -> None:
        """Connect the MCP servers an agent's tool patterns refer to, once per agent."""
        if agent.name in self._connected:
            return
        self._connected.add(agent.name)
        from ..mcp import connect_for_patterns

        connect_for_patterns(
            self.root, self.registry, agent.tools, on_error=lambda spec, e: self.errors.append(f"mcp {spec.name}: {e}")
        )

    def run(
        self,
        agent_name: str,
        text: str,
        *,
        history: list[Message] | None = None,
        on_event: EventHandler | None = None,
        source: str = "serve",
    ) -> RunResult:
        agent = self.agent(agent_name)
        self.connect_tools(agent)
        provider = self.provider_for(agent)
        memory = load_memory_profile(self.root) if agent.use_memory else ""
        log = RunLog(self.root, f"{source}-{agent.name}", provider.name)
        confirm = (lambda call: True) if self.approve_all else None
        from ..harness import finish_run, prepare_run, run_with_escalation

        prepared = prepare_run(self.root, agent, text)

        def attempt(p: Provider, cfg: AgentConfig) -> RunResult:
            return run_agent(
                cfg, p, self.registry, text, history=history, memory_profile=memory, extra_system=prepared.extra_system,
                confirm=confirm, run_log=log, on_event=on_event,
            )

        def stronger(name: str) -> Provider:
            return self.provider_for(AgentConfig(name=agent.name, system="", profile=name))

        try:
            result, used = run_with_escalation(
                attempt, prepared.agent, provider, escalate_provider=stronger,
                on_escalate=lambda name, why: log.write("escalate", to=name, reason=why),
            )
        except Exception as e:
            log.write("error", error=f"{type(e).__name__}: {e}")
            raise
        finish_run(self.root, agent, text, result, profile=used or provider.name, run_path=str(log.path.relative_to(self.root)))
        return result

    # --------------------------------------------------------------- documents

    def ask(self, question: str, *, doc: str | None = None, k: int | None = None, whole: bool | None = None) -> Any:
        from ..rag.ask import ask_documents
        from ..rag.service import get_rag_service

        provider = self.provider_for(None)
        prof = resolve_profile(self.models, None, self.profile)
        svc = get_rag_service(self.root)
        log = RunLog(self.root, "serve-ask", prof.name)
        log.write("request", question=question, doc=doc, k=k, whole=whole)
        ans = ask_documents(
            question, svc, provider, context_window=prof.context_window, doc=doc, k=k, whole=whole,
            extra_context=load_memory_profile(self.root), on_retrieval=lambda hits: log.write("retrieval", hits=hits),
        )
        log.write("done", mode=ans.mode, text=ans.text, cited=ans.cited, dropped=ans.dropped_citations, usage=ans.usage.as_dict())
        return ans

    def search(self, query: str, *, k: int = 6, doc: str | None = None) -> str:
        from ..rag.answer import format_passages
        from ..rag.service import get_rag_service

        svc = get_rag_service(self.root)
        hits = svc.retriever.search(query, k=k, doc_ids=svc.resolve_doc_ids(doc))
        if not hits:
            return "No passages found. Nothing indexed yet? Run: agentkit ingest <folder>"
        return format_passages(hits)[0]

    def documents(self) -> list[dict[str, Any]]:
        from ..rag.service import get_rag_service

        return get_rag_service(self.root).store.list_docs()

    # ------------------------------------------------------------ notes, research

    def paper_note(self, source: str, tags: list[str] | None = None) -> Any:
        from ..tasks.papernotes import make_paper_note

        return make_paper_note(source, self.root, self.provider_for(None), memory_profile=load_memory_profile(self.root), tags=tags or [])

    def research(self, question: str, *, max_sources: int = 6) -> Any:
        from ..watch.research import deep_research

        return deep_research(
            question, self.provider_for(None), root=self.root, profile_text=load_memory_profile(self.root), max_sources=max_sources
        )

    def notes(self, *, since: str | None = None, tag: str | None = None, limit: int = 30) -> list[Any]:
        from ..notes import list_notes

        return list_notes(self.root, since=since, tag=tag)[:limit]

    def remember(self, fact: str) -> str:
        from ..tools.memory import remember_fact

        added, path, size = remember_fact(self.root, fact)
        return f"{'remembered' if added else 'already there'} in {path.relative_to(self.root)} ({size:,} chars)"

    def describe(self) -> dict[str, Any]:
        prof = resolve_profile(self.models, None, self.profile)
        return {"name": "agentkit", "version": __version__, "root": str(self.root), "default_profile": prof.name, "model": prof.model}


# ------------------------------------------------------------- chat history


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return "" if content is None else str(content)


def history_from_openai(messages: list[dict[str, Any]]) -> tuple[list[Message], str, str]:
    """Split an OpenAI-style message list into (earlier turns, the last user message, extra system text).

    Tool messages are dropped (our loop keeps its own tool transcript); system messages are
    joined and returned separately so the caller can add them to the agent's context.
    """
    if not messages:
        raise ValueError("messages is empty")
    turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not turns or turns[-1].get("role") != "user":
        raise ValueError("the last message must come from the user")
    system = "\n\n".join(_text_of(m.get("content")) for m in messages if m.get("role") == "system").strip()
    history = [Message(role=m["role"], content=_text_of(m.get("content"))) for m in turns[:-1]]
    return history, _text_of(turns[-1].get("content")), system


def log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


__all__ = ["ConfigError", "Services", "history_from_openai", "log_stderr"]
