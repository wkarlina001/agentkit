"""What goes around a run: skills offered, episodes recalled, the episode recorded afterwards,
and escalation to a stronger profile when a run fails.

Every caller of run_agent (chat, the API and MCP servers, the eval runner) goes through
prepare_run / finish_run so the agents behave the same everywhere.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..config import AgentConfig, load_episodes_config, load_rag_config
from ..skills import load_skills, render_skills_index, skills_for
from .episodes import Episode, EpisodeStore, episode_from_result, render_episodes
from .loop import RunResult

LOAD_SKILL_TOOL = "load_skill"


@dataclass
class Prepared:
    agent: AgentConfig
    extra_system: str = ""
    skills: list[str] = field(default_factory=list)
    episodes: list[Episode] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        if self.skills:
            parts.append(f"skills={','.join(self.skills)}")
        if self.episodes:
            parts.append(f"recalled={len(self.episodes)}")
        return " ".join(parts)


def episodes_path(root: Path) -> Path:
    return root / load_rag_config(root).data_dir / "episodes.sqlite"


def open_episodes(root: Path, *, embed: bool | None = None) -> EpisodeStore:
    cfg = load_episodes_config(root)
    embedder = None
    if embed if embed is not None else cfg.embed:
        try:
            from ..rag.embed import make_embedder

            embedder = make_embedder(load_rag_config(root).embeddings)
        except Exception:  # noqa: BLE001 - text search still works
            embedder = None
    return EpisodeStore(episodes_path(root), embedder)


def prepare_run(root: Path, agent: AgentConfig, user_input: str, *, recall: bool = True) -> Prepared:
    """Skills index and recalled episodes for this request; the agent gains load_skill when skills apply."""
    blocks: list[str] = []
    applicable = skills_for(agent, load_skills(root))
    out = Prepared(agent=agent)
    if applicable:
        blocks.append(render_skills_index(applicable))
        out.skills = [s.name for s in applicable]
        if LOAD_SKILL_TOOL not in agent.tools:
            out.agent = replace(agent, tools=[*agent.tools, LOAD_SKILL_TOOL])
    if recall and agent.episodes:
        cfg = load_episodes_config(root)
        try:
            store = open_episodes(root)
            try:
                out.episodes = store.recall(agent.name, user_input, k=cfg.k, min_similarity=cfg.min_similarity)
            finally:
                store.close()
        except Exception:  # noqa: BLE001 - memory is a bonus, never a blocker
            out.episodes = []
        if out.episodes:
            blocks.append(render_episodes(out.episodes))
    out.extra_system = "\n\n".join(blocks)
    return out


def finish_run(root: Path, agent: AgentConfig, user_input: str, result: RunResult, *, profile: str, run_path: str = "",
               ok: bool | None = None) -> Episode | None:
    """Record the run as an episode when it finished cleanly (and, for evals, passed)."""
    if not agent.episodes or ok is False:
        return None
    ep = episode_from_result(agent.name, profile, user_input, result, run_path)
    if ep is None:
        return None
    if ok:
        ep.rating = 1
        ep.note = "eval passed"
    try:
        store = open_episodes(root)
        try:
            store.add(ep)
        finally:
            store.close()
    except Exception:  # noqa: BLE001
        return None
    return ep


# ------------------------------------------------------------------- escalation


def run_failed(result: RunResult) -> str:
    """Why a run counts as failed for escalation purposes; empty when it succeeded."""
    if result.stop_reason in ("max_steps", "timeout"):
        return f"stopped on {result.stop_reason}"
    if not (result.text or "").strip():
        return "empty answer"
    if result.verified is False:
        return "verification failed: " + "; ".join(result.verify_problems[:2])
    return ""


def run_with_escalation(
    run: Callable[[Any, AgentConfig], RunResult],
    agent: AgentConfig,
    provider: Any,
    *,
    escalate_provider: Callable[[str], Any] | None = None,
    on_escalate: Callable[[str, str], None] | None = None,
) -> tuple[RunResult, str]:
    """Run once; if the agent names `escalate_to` and the run failed, run again on that profile.

    `run(provider, agent)` performs one attempt. Returns (result, profile used or "")."""
    result = run(provider, agent)
    reason = run_failed(result)
    if not reason or not agent.escalate_to or escalate_provider is None:
        return result, ""
    try:
        stronger = escalate_provider(agent.escalate_to)
    except Exception:  # noqa: BLE001 - no stronger model available: keep the first answer
        return result, ""
    if on_escalate:
        on_escalate(agent.escalate_to, reason)
    second = run(stronger, agent)
    second.usage.add(result.usage)
    second.cost_usd += result.cost_usd
    return second, agent.escalate_to
