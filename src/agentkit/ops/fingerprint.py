"""Run fingerprints: which agent file, skills, memory profile and model build produced a result.

Every run log's `start` record and every eval cell carries one, so two results can be compared
knowing what changed in between: a prompt edit, a new skill, a memory note, or Ollama pulling a
new build under the same tag.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

RUN_PREFIXES = ("eval-", "serve-", "api-", "mcp-")


def sha(data: bytes | str) -> str:
    b = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(b).hexdigest()[:12]


def agent_base_name(run_name: str) -> str:
    """'eval-task-runner' -> 'task-runner'; run logs prefix the agent with where the run came from."""
    for p in RUN_PREFIXES:
        if run_name.startswith(p):
            return run_name[len(p):]
    return run_name


@lru_cache(maxsize=64)
def ollama_digest(base_url: str, model: str) -> str | None:
    """Short digest of a pulled Ollama model; None when the server is not Ollama or not running.

    Cached per process: a long-lived server sees the digest from its start."""
    tags = base_url.rstrip("/").removesuffix("/v1") + "/api/tags"
    try:
        with urllib.request.urlopen(tags, timeout=3) as r:  # noqa: S310 - local URL from config
            data = json.loads(r.read().decode())
    except Exception:  # noqa: BLE001 - any failure means "unknown"
        return None
    for m in data.get("models") or []:
        if m.get("name") in (model, f"{model}:latest"):
            digest = str(m.get("digest") or "")
            return digest[:12] or None
    return None


def fingerprint_for(root: Path, run_name: str, profile_name: str) -> dict[str, Any]:
    """Hashes of the agent file, the skills that apply to it and memory/profile.md, plus the model
    name, its pulled digest (Ollama) and the pinned digest from the profile. Never raises; a piece
    that cannot be determined is None."""
    fp: dict[str, Any] = {"agent": None, "skills": None, "memory": None, "model": None, "digest": None, "pinned": None}
    base = agent_base_name(run_name)
    agent_path = root / "config" / "agents" / f"{base}.yaml"
    if agent_path.exists():
        fp["agent"] = sha(agent_path.read_bytes())
        try:
            from ..config import load_agent
            from ..skills import load_skills, skills_for

            skills = skills_for(load_agent(root, base), load_skills(root))
            if skills:
                fp["skills"] = sha("\n".join(f"{s.name}\n{s.body}" for s in sorted(skills, key=lambda s: s.name)))
        except Exception:  # noqa: BLE001
            pass
    memory = root / "memory" / "profile.md"
    if memory.exists():
        fp["memory"] = sha(memory.read_bytes())
    try:
        from ..config import load_models

        prof = load_models(root).get(profile_name)
        fp["model"] = prof.model
        fp["pinned"] = prof.digest
        if prof.provider == "openai_compat" and prof.base_url:
            fp["digest"] = ollama_digest(prof.base_url, prof.model)
    except Exception:  # noqa: BLE001 - unknown profile, missing config: the model part stays None
        pass
    return fp


def profile_name_of(provider: Any) -> str:
    """The profile a provider was built from, falling back to the provider's own name."""
    prof = getattr(provider, "profile", None)
    return getattr(prof, "name", None) or getattr(provider, "name", "") or ""


def short(fp: dict[str, Any] | None) -> str:
    if not fp:
        return ""
    parts = []
    if fp.get("model"):
        parts.append(str(fp["model"]) + (f"@{fp['digest']}" if fp.get("digest") else ""))
    for key in ("agent", "skills", "memory"):
        if fp.get(key):
            parts.append(f"{key} {str(fp[key])[:7]}")
    return " · ".join(parts)
