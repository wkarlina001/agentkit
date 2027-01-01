"""The load_skill tool: returns the full text of a skill listed in the agent's prompt."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from ..config import project_root
from ..harness.registry import tool
from ..skills import load_skills


@tool(read_only=True)
def load_skill(name: Annotated[str, Field(description="Skill name exactly as listed under Skills in your instructions")]) -> str:
    """Load a skill: the step-by-step procedure for one kind of task. Read it, then follow it for this request."""
    skills = load_skills(project_root())
    for s in skills:
        if s.name == name:
            return f"# Skill: {s.name}\n\n{s.body}"
    known = ", ".join(s.name for s in skills) or "none"
    return f"Unknown skill '{name}'. Available: {known}"
