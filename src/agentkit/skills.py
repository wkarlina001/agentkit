"""Skills: reusable procedures in skills/*.md that an agent loads on demand.

A skill is a Markdown file with a YAML front matter block:

    ---
    name: adsb-flight-data
    description: Cleaning and deriving fields from ADS-B trajectory data.
    agents: [dataset-firstlook, task-runner]   # or ["*"]
    ---
    # body: the procedure, in steps

The agent's system prompt lists the names and descriptions of the skills that apply to it
(progressive disclosure); the `load_skill` tool returns the body when the task calls for it.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import AgentConfig


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path
    agents: list[str] = field(default_factory=lambda: ["*"])
    tags: list[str] = field(default_factory=list)

    def applies_to(self, agent: AgentConfig) -> bool:
        if any(fnmatch.fnmatch(agent.name, pat) for pat in self.agents):
            return True
        return any(fnmatch.fnmatch(self.name, pat) for pat in agent.skills)


def skills_dir(root: Path) -> Path:
    return root / "skills"


def parse_skill(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = text
    if text.startswith("---"):
        parts = text.split("\n---", 2)
        if len(parts) >= 2:
            try:
                meta = yaml.safe_load(parts[0][3:]) or {}
            except yaml.YAMLError:
                meta = {}
            body = parts[1].lstrip("-").lstrip("\n") if len(parts) == 2 else parts[2].lstrip("\n")
    if not isinstance(meta, dict):
        meta = {}
    name = str(meta.get("name") or path.stem)
    description = " ".join(str(meta.get("description") or "").split())
    if not description:  # first non-heading line of the body
        description = next((ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("#")), "")
    agents = meta.get("agents") or ["*"]
    if isinstance(agents, str):
        agents = [agents]
    tags = meta.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    return Skill(name=name, description=description, body=body.strip(), path=path, agents=[str(a) for a in agents], tags=[str(t) for t in tags])


def load_skills(root: Path) -> list[Skill]:
    d = skills_dir(root)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        out.append(parse_skill(p))
    return out


def skills_for(agent: AgentConfig, skills: list[Skill]) -> list[Skill]:
    return [s for s in skills if s.applies_to(agent)]


def get_skill(root: Path, name: str) -> Skill | None:
    return next((s for s in load_skills(root) if s.name == name), None)


def render_skills_index(skills: list[Skill]) -> str:
    if not skills:
        return ""
    lines = ["## Skills", "Procedures for tasks you see often. Before such a task, call load_skill(name) and follow it."]
    lines += [f"- {s.name}: {s.description}" for s in skills]
    return "\n".join(lines)
