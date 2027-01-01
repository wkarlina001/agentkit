"""Model matrix: every eval suite against every model profile, one table.

The table answers the planning question behind the whole project: which tasks can run on a
local model today, at what latency, and what the same work would cost on a cloud model.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import ConfigError, ModelsConfig, load_memory_profile
from ..harness.registry import ToolRegistry
from ..llm.base import Provider

Progress = Callable[[str, str], None]


@dataclass
class Cell:
    suite: str
    profile: str
    model: str
    n: int = 0
    pass_rate: float | None = None
    mean_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    detail: str = ""  # suite-specific extras, e.g. retrieval/citation rates
    error: str = ""
    report: str = ""
    skipped: int = 0


@dataclass
class MatrixReport:
    created: str
    suites: list[str]
    profiles: list[str]
    cells: list[Cell] = field(default_factory=list)
    seconds: float = 0.0

    def cell(self, suite: str, profile: str) -> Cell | None:
        return next((c for c in self.cells if c.suite == suite and c.profile == profile), None)


def discover_suites(root: Path) -> list[str]:
    """Folders under evals/ with cases.yaml (agents, triage) or questions.yaml (doc-qa)."""
    base = root / "evals"
    if not base.exists():
        return []
    names = []
    for d in sorted(base.iterdir()):
        if d.is_dir() and ((d / "cases.yaml").exists() or (d / "questions.yaml").exists()):
            names.append(d.name)
    return names


def run_cell(
    suite: str,
    root: Path,
    profile_name: str,
    provider: Provider,
    registry: ToolRegistry,
    *,
    offline: bool = False,
    progress: Progress | None = None,
) -> Cell:
    say = progress or (lambda stage, msg: None)
    cell = Cell(suite=suite, profile=profile_name, model=provider.model)
    memory = load_memory_profile(root)

    def rel(p: Path) -> str:  # report paths stay relative: the JSON may be committed or shared
        return str(p.relative_to(root)) if p.is_relative_to(root) else str(p)

    try:
        if suite == "doc-qa":
            from ..rag.service import get_rag_service
            from .doc_qa import load_cases, run_eval, save_report, summarize

            k, cases = load_cases(root / "evals" / suite / "questions.yaml")
            svc = get_rag_service(root)
            results = run_eval(cases, svc, provider, k)
            summary = summarize(results)
            passed = [bool(r.keyword_pass is not False and r.citations_pass is not False and r.retrieval_hit is not False) for r in results]
            cell.n = len(results)
            cell.pass_rate = round(sum(passed) / len(passed), 3) if passed else None
            cell.mean_seconds = summary["mean_seconds"]
            cell.detail = f"retrieval {summary['retrieval_hit_rate']} · keywords {summary['keyword_pass_rate']} · citations {summary['citation_pass_rate']}"
            cell.report = rel(save_report(root, suite, profile_name, results, summary))
        elif suite == "triage":
            from ..watch.config import load_watch_config
            from .triage_eval import load_triage_cases, run_triage_eval, save_triage_report, summarize_triage

            batch, cases = load_triage_cases(root / "evals" / suite / "cases.yaml")
            wcfg = load_watch_config(root)
            results, usage, seconds = run_triage_eval(cases, wcfg.topics, memory, provider, batch_size=batch, effort=wcfg.triage_effort)
            summary = summarize_triage(results, usage, seconds)
            cell.n = summary["n"]
            cell.pass_rate = summary["pass_rate"]
            cell.mean_seconds = summary["mean_seconds"]
            cell.input_tokens, cell.output_tokens = usage.input_tokens, usage.output_tokens
            cell.cost_usd = round(provider.capabilities.estimate_cost(usage), 4)
            cell.detail = f"unscored {summary['unscored']} · mean out-of-range {summary['mean_out_of_range']}"
            cell.report = rel(save_triage_report(root, profile_name, results, summary))
        else:
            from .agents import load_suite, run_agent_suite, save_agent_report, summarize_agent_results

            s = load_suite(root / "evals" / suite / "cases.yaml", suite)
            results = run_agent_suite(
                s, root, provider, registry, memory_profile=memory, offline=offline,
                on_case=lambda r: say("case", f"{suite}/{r.name}: {'skip' if r.skipped else ('pass' if r.passed else 'FAIL')} {r.seconds}s"),
            )
            summary = summarize_agent_results(results)
            cell.n = summary["n"]
            cell.skipped = summary["skipped"]
            cell.pass_rate = summary["pass_rate"]
            cell.mean_seconds = summary["mean_seconds"]
            cell.input_tokens, cell.output_tokens = summary["input_tokens"], summary["output_tokens"]
            cell.cost_usd = summary["cost_usd"]
            cell.detail = f"mean steps {summary['mean_steps']}" + (f" · errors {summary['errors']}" if summary["errors"] else "")
            cell.report = rel(save_agent_report(root, suite, profile_name, results, summary))
    except (ConfigError, FileNotFoundError, OSError, ValueError) as e:
        cell.error = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001 - one broken cell must not kill the matrix
        cell.error = f"{type(e).__name__}: {e}"
    return cell


def run_matrix(
    root: Path,
    suites: list[str],
    profile_names: list[str],
    models: ModelsConfig,
    registry: ToolRegistry,
    *,
    make_provider: Callable[[Any], Provider],
    offline: bool = False,
    progress: Progress | None = None,
) -> MatrixReport:
    say = progress or (lambda stage, msg: None)
    started = time.monotonic()
    report = MatrixReport(created=datetime.now().isoformat(timespec="seconds"), suites=suites, profiles=profile_names)
    for pname in profile_names:
        try:
            provider = make_provider(models.get(pname))
        except ConfigError as e:
            for suite in suites:
                report.cells.append(Cell(suite=suite, profile=pname, model="?", error=str(e)))
            continue
        for suite in suites:
            say("cell", f"{suite} × {pname} ({provider.model})")
            cell = run_cell(suite, root, pname, provider, registry, offline=offline, progress=progress)
            say("cell", f"{suite} × {pname}: pass {cell.pass_rate} · {cell.mean_seconds}s/case" + (f" · {cell.error}" if cell.error else ""))
            report.cells.append(cell)
    report.seconds = round(time.monotonic() - started, 1)
    return report


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def render_matrix(report: MatrixReport) -> str:
    lines = [
        "# Model matrix",
        "",
        f"_{report.created} · {len(report.suites)} suites × {len(report.profiles)} profiles · {report.seconds:.0f} s_",
        "",
        "Pass rate / mean seconds per case / estimated cost per suite run. Local profiles cost nothing;",
        "cloud profiles use the prices in config/models.yaml.",
        "",
        "| suite | " + " | ".join(report.profiles) + " |",
        "|---|" + "---|" * len(report.profiles),
    ]
    for suite in report.suites:
        row = [suite]
        for p in report.profiles:
            c = report.cell(suite, p)
            if c is None:
                row.append("–")
            elif c.error:
                row.append(f"error: {c.error[:60]}")
            else:
                cost = f" · ${c.cost_usd:.3f}" if c.cost_usd else ""
                skipped = f" · {c.skipped} skipped" if c.skipped else ""
                row.append(f"**{_pct(c.pass_rate)}** · {c.mean_seconds:.0f}s{cost}{skipped}")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Details", ""]
    for c in report.cells:
        if c.error:
            lines.append(f"- {c.suite} × {c.profile}: {c.error}")
            continue
        extra = f" · {c.detail}" if c.detail else ""
        tokens = f" · in {c.input_tokens:,} / out {c.output_tokens:,}" if c.input_tokens else ""
        lines.append(f"- {c.suite} × {c.profile} ({c.model}): {c.n} cases, pass {_pct(c.pass_rate)}{extra}{tokens}")
    lines.append("")
    return "\n".join(lines)


def save_matrix(root: Path, report: MatrixReport) -> tuple[Path, Path]:
    out_dir = root / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    md = out_dir / f"{stamp}-matrix.md"
    js = out_dir / f"{stamp}-matrix.json"
    md.write_text(render_matrix(report), encoding="utf-8")
    js.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return md, js
