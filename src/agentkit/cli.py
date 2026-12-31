"""Command-line entry point: `agentkit chat | profiles | agents | doctor | runs`."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .config import (
    ConfigError,
    list_agents,
    load_agent,
    load_dotenv,
    load_memory_profile,
    load_models,
    project_root,
    resolve_profile,
)
from .harness import RunLog, default_registry, run_agent
from .harness.runlog import list_runs, read_run
from .llm import make_provider
from .llm.base import Message

app = typer.Typer(no_args_is_help=True, help="Provider-agnostic, local-first agent harness.")
console = Console()
err = Console(stderr=True)


def _bootstrap() -> Path:
    root = project_root()
    load_dotenv(root)
    import agentkit.tools  # noqa: F401  registers built-in tools

    return root


def _fail(msg: str) -> None:
    err.print(f"[red]error:[/red] {msg}")
    raise typer.Exit(code=1)


# ------------------------------------------------------------------------ chat


@app.command()
def chat(
    agent: str = typer.Option("assistant", "--agent", "-a", help="Agent file name under config/agents/"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Model profile; overrides the agent file"),
    model: str | None = typer.Option(None, "--model", help="Override the profile's model name, e.g. llama3.1:8b"),
    once: str | None = typer.Option(None, "--once", "-m", help="Send one message and exit"),
    no_memory: bool = typer.Option(False, "--no-memory", help="Do not inject memory/profile.md"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show tool calls and usage"),
) -> None:
    """Chat with an agent. Interactive unless --once is given."""
    root = _bootstrap()
    try:
        models = load_models(root)
        agent_cfg = load_agent(root, agent)
        prof = resolve_profile(models, agent_cfg.profile, profile)
        if model:
            prof = replace(prof, model=model)
        provider = make_provider(prof)
    except ConfigError as e:
        _fail(str(e))
        return

    memory = "" if no_memory else load_memory_profile(root)
    console.print(f"[dim]agent={agent_cfg.name} profile={prof.name} model={prof.model} tools={agent_cfg.tools}[/dim]")

    history: list[Message] = []

    def confirm(call) -> bool:  # noqa: ANN001
        return typer.confirm(f"Allow {call.name}({json.dumps(call.args)})?", default=False)

    def on_event(kind: str, payload: dict) -> None:
        if not verbose:
            return
        if kind == "tool_call":
            c = payload["call"]
            console.print(f"[cyan]→ {c.name}[/cyan]({json.dumps(c.args)})")
        elif kind == "tool_result":
            r = payload["result"]
            colour = "red" if r.is_error else "green"
            console.print(f"[{colour}]← {payload['call'].name}[/{colour}]: {r.content[:300]}")

    def send(text: str) -> None:
        log = RunLog(root, agent_cfg.name, prof.name)
        try:
            result = run_agent(
                agent_cfg,
                provider,
                default_registry,
                text,
                history=history,
                memory_profile=memory,
                confirm=confirm,
                run_log=log,
                on_event=on_event,
            )
        except Exception as e:  # noqa: BLE001 - surface provider errors to the user
            log.write("error", error=f"{type(e).__name__}: {e}")
            _fail(f"{type(e).__name__}: {e}")
            return
        history[:] = result.messages
        console.print(result.text or "[dim](no text)[/dim]")
        if verbose or once:
            u = result.usage
            console.print(
                f"[dim]steps={result.steps} stop={result.stop_reason} "
                f"in={u.input_tokens} out={u.output_tokens} cache_read={u.cache_read_tokens} "
                f"cost≈${result.cost_usd:.4f} log={log.path.relative_to(root)}[/dim]"
            )

    if once is not None:
        send(once)
        return

    console.print("[dim]type /quit to exit[/dim]")
    while True:
        try:
            text = console.input("[bold]you>[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit", "/q"):
            break
        send(text)


# -------------------------------------------------------------------- listings


@app.command()
def profiles() -> None:
    """List model profiles from config/models.yaml."""
    root = _bootstrap()
    try:
        models = load_models(root)
    except ConfigError as e:
        _fail(str(e))
        return
    table = Table(title="Model profiles")
    for col in ("name", "provider", "model", "base_url", "native_tools", "ctx", "default"):
        table.add_column(col)
    for p in models.profiles.values():
        table.add_row(
            p.name,
            p.provider,
            p.model or "[red]unset[/red]",
            p.base_url or "",
            str(p.native_tools),
            str(p.context_window),
            "*" if p.name == models.default_profile else "",
        )
    console.print(table)
    override = os.environ.get("AGENT_PROVIDER")
    if override:
        console.print(f"[yellow]AGENT_PROVIDER={override} overrides every agent's profile[/yellow]")


@app.command()
def agents() -> None:
    """List agents from config/agents/."""
    root = _bootstrap()
    names = list_agents(root)
    if not names:
        console.print("no agents found")
        return
    table = Table(title="Agents")
    for col in ("name", "profile", "tools", "max_steps", "description"):
        table.add_column(col)
    for n in names:
        try:
            a = load_agent(root, n)
        except ConfigError as e:
            table.add_row(n, "[red]invalid[/red]", "", "", str(e))
            continue
        table.add_row(a.name, a.profile or "(default)", ", ".join(a.tools), str(a.max_steps), a.description)
    console.print(table)


# ---------------------------------------------------------------------- doctor


@app.command()
def doctor() -> None:
    """Check configuration, credentials and local model servers. Makes no paid calls."""
    root = _bootstrap()
    ok = True

    def good(msg: str) -> None:
        console.print(f"[green]ok[/green]   {msg}")

    def warn(msg: str) -> None:
        console.print(f"[yellow]warn[/yellow] {msg}")

    def bad(msg: str) -> None:
        nonlocal ok
        ok = False
        console.print(f"[red]fail[/red] {msg}")

    good(f"agentkit {__version__}, python {sys.version.split()[0]}, root {root}")

    try:
        models = load_models(root)
        good(f"config/models.yaml: {len(models.profiles)} profiles, default '{models.default_profile}'")
    except ConfigError as e:
        bad(f"models.yaml: {e}")
        return

    names = list_agents(root)
    if names:
        good(f"agents: {', '.join(names)}")
    else:
        warn("no agents under config/agents/")

    good(f"tools registered: {', '.join(default_registry.names())}")

    # Anthropic credentials: presence only, no API call.
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        good("anthropic: credential found in environment")
    elif (Path.home() / ".config" / "anthropic").exists():
        good("anthropic: `ant auth login` profile directory present")
    else:
        warn("anthropic: no credential. Run `ant auth login` or set ANTHROPIC_API_KEY (Claude profiles will fail)")

    # Local servers: one check per distinct base_url.
    seen: set[str] = set()
    for p in models.profiles.values():
        if p.provider != "openai_compat" or not p.base_url or p.base_url in seen:
            continue
        seen.add(p.base_url)
        tags_url = p.base_url.rstrip("/").removesuffix("/v1") + "/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=3) as r:  # noqa: S310 - local URL from config
                data = json.loads(r.read().decode())
            available = {m.get("name", "") for m in data.get("models", [])}
            good(f"ollama at {p.base_url}: {len(available)} models pulled")
            for q in models.profiles.values():
                if q.provider == "openai_compat" and q.base_url == p.base_url:
                    if q.model in available or f"{q.model}:latest" in available:
                        good(f"  model {q.model} present (profile {q.name})")
                    else:
                        warn(f"  model {q.model} not pulled (profile {q.name}): ollama pull {q.model}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            # Not Ollama or not running; try a generic OpenAI-compatible models list.
            try:
                with urllib.request.urlopen(p.base_url.rstrip("/") + "/models", timeout=3) as r:  # noqa: S310
                    json.loads(r.read().decode())
                good(f"openai-compatible server at {p.base_url} responds")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                warn(f"no server at {p.base_url} (profiles using it will fail). Start Ollama: `ollama serve`")

    if not (root / "memory" / "profile.md").exists():
        warn("memory/profile.md missing; agents run without user profile")

    raise typer.Exit(code=0 if ok else 1)


# ------------------------------------------------------------------------ runs


@app.command()
def runs(
    limit: int = typer.Option(10, "--limit", "-n"),
    show: Path | None = typer.Option(None, "--show", help="Print one run log"),
) -> None:
    """List recent run logs, or print one with --show."""
    root = _bootstrap()
    if show is not None:
        path = show if show.is_absolute() else root / show
        for rec in read_run(path):
            kind = rec.get("kind")
            if kind == "response":
                console.print(f"[bold]{rec['t']:>7}s step {rec['step']} {rec['stop_reason']}[/bold] {rec['text'][:500]}")
                for c in rec.get("tool_calls", []):
                    console.print(f"         → {c['name']}({json.dumps(c['args'])})")
            elif kind == "tool_result":
                console.print(f"         ← {rec['name']}{' (error)' if rec.get('is_error') else ''}: {rec['content'][:300]}")
            elif kind in ("start", "request", "done", "error"):
                extra = {k: v for k, v in rec.items() if k not in ("ts", "t", "kind")}
                console.print(f"[dim]{rec['t']:>7}s {kind} {json.dumps(extra, default=str)[:300]}[/dim]")
        return
    files = list_runs(root, limit)
    if not files:
        console.print("no runs yet")
        return
    table = Table(title="Recent runs")
    for col in ("file", "agent", "profile", "steps", "stop", "cost"):
        table.add_column(col)
    for f in files:
        recs = read_run(f)
        start = next((r for r in recs if r.get("kind") == "start"), {})
        done = next((r for r in recs if r.get("kind") == "done"), {})
        table.add_row(
            str(f.relative_to(root)),
            start.get("agent", ""),
            start.get("profile", ""),
            str(done.get("steps", "")),
            done.get("stop_reason", "") or next((r.get("error", "") for r in recs if r.get("kind") == "error"), ""),
            f"${done.get('cost_usd', 0):.4f}" if done else "",
        )
    console.print(table)


if __name__ == "__main__":
    app()
