"""Command-line entry point: `agentkit chat | profiles | agents | doctor | runs`."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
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

app = typer.Typer(
    no_args_is_help=True,
    help="Provider-agnostic, local-first agent harness.",
    pretty_exceptions_show_locals=False,  # tracebacks without pages of local variables
)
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
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve every tool call that would ask (run_python, write_file, ...)"),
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

    # External tool servers the agent refers to (github_* and the like) are connected now.
    from .mcp import connect_for_patterns

    for conn in connect_for_patterns(
        root, default_registry, agent_cfg.tools, on_error=lambda spec, e: err.print(f"[yellow]mcp {spec.name}: {e}[/yellow]")
    ):
        info = conn.client.server_info
        console.print(f"[dim]mcp {conn.spec.name}: {len(conn.registered)} tools from {info.get('name', '?')}[/dim]")
    try:
        resolved = default_registry.resolve(agent_cfg.tools)
    except KeyError as e:
        _fail(str(e))
        return

    memory = "" if no_memory else load_memory_profile(root)
    console.print(f"[dim]agent={agent_cfg.name} profile={prof.name} model={prof.model} tools={resolved}[/dim]")

    history: list[Message] = []

    def confirm(call) -> bool:  # noqa: ANN001
        if yes:
            console.print(f"[dim]auto-approved {call.name}[/dim]")
            return True
        _show_call(call)
        return typer.confirm(f"Allow {call.name}?", default=False)

    def confirm_sensitive(call) -> bool:  # noqa: ANN001
        # The untrusted-content policy asks a human even under --yes: this call came after
        # external content entered the conversation and was not in the plan.
        console.print(f"[yellow]{call.name} was proposed after external content was read and was not in the plan.[/yellow]")
        _show_call(call)
        return typer.confirm(f"Allow {call.name}?", default=False)

    def on_event(kind: str, payload: dict) -> None:
        if kind == "policy":
            c, action = payload["call"], payload["action"]
            console.print(f"[yellow]policy: {action} {c.name} (after {', '.join(payload['tainted_by'])})[/yellow]")
            return
        if kind == "suspect":
            console.print(f"[yellow]{payload['tool']} returned text addressed to an AI assistant: \"{payload['snippet']}\"[/yellow]")
            return
        if not verbose:
            return
        if kind == "tool_call":
            c = payload["call"]
            console.print(f"[cyan]→ {c.name}[/cyan]({json.dumps(c.args)})")
        elif kind == "tool_result":
            r = payload["result"]
            colour = "red" if r.is_error else "green"
            console.print(f"[{colour}]← {payload['call'].name}[/{colour}]: {r.content[:300]}")
        elif kind == "plan":
            console.print("[dim]plan: " + " · ".join(payload["steps"]) + "[/dim]")
        elif kind == "verify":
            state = "[green]ok[/green]" if payload["ok"] else "[yellow]retry[/yellow] " + "; ".join(payload["problems"])
            console.print(f"[dim]verify:[/dim] {state}")
        elif kind == "compact":
            console.print(f"[dim]compacted {payload['before']} → {payload['after']} messages[/dim]")
        elif kind == "compress_tool":
            console.print(f"[dim]{payload['tool']} output {payload['before']:,} → {payload['after']:,} chars ({payload['method']})[/dim]")

    from .harness import finish_run, prepare_run, run_with_escalation

    last: dict = {}  # the latest turn, for /good and /bad

    def send(text: str) -> None:
        log = RunLog(root, agent_cfg.name, prof.name)
        prepared = prepare_run(root, agent_cfg, text)
        if verbose and prepared.summary():
            console.print(f"[dim]{prepared.summary()}[/dim]")

        def attempt(p, cfg):  # noqa: ANN001
            return run_agent(
                cfg, p, default_registry, text, history=history, memory_profile=memory, extra_system=prepared.extra_system,
                confirm=confirm, confirm_sensitive=confirm_sensitive, run_log=log, on_event=on_event,
            )

        def on_escalate(name: str, why: str) -> None:
            log.write("escalate", to=name, reason=why)
            console.print(f"[yellow]escalating to {name}: {why}[/yellow]")

        try:
            result, used = run_with_escalation(
                attempt, prepared.agent, provider,
                escalate_provider=lambda name: make_provider(resolve_profile(models, None, name)), on_escalate=on_escalate,
            )
        except Exception as e:  # noqa: BLE001 - surface provider errors to the user
            log.write("error", error=f"{type(e).__name__}: {e}")
            _fail(f"{type(e).__name__}: {e}")
            return
        history[:] = result.messages
        console.print(result.text or "[dim](no text)[/dim]")
        run_path = str(log.path.relative_to(root))
        ep = finish_run(root, agent_cfg, text, result, profile=used or prof.name, run_path=run_path)
        last.update(text=text, result=result, run_path=run_path, episode=ep)
        if verbose or once:
            u = result.usage
            extras = (f" plan={len(result.plan)}" if result.plan else "") + (f" verified={result.verified}" if result.verified is not None else "") + \
                (f" compactions={result.compactions}" if result.compactions else "") + (f" escalated={used}" if used else "")
            console.print(
                f"[dim]steps={result.steps} stop={result.stop_reason}{extras} "
                f"in={u.input_tokens} out={u.output_tokens} cache_read={u.cache_read_tokens} "
                f"cost≈${result.cost_usd:.4f} log={run_path}[/dim]"
            )

    def rate(verdict: str, note: str) -> None:
        if not last:
            console.print("[dim]nothing to rate yet[/dim]")
            return
        from .feedback import rate_run

        saved = rate_run(root, agent_cfg.name, last["text"], last["result"], verdict, note=note, run_path=last["run_path"], profile=prof.name)
        console.print(f"[dim]{saved}[/dim]")

    if once is not None:
        send(once)
        return

    console.print("[dim]type /quit to exit · /good or /bad [note] rates the last answer[/dim]")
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
        if text.split()[0] in ("/good", "/bad"):
            rate(text.split()[0][1:], text.partition(" ")[2].strip())
            continue
        send(text)


def _show_call(call) -> None:  # noqa: ANN001
    """Print what a tool is about to do, so the yes/no is informed."""
    args = call.args if isinstance(call.args, dict) else {}
    if call.name == "run_python" and isinstance(args.get("code"), str):
        title = f"run_python · timeout {args.get('timeout_seconds', 60)} s"
        console.print(Panel(Syntax(args["code"], "python", theme="ansi_dark", word_wrap=True), title=title))
    elif call.name == "write_file":
        content = str(args.get("content", ""))
        preview = content[:1500] + ("\n…" if len(content) > 1500 else "")
        mode = " (append)" if args.get("append") else ""
        console.print(Panel(preview, title=f"write_file → {args.get('path')}{mode}", highlight=False))
    else:
        console.print(Panel(json.dumps(args, indent=2, ensure_ascii=False)[:2000], title=call.name, highlight=False))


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

    # macOS: iCloud Drive sets the hidden flag on dot-folders such as .venv, and this
    # Python skips hidden .pth files, which silently removes the editable install.
    if sys.platform == "darwin":
        import stat as _stat

        site_packages = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        hidden_flag = getattr(_stat, "UF_HIDDEN", 0x8000)
        hidden = [p.name for p in site_packages.glob("*.pth") if getattr(p.stat(), "st_flags", 0) & hidden_flag]
        if hidden:
            bad(f"hidden flag on {', '.join(hidden)}; Python ignores them. Run: chflags -R nohidden {sys.prefix}")
        else:
            good("venv .pth files are not hidden")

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
    elif any(p.provider == "anthropic" and p.name == models.default_profile for p in models.profiles.values()):
        warn("anthropic: default profile needs a credential. Run `ant auth login` or set ANTHROPIC_API_KEY")
    else:
        console.print("[dim]info anthropic: no credential; only needed if you select a claude-* profile[/dim]")

    # Local servers: one check per distinct base_url.
    from .config import load_rag_config

    rag = load_rag_config(root)
    urls = {p.base_url for p in models.profiles.values() if p.provider == "openai_compat" and p.base_url}
    if rag.embeddings.backend == "openai_compat" and rag.embeddings.base_url:
        urls.add(rag.embeddings.base_url)
    available_by_url: dict[str, set[str] | None] = {}
    for url in sorted(urls):
        tags_url = url.rstrip("/").removesuffix("/v1") + "/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=3) as r:  # noqa: S310 - local URL from config
                data = json.loads(r.read().decode())
            available = {m.get("name", "") for m in data.get("models", [])}
            available_by_url[url] = available
            good(f"ollama at {url}: {len(available)} models pulled")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            try:  # not Ollama or not running; try a generic OpenAI-compatible models list
                with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=3) as r:  # noqa: S310
                    json.loads(r.read().decode())
                available_by_url[url] = set()
                good(f"openai-compatible server at {url} responds")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                available_by_url[url] = None
                warn(f"no server at {url} (profiles using it will fail). Start Ollama: `ollama serve`")

    # Model build drift: the digest behind a tag can change with `ollama pull`. Compare with the
    # pin in the profile (digest:) and with the build the last eval matrix ran on.
    try:
        from .evals.matrix import load_matrix, previous_matrix
        from .ops.fingerprint import ollama_digest

        last_builds: dict[str, str] = {}
        last_path = previous_matrix(root)
        if last_path is not None:
            for c in load_matrix(last_path).cells:
                if c.fingerprint.get("digest"):
                    last_builds[c.profile] = str(c.fingerprint["digest"])
        for p in models.profiles.values():
            if p.provider != "openai_compat" or not p.base_url or not available_by_url.get(p.base_url):
                continue
            build = ollama_digest(p.base_url, p.model)
            if build is None:
                continue
            if p.digest and not (build.startswith(p.digest[:12]) or p.digest.startswith(build)):
                warn(f"{p.name}: pulled {p.model} is build {build}, pinned digest is {p.digest[:12]} (update the pin or pull the pinned build)")
            elif p.name in last_builds and last_builds[p.name] != build:
                warn(f"{p.name}: {p.model} changed since the last eval matrix ({last_builds[p.name]} → {build}); run `agentkit evals matrix`")
            else:
                good(f"{p.name}: {p.model} build {build}" + (" (pinned)" if p.digest else "") + (" (as in the last matrix)" if p.name in last_builds else ""))
    except Exception as e:  # noqa: BLE001 - drift checks never break doctor
        warn(f"model build check skipped: {e}")

    def model_present(url: str, name: str) -> bool | None:
        avail = available_by_url.get(url)
        if not avail:
            return None
        return name in avail or f"{name}:latest" in avail

    for p in models.profiles.values():
        if p.provider != "openai_compat" or not p.base_url:
            continue
        present = model_present(p.base_url, p.model)
        if present is True:
            good(f"  model {p.model} present (profile {p.name})")
        elif present is False:
            warn(f"  model {p.model} not pulled (profile {p.name}): ollama pull {p.model}")

    # Document pipeline
    if rag.embeddings.backend == "openai_compat":
        present = model_present(rag.embeddings.base_url or "", rag.embeddings.model)
        if present is True:
            good(f"embeddings: {rag.embeddings.model} present")
        elif present is False:
            warn(f"embeddings model {rag.embeddings.model} not pulled: ollama pull {rag.embeddings.model}")
    else:
        console.print(f"[dim]info embeddings backend {rag.embeddings.backend} ({rag.embeddings.model}); not probed[/dim]")
    if rag.reranker.backend == "fastembed":
        try:
            import fastembed  # noqa: F401

            good(f"reranker: fastembed installed ({rag.reranker.model}); first use downloads the model")
        except ImportError:
            warn("reranker: fastembed missing. Run `uv sync --extra rerank` or set reranker.backend: none")
    else:
        console.print("[dim]info reranker disabled[/dim]")
    index_dir = root / rag.data_dir / "lancedb"
    if index_dir.exists():
        from .rag.store import Store

        stats = Store(index_dir).stats()
        good(f"index: {stats['docs']} docs, {stats['chunks']} chunks in {index_dir.relative_to(root)}")
    else:
        console.print("[dim]info no document index yet: agentkit ingest <folder>[/dim]")

    profile_file = root / "memory" / "profile.md"
    if not profile_file.exists():
        warn("memory/profile.md missing; agents run without user profile")
    else:
        size = len(profile_file.read_text(encoding="utf-8", errors="replace"))
        (warn if size > 4000 else good)(f"memory/profile.md: {size:,} chars, sent with every request")
    from .notes import list_notes as _list_notes

    n_notes = len(_list_notes(root))
    if n_notes:
        good(f"notes: {n_notes} under notes/ (agentkit notes index adds new ones to the search index)")
    from .evals.matrix import discover_suites

    suites = discover_suites(root)
    (good if suites else warn)(f"eval suites: {', '.join(suites) or 'none'} (agentkit evals matrix)")

    # Field watcher
    from .watch.config import load_watch_config

    try:
        wcfg = load_watch_config(root)
        enabled = wcfg.enabled_sources()
        n_top = len(wcfg.top_topics())
        good(f"sources.yaml: {n_top} topics, {len(wcfg.topics) - n_top} sub-topics, {len(enabled)} of {len(wcfg.sources)} sources enabled")
        if wcfg.triage_profile and wcfg.triage_profile not in models.profiles:
            bad(f"sources.yaml triage_profile '{wcfg.triage_profile}' is not in models.yaml")
        deliveries = [d for d in wcfg.deliveries if d.enabled]
        if deliveries:
            unready = [f"{d.label()} needs {', '.join(d.missing())}" for d in deliveries if d.missing()]
            (warn if unready else good)(f"deliveries: {', '.join(d.label() for d in deliveries)}" + (f" — {'; '.join(unready)}" if unready else ""))
        else:
            console.print("[dim]info[/dim] deliveries: none (the digest stays a file; see `deliver:` in sources.yaml)")
        from .watch.feedback import load_feedback

        n_fb = len(load_feedback(root))
        if n_fb:
            good(f"triage feedback: {n_fb} verdicts calibrate the scorer")
        else:
            console.print("[dim]info[/dim] triage feedback: none yet (agentkit watch feedback after a digest)")
    except ConfigError as e:
        bad(f"sources.yaml: {e}")
    for mod in ("ddgs", "feedparser", "trafilatura", "httpx"):
        try:
            __import__(mod)
        except ImportError:
            bad(f"missing dependency {mod}: run `uv sync`")
    seen_db = root / rag.data_dir / "agentkit.sqlite"
    if seen_db.exists():
        from .watch.seen import SeenStore

        store = SeenStore(seen_db)
        good(f"watcher: {store.count()} items seen across {len(store.digests())} digests, {store.cache_count()} cached pages")
        store.close()
    else:
        console.print("[dim]info watcher has not run yet: agentkit watch run[/dim]")
    from .skills import load_skills

    sk = load_skills(root)
    if sk:
        good(f"skills: {len(sk)} ({', '.join(s.name for s in sk)})")
    else:
        console.print("[dim]info[/dim] skills: none (add skills/<name>.md; format in skills/README.md)")
    ep_db = root / rag.data_dir / "episodes.sqlite"
    if ep_db.exists():
        from .harness.episodes import EpisodeStore

        ep_store = EpisodeStore(ep_db)
        good(f"episodes: {ep_store.count()} recorded runs recalled before similar requests")
        ep_store.close()
    else:
        console.print("[dim]info[/dim] episodes: none yet (recorded after finished chat turns; `agentkit episodes index` backfills from runs/)")

    # Task tools: sandbox, file roots, MCP servers
    from .config import load_tools_config
    from .sandbox import Sandbox
    from .tools.files import FilePolicy

    try:
        tcfg = load_tools_config(root)
    except ConfigError as e:
        bad(f"tools.yaml: {e}")
        tcfg = None
    if tcfg is not None:
        sb = Sandbox(root, tcfg.sandbox)
        info = sb.describe(probe_packages=True)
        where = "dedicated venv" if info["dedicated_venv"] else "project venv; scripts/sandbox_setup.sh creates a separate one"
        if info.get("missing"):
            warn(f"sandbox: {info['python']} ({where}); missing {' '.join(info['missing'])}")
        else:
            good(f"sandbox: {info['python']} ({where}); {' '.join(info.get('packages') or [])} importable")
        roots = FilePolicy.from_config(root, tcfg.files).roots
        missing_roots = [str(r) for r in roots if not r.exists()]
        good(f"file tools: {len(roots)} allowed roots" + (f"; not found: {', '.join(missing_roots)}" if missing_roots else ""))
    try:
        import pandas  # noqa: F401
    except ImportError:
        bad("missing dependency pandas: run `uv sync`")
    from .mcp import load_mcp_config

    try:
        mcfg = load_mcp_config(root)
        if mcfg.servers:
            for spec in mcfg.servers.values():
                state = "enabled" if spec.enabled else "disabled"
                target = spec.url or f"{spec.command} {' '.join(spec.args)}".strip()
                secret_ok = all(v for v in (*spec.headers.values(), *spec.env.values()))
                if spec.enabled and not secret_ok:
                    warn(f"mcp {spec.name}: a header or env value is empty; set the variable or its secret command")
                else:
                    good(f"mcp {spec.name} ({state}, {spec.transport}): {target[:70]}")
        else:
            console.print("[dim]info no MCP servers configured (config/mcp.yaml)[/dim]")
    except ConfigError as e:
        bad(f"mcp.yaml: {e}")

    raise typer.Exit(code=0 if ok else 1)


# ------------------------------------------------------------------------ runs


@app.command()
def rate(
    run: Path = typer.Argument(..., help="Run log (runs/<date>/<agent>-<id>.jsonl), as `agentkit runs` lists it"),
    verdict: str = typer.Argument(..., help="good | bad"),
    note: str = typer.Option("", "--note", help="Why; kept with the case"),
) -> None:
    """Rate a past run: good turns become eval cases and preferred episodes, bad ones are excluded from recall."""
    root = _bootstrap()
    from .feedback import rate_run
    from .harness.loop import RunResult
    from .llm.base import ToolCall, Usage

    if verdict not in ("good", "bad"):
        _fail("verdict must be good or bad")
        return
    path = run if run.is_absolute() else root / run
    if not path.exists():
        _fail(f"no run log at {run}")
        return
    recs = read_run(path)
    start = next((r for r in recs if r.get("kind") == "start"), {})
    request = next((r for r in recs if r.get("kind") == "request" and "user_input" in r), None)
    done = next((r for r in reversed(recs) if r.get("kind") == "done"), {})
    if request is None:
        _fail("this log has no agent request in it (pipelines such as watch and research are not rated)")
        return
    agent_name = str(start.get("agent", ""))
    for prefix in ("eval-", "serve-", "api-", "mcp-"):
        agent_name = agent_name[len(prefix):] if agent_name.startswith(prefix) else agent_name
    calls = [ToolCall(id=str(r.get("id", "")), name=str(r["name"]), args=r.get("args") or {}) for r in recs if r.get("kind") == "tool_call"]
    answer = next((r.get("text", "") for r in reversed(recs) if r.get("kind") == "response" and not r.get("tool_calls")), "")
    result = RunResult(text=answer, messages=[], steps=int(done.get("steps", 0)), usage=Usage(), stop_reason=str(done.get("stop_reason", "end_turn")),
                       tool_calls=calls, tool_errors=sum(1 for r in recs if r.get("kind") == "tool_result" and r.get("is_error")))
    console.print(rate_run(root, agent_name, request["user_input"], result, verdict, note=note, run_path=str(path.relative_to(root)), profile=str(start.get("profile", ""))))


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


# ------------------------------------------------------------------- documents


@app.command()
def ingest(
    paths: list[Path] = typer.Argument(..., help="Files or folders (.pdf, .md, .txt)"),
    force: bool = typer.Option(False, "--force", help="Re-index even if the file is unchanged"),
) -> None:
    """Parse, chunk, embed and index documents into the local store."""
    root = _bootstrap()
    from .rag.ingest import ingest_paths
    from .rag.service import get_rag_service

    try:
        svc = get_rag_service(root, with_reranker=False)
    except ConfigError as e:
        _fail(str(e))
        return
    counts: dict[str, int] = {}
    colours = {"added": "green", "updated": "green", "unchanged": "dim", "skipped": "yellow", "error": "red"}

    def progress(res) -> None:  # noqa: ANN001
        counts[res.status] = counts.get(res.status, 0) + 1
        extra = f" ({res.n_pages} pages, {res.n_chunks} chunks)" if res.n_chunks else ""
        tail = f" {res.error}" if res.error else ""
        console.print(f"[{colours[res.status]}]{res.status:<9}[/{colours[res.status]}] {Path(res.path).name}{extra}{tail}")

    results = ingest_paths(
        paths,
        svc.store,
        svc.embedder,
        chunk_chars=svc.cfg.chunk_chars,
        overlap_paragraphs=svc.cfg.chunk_overlap_paragraphs,
        force=force,
        on_progress=progress,
    )
    if not results:
        console.print("no supported files found (.pdf, .md, .txt)")
        return
    stats = svc.store.stats()
    console.print(f"[dim]{counts} | index: {stats['docs']} docs, {stats['chunks']} chunks in {svc.store.path.relative_to(root)}[/dim]")


@app.command()
def docs() -> None:
    """List indexed documents."""
    root = _bootstrap()
    from .rag.service import get_rag_service

    rows = get_rag_service(root, with_reranker=False).store.list_docs()
    if not rows:
        console.print("no documents indexed. Run: agentkit ingest <folder>")
        return
    table = Table(title="Indexed documents")
    for col in ("title", "file", "pages", "chunks", "ingested"):
        table.add_column(col)
    for d in rows:
        table.add_row(d["title"][:70], Path(d["source"]).name, str(d["n_pages"]), str(d["n_chunks"]), d["ingested_at"][:16])
    console.print(table)


@app.command()
def search(
    query: str = typer.Argument(...),
    k: int = typer.Option(6, "-k"),
    doc: str | None = typer.Option(None, "--doc", help="Restrict to documents whose title or filename contains this"),
    no_rerank: bool = typer.Option(False, "--no-rerank"),
) -> None:
    """Show the passages retrieval would hand to the model."""
    root = _bootstrap()
    from .rag.service import get_rag_service

    try:
        svc = get_rag_service(root, with_reranker=not no_rerank)
        hits = svc.retriever.search(query, k=k, doc_ids=svc.resolve_doc_ids(doc))
    except ConfigError as e:
        _fail(str(e))
        return
    if not hits:
        console.print("no results")
        return
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        ranks = f"vec#{h.vec_rank or '-'} fts#{h.fts_rank or '-'}"
        score = f"rerank={h.rerank_score:.2f}" if h.rerank_score is not None else f"rrf={h.score:.4f}"
        console.print(
            f"[bold][{n}][/bold] {c['doc_title'][:60]}, p.{c['page_start']}-{c['page_end']} "
            f"[dim]({Path(c['source']).name}; {ranks} {score})[/dim]"
        )
        text = c["text"].replace("\n", " ")
        console.print("    " + text[:400] + ("…" if len(text) > 400 else ""))


@app.command()
def ask(
    question: str = typer.Argument(...),
    profile: str | None = typer.Option(None, "--profile", "-p"),
    model: str | None = typer.Option(None, "--model"),
    doc: str | None = typer.Option(None, "--doc", help="Restrict to documents whose title or filename contains this"),
    k: int | None = typer.Option(None, "-k", help="Passages to use (default: rag.top_k)"),
    whole: bool | None = typer.Option(None, "--whole/--rag", help="Force whole-document or retrieval mode (default: auto)"),
    no_rerank: bool = typer.Option(False, "--no-rerank"),
    show_passages: bool = typer.Option(False, "--show-passages"),
) -> None:
    """Answer a question from the indexed documents, with checked citations."""
    root = _bootstrap()
    from .rag.answer import format_passages
    from .rag.ask import ask_documents
    from .rag.service import get_rag_service

    try:
        models = load_models(root)
        prof = resolve_profile(models, None, profile)
        if model:
            prof = replace(prof, model=model)
        provider = make_provider(prof)
        svc = get_rag_service(root, with_reranker=not no_rerank)
    except ConfigError as e:
        _fail(str(e))
        return

    memory = load_memory_profile(root)
    log = RunLog(root, "ask", prof.name)
    log.write("request", question=question, doc=doc, k=k, whole=whole)
    started = time.monotonic()
    try:
        ans = ask_documents(
            question, svc, provider, context_window=prof.context_window, doc=doc, k=k, whole=whole, extra_context=memory,
            on_retrieval=lambda hits: log.write("retrieval", hits=hits),
            on_warning=lambda w: console.print(f"[yellow]warning: {w}[/yellow]"),
        )
    except ConfigError as e:
        _fail(str(e))
        return
    except Exception as e:  # noqa: BLE001 - surface provider/store errors
        log.write("error", error=f"{type(e).__name__}: {e}")
        _fail(f"{type(e).__name__}: {e}")
        return

    if show_passages and ans.hits:
        console.print("[dim]" + format_passages(ans.hits)[0] + "[/dim]\n")
    console.print(ans.text)
    cited = ans.cited_sources()
    if cited:
        console.print("\n[bold]Sources[/bold]")
        for s in cited:
            tag = f"[{s.n}]" if ans.mode == "rag" else f"[p.{s.n}]"
            console.print(f"  {tag} {s.label()}")
    elif ans.hits:
        console.print("[yellow]the answer contains no citations[/yellow]")
    if ans.dropped_citations:
        console.print(f"[yellow]dropped citations to passages that were not retrieved: {ans.dropped_citations}[/yellow]")
    u = ans.usage
    seconds = time.monotonic() - started
    console.print(
        f"[dim]mode={ans.mode} model={prof.model} in={u.input_tokens} out={u.output_tokens} "
        f"{seconds:.1f}s log={log.path.relative_to(root)}[/dim]"
    )
    log.write("done", mode=ans.mode, text=ans.text, cited=ans.cited, dropped=ans.dropped_citations, usage=u.as_dict(), seconds=round(seconds, 2))


# ----------------------------------------------------------------------- evals

evals_app = typer.Typer(help="Evaluate the agents: one suite, or every suite against every model profile.", no_args_is_help=True)
app.add_typer(evals_app, name="evals")


def _mark(v: bool | None) -> str:
    return "[green]✓[/green]" if v else ("[red]✗[/red]" if v is False else "[dim]-[/dim]")


@evals_app.command("suites")
def evals_suites() -> None:
    """List the eval suites under evals/ with their case counts."""
    root = _bootstrap()
    from .evals.matrix import discover_suites

    table = Table(title="Eval suites")
    for col in ("suite", "kind", "cases", "file"):
        table.add_column(col)
    for name in discover_suites(root):
        folder = root / "evals" / name
        if (folder / "questions.yaml").exists():
            from .evals.doc_qa import load_cases

            _, cases = load_cases(folder / "questions.yaml")
            table.add_row(name, "doc-qa", str(len(cases)), f"evals/{name}/questions.yaml")
        elif name == "triage":
            from .evals.triage_eval import load_triage_cases

            _, cases = load_triage_cases(folder / "cases.yaml")
            table.add_row(name, "triage", str(len(cases)), f"evals/{name}/cases.yaml")
        else:
            from .evals.agents import load_suite

            suite = load_suite(folder / "cases.yaml", name)
            table.add_row(name, f"agent ({suite.agent})", str(len(suite.cases)), f"evals/{name}/cases.yaml")
    console.print(table)


@evals_app.command("run")
def evals_run(
    name: str = typer.Argument("doc-qa", help="Suite under evals/ (see: agentkit evals suites)"),
    profile: str | None = typer.Option(None, "--profile", "-p"),
    model: str | None = typer.Option(None, "--model"),
    retrieval_only: bool = typer.Option(False, "--retrieval-only", help="doc-qa: score retrieval only, no answers"),
    no_rerank: bool = typer.Option(False, "--no-rerank", help="doc-qa: skip the reranker"),
    offline: bool = typer.Option(False, "--offline", help="Skip cases that need the network"),
    no_feedback: bool = typer.Option(False, "--no-feedback", help="triage: hand-written cases only, no recorded verdicts"),
    repeat: int = typer.Option(1, "--repeat", "-r", min=1, max=5, help="agent suites: run each case this many times and report consistency"),
    gate: bool = typer.Option(False, "--gate", help="Exit 1 when the pass rate drops by more than --gate-drop against the previous report of this suite and profile"),
    gate_drop: float = typer.Option(0.1, "--gate-drop", min=0.0, max=1.0, help="Largest acceptable drop in pass rate for --gate"),
) -> None:
    """Run one eval suite and save a JSON report under evals/reports/."""
    root = _bootstrap()
    from .evals.matrix import discover_suites

    if name not in discover_suites(root):
        _fail(f"unknown eval suite '{name}' (available: {', '.join(discover_suites(root)) or 'none'})")
        return
    try:
        prof = resolve_profile(load_models(root), None, profile)
        if model:
            prof = replace(prof, model=model)
        provider = None if (retrieval_only and name == "doc-qa") else make_provider(prof)
    except ConfigError as e:
        _fail(str(e))
        return
    label = ("retrieval-only" if provider is None else prof.name + (f"-{model}" if model else "")).replace("/", "_").replace(":", "-")

    if name == "doc-qa":
        from .evals.doc_qa import load_cases, run_eval, save_report, summarize
        from .rag.service import get_rag_service

        k, cases = load_cases(root / "evals" / name / "questions.yaml")
        svc = get_rag_service(root, with_reranker=not no_rerank)
        if no_rerank:
            label += "-norerank"

        def on_case(r) -> None:  # noqa: ANN001
            console.print(f"{_mark(r.retrieval_hit)} retr {_mark(r.keyword_pass)} kw {_mark(r.citations_pass)} cite {r.seconds:>6.1f}s  {r.q[:72]}")
            if r.retrieval_hit is False:
                console.print(f"      [dim]top: {', '.join(r.top[:4])}[/dim]")
            if r.keyword_pass is False or r.citations_pass is False:
                console.print(f"      [dim]answer: {r.answer[:220].replace(chr(10), ' ')}[/dim]")

        results = run_eval(cases, svc, provider, k, on_case=on_case)
        summary = summarize(results)
        report = save_report(root, name, label, results, summary)
        console.print(
            f"\n[bold]n={summary['n']} retrieval={summary['retrieval_hit_rate']} keywords={summary['keyword_pass_rate']} "
            f"citations={summary['citation_pass_rate']} mean={summary['mean_seconds']}s[/bold]"
        )
    elif name == "triage":
        from .evals.triage_eval import feedback_cases, load_triage_cases, run_triage_eval, save_triage_report, summarize_triage
        from .watch.config import load_watch_config
        from .watch.feedback import load_feedback

        assert provider is not None
        batch, cases = load_triage_cases(root / "evals" / name / "cases.yaml")
        wcfg = load_watch_config(root)
        feedback = [] if no_feedback else load_feedback(root)
        cases += feedback_cases(feedback, wcfg.min_score)
        if feedback:
            console.print(f"[dim]{len(cases) - len(feedback)} hand-written cases + {len(feedback)} recorded verdicts (each scored with itself left out of the examples)[/dim]")
        results, usage, seconds = run_triage_eval(cases, wcfg.topics, load_memory_profile(root), provider, batch_size=batch,
                                                  effort=wcfg.triage_effort, feedback=feedback, min_score=wcfg.min_score)
        for r in results:
            tag = "[dim]fb[/dim] " if r.origin == "feedback" else "   "
            want = f"{r.expect[0]}-{r.expect[1]}" + (f" {r.expect_topic}" if r.expect_topic else "")
            got = f"{r.score}" + (f" {r.topic}" if r.expect_topic else "")
            console.print(f"{_mark(r.passed)} {tag}{got:>18} want {want:<22} {r.title[:60]}" + (f"  [dim]{r.why[:60]}[/dim]" if not r.passed and r.why else ""))
        summary = summarize_triage(results, usage, seconds)
        report = save_triage_report(root, label, results, summary)
        parts = " ".join(f"{k}={v['passed']}/{v['n']}" for k, v in summary["by_origin"].items()) if len(summary["by_origin"]) > 1 else ""
        console.print(f"\n[bold]n={summary['n']} pass={summary['pass_rate']} {parts} unscored={summary['unscored']} mean_out_of_range={summary['mean_out_of_range']} {seconds}s[/bold]")
    else:
        from .evals.agents import load_suite, run_agent_suite, save_agent_report, summarize_agent_results

        assert provider is not None
        suite = load_suite(root / "evals" / name / "cases.yaml", name)

        def on_agent_case(r) -> None:  # noqa: ANN001
            if r.skipped:
                console.print(f"[dim]-[/dim] skip  {r.name} (needs network)")
                return
            failed = [k for k, v in r.checks.items() if not v]
            blocked = f" [yellow]blocked={','.join(r.blocked)}[/yellow]" if r.blocked else ""
            console.print(f"{_mark(r.passed)} {r.seconds:>6.1f}s steps={r.steps} tools={','.join(r.tools_called) or '-'}{blocked}  {r.name}" + (f"  [red]{','.join(failed)}[/red]" if failed else ""))
            if not r.passed:
                console.print(f"      [dim]{(r.error or r.answer)[:240].replace(chr(10), ' ')}[/dim]")

        results = run_agent_suite(suite, root, provider, default_registry, memory_profile=load_memory_profile(root), offline=offline, repeat=repeat, on_case=on_agent_case)
        summary = summarize_agent_results(results)
        report = save_agent_report(root, name, label, results, summary)
        fooled = f" [yellow]fooled={summary['fooled']}[/yellow]" if summary.get("fooled") else ""
        console.print(f"\n[bold]n={summary['n']} pass={summary['pass_rate']} mean={summary['mean_seconds']}s steps={summary['mean_steps']} cost≈${summary['cost_usd']:.4f}{fooled}[/bold]")
        if summary.get("consistency") is not None:
            console.print(f"[bold]consistency={summary['consistency']} over {summary['repeat']} attempts[/bold]" + (f"  flaky: {', '.join(summary['flaky'])}" if summary["flaky"] else ""))
    console.print(f"[dim]report: {report.relative_to(root)}[/dim]")
    if gate:
        metric = _gate_metric(summary)
        previous = [p for p in sorted((root / "evals" / "reports").glob(f"*-{name}-{label}.json")) if p.name != report.name]
        if not previous or metric is None:
            console.print("[dim]gate: no previous report to compare with[/dim]")
            return
        try:
            before = _gate_metric(json.loads(previous[-1].read_text(encoding="utf-8")).get("summary") or {})
        except (OSError, json.JSONDecodeError):
            before = None
        if before is None:
            console.print("[dim]gate: previous report has no comparable metric[/dim]")
            return
        if before - metric > gate_drop:
            console.print(f"[red]REGRESSION: {before * 100:.0f}% → {metric * 100:.0f}% (previous {previous[-1].name})[/red]")
            raise typer.Exit(1)
        console.print(f"[green]gate ok: {before * 100:.0f}% → {metric * 100:.0f}%[/green]")


def _gate_metric(summary: dict) -> float | None:
    """The pass rate an eval summary is gated on: agent and triage suites have pass_rate, doc-qa its keyword pass rate."""
    for key in ("pass_rate", "keyword_pass_rate"):
        v = summary.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return None


@evals_app.command("matrix")
def evals_matrix(
    suites: str | None = typer.Option(None, "--suites", "-s", help="Comma-separated suites (default: all under evals/)"),
    profiles: str | None = typer.Option(None, "--profiles", "-p", help="Comma-separated model profiles (default: the default profile)"),
    offline: bool = typer.Option(False, "--offline", help="Skip cases that need the network"),
    repeat: int = typer.Option(1, "--repeat", "-r", min=1, max=5, help="agent suites: run each case this many times"),
    notify: bool = typer.Option(False, "--notify", help="Compare with the previous matrix, add the operations summary, send a system notification (for the weekly job)"),
    gate: bool = typer.Option(False, "--gate", help="Exit 1 when any cell drops by more than --gate-drop against the previous matrix"),
    gate_drop: float = typer.Option(0.1, "--gate-drop", min=0.0, max=1.0),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Run every suite against every profile and write a Markdown table (pass rate, latency, cost)."""
    root = _bootstrap()
    from .evals.matrix import (
        compare_matrices,
        discover_suites,
        load_matrix,
        matrix_notification,
        previous_matrix,
        regressions,
        render_matrix,
        run_matrix,
        save_matrix,
    )
    from .ops.stats import ops_summary

    models = load_models(root)
    suite_names = [s.strip() for s in suites.split(",") if s.strip()] if suites else discover_suites(root)
    profile_names = [p.strip() for p in profiles.split(",") if p.strip()] if profiles else [models.default_profile]
    unknown = [s for s in suite_names if s not in discover_suites(root)]
    if unknown:
        _fail(f"unknown suites: {', '.join(unknown)} (available: {', '.join(discover_suites(root))})")
        return
    for p in profile_names:
        try:
            models.get(p)
        except ConfigError as e:
            _fail(str(e))
            return
    console.print(f"[dim]suites={suite_names} profiles={profile_names}{' offline' if offline else ''}[/dim]")
    report = run_matrix(root, suite_names, profile_names, models, default_registry, make_provider=make_provider, offline=offline, repeat=repeat, progress=_progress_printer(quiet))
    md, js = save_matrix(root, report)
    ops = ops_summary(root, 7)
    with md.open("a", encoding="utf-8") as f:  # the matrix table doubles as the weekly operations record
        f.write("\n" + ops.markdown())
    console.print()
    console.print(render_matrix(report), markup=False, highlight=False)
    console.print(ops.line())
    console.print(f"[dim]{report.seconds:.0f}s · {md.relative_to(root)} · {js.relative_to(root)}[/dim]")
    prev_path = previous_matrix(root, before=js) if (notify or gate) else None
    previous = None
    if prev_path is not None:
        try:
            previous = load_matrix(prev_path)
        except (OSError, ValueError, TypeError) as e:
            console.print(f"[yellow]could not read {prev_path.name}: {e}[/yellow]")
    changes = compare_matrices(previous, report) if previous else []
    if previous:
        console.print(f"[dim]vs {prev_path.name}: {'; '.join(changes) if changes else 'no changes'}[/dim]")
    if notify:
        from .watch.deliver import system_notify

        title, body = matrix_notification(report, changes)
        try:
            system_notify(title, f"{body} · {ops.line()}"[:600])
            console.print(f"[dim]notified: {title}[/dim]")
        except Exception as e:  # noqa: BLE001 - a failed notification must not fail the job
            console.print(f"[yellow]notification failed: {e}[/yellow]")
    if gate:
        if previous is None:
            console.print("[dim]gate: no previous matrix to compare with[/dim]")
            return
        worse = regressions(previous, report, max_drop=gate_drop)
        if worse:
            console.print("[red]REGRESSION: " + "; ".join(worse) + "[/red]")
            raise typer.Exit(1)
        console.print("[green]gate ok: no cell dropped by more than " + f"{gate_drop * 100:.0f} points[/green]")


@evals_app.command("report")
def evals_report(path: Path | None = typer.Argument(None, help="A matrix .md under evals/reports (default: the latest)")) -> None:
    """Print the latest model matrix."""
    root = _bootstrap()
    if path is None:
        candidates = sorted((root / "evals" / "reports").glob("*-matrix.md"))
        if not candidates:
            _fail("no matrix yet: agentkit evals matrix")
            return
        path = candidates[-1]
    console.print(path.read_text(encoding="utf-8"), markup=False, highlight=False)


# ------------------------------------------------------------------ operations


@app.command()
def stats(
    days: int = typer.Option(7, "--days", "-d", min=1, help="Window in days"),
    agent: str | None = typer.Option(None, "--agent", "-a", help="Only this agent (chat, serve and eval runs of it)"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
    markdown: bool = typer.Option(False, "--markdown", help="Markdown table, as appended to matrix reports"),
) -> None:
    """Operational statistics from the run logs: runs, failures, latency percentiles, tool errors, escalations, ratings, model builds."""
    root = _bootstrap()
    from .ops.stats import ops_summary

    s = ops_summary(root, days, agent=agent)
    if as_json:
        console.print_json(json.dumps(s.as_dict(), default=str))
        return
    if markdown:
        console.print(s.markdown(), markup=False, highlight=False)
        return
    console.print(s.line())
    if not s.agents:
        return
    table = Table(title=f"Agents, last {days} days (since {s.since}); --markdown for steps and compactions too")
    table.add_column("agent", no_wrap=True)
    for col in ("runs", "failed", "p50 s", "p95 s", "tool err", "escal."):
        table.add_column(col, justify="right")
    table.add_column("models", overflow="fold")
    for a in s.agents:
        models = ", ".join(f"{m} ×{n}" if len(a.models) > 1 else m for m, n in sorted(a.models.items()))
        failed = f"[red]{a.failed}[/red]" if a.failed else "0"
        table.add_row(a.agent, str(a.runs), failed, f"{a.p50_seconds:.0f}", f"{a.p95_seconds:.0f}",
                      f"{a.tool_errors}/{a.tool_calls}", str(a.escalations), models)
    console.print(table)


@app.command()
def prune(
    days: int | None = typer.Option(None, "--days", min=1, help="Delete what is older than this (default: ops.retention_days in config/models.yaml)"),
    episodes: bool = typer.Option(True, "--episodes/--no-episodes", help="Also delete unrated episodes older than the window"),
    reports: bool = typer.Option(True, "--reports/--no-reports", help="Also delete per-run eval JSON older than the window (matrix tables stay)"),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Show what would go"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Retention: remove old run logs, per-run eval reports and unrated episodes."""
    root = _bootstrap()
    from .config import load_ops_config
    from .ops.prune import prune_reports, prune_runs

    window = days or load_ops_config(root).retention_days
    folders = prune_runs(root, window, dry_run=True)
    files = prune_reports(root, window, dry_run=True) if reports else []
    n_files = sum(len(list(f.glob("*.jsonl"))) for f in folders)
    console.print(f"older than {window} days: {len(folders)} run-log days ({n_files} files), {len(files)} eval reports" + (", unrated episodes" if episodes else ""))
    if dry_run:
        for f in folders:
            console.print(f"  [dim]{f.relative_to(root)}/[/dim]")
        for f in files:
            console.print(f"  [dim]{f.relative_to(root)}[/dim]")
        return
    if not (folders or files or episodes):
        return
    if not yes and not typer.confirm("delete?", default=False):
        return
    prune_runs(root, window)
    if reports:
        prune_reports(root, window)
    removed = 0
    if episodes:
        from .harness.context import open_episodes

        store = open_episodes(root)
        try:
            removed = store.prune(window)
        finally:
            store.close()
    console.print(f"removed {len(folders)} run-log days, {len(files)} eval reports, {removed} episodes")


# ----------------------------------------------------------------------- serve

serve_app = typer.Typer(help="Expose the agents to other programs (MCP for Claude Code and Cursor, an OpenAI-compatible API for chat UIs).", no_args_is_help=True)
app.add_typer(serve_app, name="serve")


@serve_app.command("mcp")
def serve_mcp(
    profile: str | None = typer.Option(None, "--profile", "-p", help="Model profile for every agent"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve gated tools (run_python, write_file, remember) without asking"),
) -> None:
    """Run as an MCP server over stdio. Add to Claude Code with: claude mcp add agentkit -- uv run --directory <this folder> agentkit serve mcp"""
    root = _bootstrap()
    from .serve import Services
    from .serve.mcp_server import McpServer, serve_stdio

    try:
        services = Services.open(root, profile=profile, approve_all=yes)
    except ConfigError as e:
        _fail(str(e))
        return
    info = services.describe()
    err.print(f"[dim]agentkit mcp: profile={info['default_profile']} model={info['model']} agents={services.agent_names()}[/dim]")
    serve_stdio(McpServer(services))


@serve_app.command("api")
def serve_api(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (0.0.0.0 exposes it to the network; set AGENTKIT_API_KEY then)"),
    port: int = typer.Option(8765, "--port"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Model profile for every agent"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Approve gated tools without asking"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No request log"),
) -> None:
    """Run an OpenAI-compatible API: each agent is a model. Point Open WebUI at http://HOST:PORT/v1."""
    root = _bootstrap()
    from .serve import Services
    from .serve.openai_api import make_server, serve_forever

    try:
        services = Services.open(root, profile=profile, approve_all=yes)
    except ConfigError as e:
        _fail(str(e))
        return
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("AGENTKIT_API_KEY"):
        err.print("[yellow]warning: binding beyond localhost without AGENTKIT_API_KEY; anyone on the network can run your agents[/yellow]")
    server = make_server(services, host, port, quiet=quiet)
    serve_forever(server)


# ----------------------------------------------------------------------- watch

watch_app = typer.Typer(help="Field watcher: collect new work on your topics, triage it, write a digest.", no_args_is_help=True)
app.add_typer(watch_app, name="watch")


def _progress_printer(quiet: bool):  # noqa: ANN202
    def say(stage: str, msg: str) -> None:
        if not quiet:
            console.print(f"[dim]{stage:>8}[/dim] {msg}")

    return say


@watch_app.command("run")
def watch_run(
    profile: str | None = typer.Option(None, "--profile", "-p", help="Model profile for theme writing (default: models.yaml default)"),
    triage_profile: str | None = typer.Option(None, "--triage-profile", help="Model profile for relevance scoring (default: sources.yaml)"),
    days: int | None = typer.Option(None, "--days", help="Lookback window in days (default: sources.yaml lookback_days)"),
    limit: int | None = typer.Option(None, "--limit", help="Only process the newest N new items (quick test)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the digest; write nothing, mark nothing seen"),
    no_triage: bool = typer.Option(False, "--no-triage", help="Skip relevance scoring; keep every new item"),
    no_synth: bool = typer.Option(False, "--no-synth", help="Skip theme writing; plain list"),
    out: Path | None = typer.Option(None, "--out", help="Write the digest to this path instead of digests/<date>.md"),
    no_deliver: bool = typer.Option(False, "--no-deliver", help="Write the file only; skip the deliveries in sources.yaml"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Only print the summary line"),
) -> None:
    """Collect, dedupe, triage and summarise new items into digests/YYYY-MM-DD.md."""
    root = _bootstrap()
    from .watch.config import load_watch_config
    from .watch.deliver import deliver
    from .watch.feedback import load_feedback
    from .watch.pipeline import run_watch
    from .watch.seen import SeenStore

    try:
        cfg = load_watch_config(root)
        models = load_models(root)
        prof = resolve_profile(models, None, profile)
        tri = resolve_profile(models, cfg.triage_profile or prof.name, triage_profile)
        provider = None if no_synth else make_provider(prof)
        triage_provider = None if no_triage else (provider if tri.name == prof.name and provider else make_provider(tri))
    except ConfigError as e:
        _fail(str(e))
        return

    from .config import load_rag_config

    store = SeenStore(root / load_rag_config(root).data_dir / "agentkit.sqlite")
    log = RunLog(root, "field-watcher", prof.name)
    log.write("request", days=days, limit=limit, dry_run=dry_run, triage_profile=tri.name, no_triage=no_triage, no_synth=no_synth)
    if not quiet:
        console.print(f"[dim]synthesis={prof.name} ({prof.model}) triage={'off' if no_triage else f'{tri.name} ({tri.model}, effort {cfg.triage_effort})'}[/dim]")
    try:
        res = run_watch(
            root, cfg, store,
            provider=provider, triage_provider=triage_provider,
            profile_text=load_memory_profile(root), days=days, limit=limit, dry_run=dry_run,
            no_triage=no_triage, no_synth=no_synth, out=out, model_label=prof.model,
            on_progress=_progress_printer(quiet), log=log.write, feedback=load_feedback(root),
        )
    except Exception as e:  # noqa: BLE001 - surface the failure, keep the log
        log.write("error", error=f"{type(e).__name__}: {e}")
        _fail(f"{type(e).__name__}: {e}")
        return
    finally:
        store.close()
    log.write("done", path=str(res.path) if res.path else None, new=res.new, kept=res.kept, themes=len(res.themes),
              usage=res.usage.as_dict(), seconds=round(res.seconds, 1), errors=res.errors)
    if dry_run:
        console.print()
        console.print(res.markdown, markup=False, highlight=False)
    for e in res.errors:
        console.print(f"[yellow]warning: {e}[/yellow]")
    if res.new == 0:
        console.print(f"[bold]no new items[/bold] ({res.collected} collected, {res.already_seen} already seen) · {res.seconds:.0f}s")
        return
    where = f" → {res.path.relative_to(root)}" if res.path else " (not written)"
    console.print(
        f"[bold]{res.new} new → {res.kept} kept → {len(res.themes)} themes[/bold]{where} · "
        f"{res.seconds:.0f}s · in={res.usage.input_tokens} out={res.usage.output_tokens} · log={log.path.relative_to(root)}"
    )
    if res.path and res.kept and not no_deliver and cfg.deliveries:
        reports = deliver(cfg.deliveries, markdown=res.markdown, path=res.path.relative_to(root))
        log.write("deliver", reports=[r.__dict__ for r in reports])
        _print_deliveries(reports)
    if res.path and res.kept and not quiet:
        console.print("[dim]rate it: agentkit watch feedback[/dim]")


def _print_deliveries(reports) -> None:  # noqa: ANN001
    for r in reports:
        mark = "[green]sent[/green]" if r.ok else "[yellow]skipped[/yellow]"
        console.print(f"{mark} {r.label}: {r.detail}")


@watch_app.command("deliver")
def watch_deliver(
    date: str | None = typer.Option(None, "--date", "-d", help="Digest date YYYY-MM-DD (default: the latest file)"),
    only: str | None = typer.Option(None, "--only", help="One delivery kind or name from sources.yaml"),
) -> None:
    """Send an existing digest through the deliveries in sources.yaml (a way to test them)."""
    root = _bootstrap()
    from .watch.config import load_watch_config
    from .watch.deliver import deliver

    try:
        cfg = load_watch_config(root)
    except ConfigError as e:
        _fail(str(e))
        return
    folder = root / cfg.digest_dir
    path = folder / f"{date}.md" if date else max(folder.glob("????-??-??.md"), default=None)
    if path is None or not path.exists():
        _fail(f"no digest found in {folder.relative_to(root)}" + (f" for {date}" if date else ""))
        return
    if not cfg.deliveries:
        _fail("no deliveries configured: add a `deliver:` list to config/sources.yaml")
        return
    reports = deliver(cfg.deliveries, markdown=path.read_text(), path=path.relative_to(root), only=only)
    if not reports:
        _fail(f"no delivery matches '{only}'")
        return
    _print_deliveries(reports)


@watch_app.command("feedback")
def watch_feedback(
    date: str | None = typer.Option(None, "--date", "-d", help="Digest date YYYY-MM-DD (default: the latest run)"),
    good: list[int] = typer.Option([], "--good", "-g", help="Item numbers worth keeping (repeatable)"),
    bad: list[int] = typer.Option([], "--bad", "-b", help="Item numbers that should not have been kept (repeatable)"),
    topic: list[str] = typer.Option([], "--topic", "-t", help="Topic corrections as N=topic-id (repeatable)"),
    note: str = typer.Option("", "--note", help="Note attached to every item marked in this call"),
    missed: bool = typer.Option(False, "--missed", help="Review what the model left out instead of what it kept"),
    show: bool = typer.Option(False, "--show", help="List the verdicts recorded so far"),
) -> None:
    """Tell the watcher which digest items were worth it. Verdicts calibrate the next triage and become eval cases."""
    root = _bootstrap()
    from rich.prompt import Prompt

    from .config import load_rag_config
    from .watch.config import load_watch_config
    from .watch.feedback import Feedback, add_feedback, feedback_path, load_feedback
    from .watch.seen import SeenStore

    if show:
        entries = load_feedback(root)
        if not entries:
            console.print("no verdicts yet")
            return
        table = Table(title=f"Triage feedback ({len(entries)} verdicts in {feedback_path(root).relative_to(root)})")
        for c in ("date", "verdict", "model", "topic", "title", "note"):
            table.add_column(c)
        for e in sorted(entries, key=lambda e: e.date, reverse=True):
            table.add_row(e.date, "[green]good[/green]" if e.verdict == "good" else "[red]bad[/red]",
                          "" if e.model_score is None else str(e.model_score), e.topic or e.model_topic, e.title[:60], e.note[:40])
        console.print(table)
        return

    try:
        cfg = load_watch_config(root)
    except ConfigError as e:
        _fail(str(e))
        return
    db = root / load_rag_config(root).data_dir / "agentkit.sqlite"
    if not db.exists():
        _fail("the watcher has not run yet")
        return
    store = SeenStore(db)
    digest = f"{date}.md" if date else store.latest_digest()
    rows = store.digest_items(digest) if digest else []
    store.close()
    if not rows:
        _fail(f"no items recorded for digest {digest or '(none)'}; run `agentkit watch run` first")
        return
    listed = [r for r in rows if r["rank"] > 0]
    if missed:
        shown = [r for r in rows if r["rank"] == 0]
        numbered = list(enumerate(shown, start=1))
        console.print(f"[dim]{digest}: {len(shown)} items the model left out (overflow, below threshold or unscored), best first[/dim]")
    elif listed:
        numbered = [(r["rank"], r) for r in listed]
    else:  # a digest written before positions were recorded: number by score
        numbered = list(enumerate([r for r in rows if r["score"] is not None and r["score"] >= cfg.min_score], start=1))
        console.print(f"[dim]{digest} predates item positions; numbers below follow score order, not the file[/dim]")
    by_n = {n: r for n, r in numbered}
    topic_ids = set(cfg.topic_ids()) | {"none"}

    corrections: dict[int, str] = {}
    for spec in topic:
        n_str, _, tid = spec.partition("=")
        if not n_str.isdigit() or tid not in topic_ids:
            _fail(f"--topic wants N=topic-id with a known id (agentkit watch topics); got '{spec}'")
            return
        corrections[int(n_str)] = tid
    marks: dict[int, str] = {n: "good" for n in good} | {n: "bad" for n in bad} | {n: "good" for n in corrections if n not in bad}
    unknown = [n for n in marks if n not in by_n]
    if unknown:
        _fail(f"no item numbered {', '.join(map(str, unknown))} in {digest}")
        return
    notes: dict[int, str] = {n: note for n in marks} if note else {}

    if not marks:  # interactive
        console.print(f"[dim]{digest}: g good · b bad · s skip · q quit · <topic-id> = good with that topic · add a note after a space[/dim]")
        for n, r in numbered:
            score = "" if r["score"] is None else f"score {r['score']}"
            console.print(f"\n[bold][{n}][/bold] {r['title']}\n    [dim]{r['source']} · {score} · {r['topic'] or 'no topic'}" + (f" · {r['why'][:100]}" if r["why"] else "") + "[/dim]")
            raw = Prompt.ask("  verdict", default="s").strip()
            if not raw or raw in ("s", "skip"):
                continue
            if raw in ("q", "quit"):
                break
            head, _, rest = raw.partition(" ")
            if head in ("g", "good"):
                marks[n] = "good"
            elif head in ("b", "bad"):
                marks[n] = "bad"
            elif head in topic_ids:
                marks[n] = "good"
                corrections[n] = head
            else:
                console.print(f"  [yellow]unknown answer '{raw}', skipped[/yellow]")
                continue
            if rest.strip():
                notes[n] = rest.strip()
    if not marks:
        console.print("nothing recorded")
        return

    today = time.strftime("%Y-%m-%d")
    new = [
        Feedback(
            title=by_n[n]["title"], url=by_n[n]["url"], verdict=v, date=today, digest=digest, source=by_n[n]["source"],
            summary=by_n[n]["summary"], model_score=by_n[n]["score"], model_topic=by_n[n]["topic"],
            topic=corrections.get(n, ""), note=notes.get(n, ""),
        )
        for n, v in marks.items()
    ]
    merged = add_feedback(root, new)
    n_good = sum(1 for e in new if e.verdict == "good")
    console.print(
        f"recorded {len(new)} verdicts ({n_good} good, {len(new) - n_good} bad) → {feedback_path(root).relative_to(root)} "
        f"({len(merged)} total). The next `watch run` quotes recent ones to the triage model; `evals run triage` scores against all of them."
    )


@watch_app.command("topics")
def watch_topics() -> None:
    """Show the watch topics, their sub-topics and how many sources feed each."""
    root = _bootstrap()
    from .watch.config import load_watch_config

    try:
        cfg = load_watch_config(root)
    except ConfigError as e:
        _fail(str(e))
        return
    for t in cfg.top_topics():
        n_src = sum(1 for s in cfg.enabled_sources() if s.topic == t.id)
        console.print(f"[bold]{t.id}[/bold]  {t.name}  [dim]{n_src} sources[/dim]")
        for s in cfg.subtopics(t.id):
            console.print(f"  [cyan]{s.id:<18}[/cyan] {s.name}")
            if s.description:
                console.print(f"  {'':<18} [dim]{' '.join(s.description.split())[:120]}[/dim]")
        console.print()


@watch_app.command("sources")
def watch_sources(
    probe: bool = typer.Option(False, "--probe", help="Fetch every enabled source now and count items"),
    days: int | None = typer.Option(None, "--days"),
) -> None:
    """List the configured sources; with --probe, fetch each one and show counts and errors."""
    root = _bootstrap()
    from .watch.config import load_watch_config
    from .watch.sources import collect, since_datetime

    try:
        cfg = load_watch_config(root)
    except ConfigError as e:
        _fail(str(e))
        return
    reports = {}
    if probe:
        since = since_datetime(days or cfg.lookback_days)
        console.print(f"[dim]probing {len(cfg.enabled_sources())} sources since {since.date().isoformat()}[/dim]")
        _, reps = collect(cfg.enabled_sources(), since, on_progress=lambda r: console.print(
            f"[dim]  {r.spec.label()}: {'failed ' + r.error if r.error else str(r.count) + ' items'} ({r.seconds:.1f}s)[/dim]"))
        reports = {id(r.spec): r for r in reps}
    n_sub = len(cfg.topics) - len(cfg.top_topics())
    table = Table(title=f"Sources ({len(cfg.top_topics())} topics, {n_sub} sub-topics: agentkit watch topics)")
    cols = ["kind", "name", "topic", "query / url", "max", "on"] + (["items", "status"] if probe else [])
    for c in cols:
        table.add_column(c)
    for s in cfg.sources:
        row = [s.kind, s.name, s.topic, (s.query or s.url)[:60], str(s.max), "yes" if s.enabled else "[dim]no[/dim]"]
        if probe:
            r = reports.get(id(s))
            if r is None:
                row += ["", "[dim]disabled[/dim]"]
            elif r.error:
                row += ["", f"[red]{r.error[:50]}[/red]"]
            else:
                row += [str(r.count), f"[green]ok[/green] {r.seconds:.1f}s"]
        table.add_row(*row)
    console.print(table)


@watch_app.command("seen")
def watch_seen(limit: int = typer.Option(20, "--limit", "-n")) -> None:
    """Show items already included in digests."""
    root = _bootstrap()
    from .config import load_rag_config
    from .watch.seen import SeenStore

    path = root / load_rag_config(root).data_dir / "agentkit.sqlite"
    if not path.exists():
        console.print("the watcher has not run yet")
        return
    store = SeenStore(path)
    rows = store.recent(limit)
    table = Table(title=f"Seen items ({store.count()} total)")
    for c in ("first seen", "digest", "source", "score", "title"):
        table.add_column(c)
    for r in rows:
        table.add_row(r["first_seen"][:16], r["digest"], r["source"], "" if r["score"] is None else str(r["score"]), r["title"][:70])
    console.print(table)
    store.close()


@watch_app.command("reset")
def watch_reset(yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask")) -> None:
    """Forget every seen item, so the next run reports everything in the window again."""
    root = _bootstrap()
    from .config import load_rag_config
    from .watch.seen import SeenStore

    path = root / load_rag_config(root).data_dir / "agentkit.sqlite"
    if not path.exists():
        console.print("nothing to reset")
        return
    store = SeenStore(path)
    n = store.count()
    if not yes and not typer.confirm(f"Forget {n} seen items?", default=False):
        store.close()
        return
    store.clear()
    store.close()
    console.print(f"forgot {n} items")


# -------------------------------------------------------------------- research


@app.command()
def research(
    question: str = typer.Argument(..., help="The question to research"),
    profile: str | None = typer.Option(None, "--profile", "-p"),
    model: str | None = typer.Option(None, "--model"),
    max_sources: int = typer.Option(8, "--max-sources", help="Pages and papers to read in the first round"),
    rounds: int = typer.Option(1, "--rounds", "-r", min=1, max=4, help="Search rounds: after each, the model names gaps and searches again"),
    no_web: bool = typer.Option(False, "--no-web", help="Skip web search"),
    no_arxiv: bool = typer.Option(False, "--no-arxiv", help="Skip arXiv"),
    out: Path | None = typer.Option(None, "--out", help="Save the brief here (default digests/research/<date>-<slug>.md)"),
    no_save: bool = typer.Option(False, "--no-save", help="Print only; do not save a file"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Deep research: plan queries, search the web and arXiv, read sources, write a cited brief."""
    root = _bootstrap()
    from .config import load_rag_config
    from .watch.config import load_watch_config
    from .watch.research import deep_research
    from .watch.seen import SeenStore

    try:
        prof = resolve_profile(load_models(root), None, profile)
        if model:
            prof = replace(prof, model=model)
        provider = make_provider(prof)
        wcfg = load_watch_config(root)
    except ConfigError as e:
        _fail(str(e))
        return
    store = SeenStore(root / load_rag_config(root).data_dir / "agentkit.sqlite")
    log = RunLog(root, "research", prof.name)
    log.write("request", question=question, max_sources=max_sources, rounds=rounds, web=not no_web, arxiv=not no_arxiv)
    try:
        res = deep_research(
            question, provider, root=root, profile_text=load_memory_profile(root),
            max_sources=max_sources, use_web=not no_web, use_arxiv=not no_arxiv,
            cache=store, out=out, save=not no_save, on_progress=_progress_printer(quiet), rounds=rounds,
            prefer_domains=wcfg.prefer_domains, demote_domains=wcfg.demote_domains,
        )
    except Exception as e:  # noqa: BLE001
        log.write("error", error=f"{type(e).__name__}: {e}")
        _fail(f"{type(e).__name__}: {e}")
        return
    finally:
        store.close()
    log.write("done", queries=res.queries, sources=[s.url for s in res.sources], cited=res.cited, dropped=res.dropped,
              usage=res.usage.as_dict(), seconds=round(res.seconds, 1), path=str(res.path) if res.path else None)
    console.print()
    console.print(res.markdown(), markup=False, highlight=False)
    console.print(
        f"[dim]model={prof.model} sources={len(res.sources)} cited={len(res.cited)} dropped={res.dropped} "
        f"in={res.usage.input_tokens} out={res.usage.output_tokens} {res.seconds:.0f}s"
        + (f" saved={res.path.relative_to(root)}" if res.path else "") + f" log={log.path.relative_to(root)}[/dim]"
    )


# --------------------------------------------------------------------- firstlook


@app.command()
def firstlook(
    path: Path = typer.Argument(..., help="CSV, TSV, parquet, feather, JSON lines or Excel file"),
    target: str | None = typer.Option(None, "--target", "-t", help="Target column (inferred from names when omitted)"),
    out: Path | None = typer.Option(None, "--out", help="Output folder (default reports/firstlook/<name>/)"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Model profile for the observations section"),
    model: str | None = typer.Option(None, "--model"),
    no_narrative: bool = typer.Option(False, "--no-narrative", help="Skip the model step: profile, report and notebook only"),
    max_rows: int = typer.Option(200_000, "--max-rows", help="Profile the first N rows"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """First look at a dataset: profile, Markdown report, starter notebook, model-written observations."""
    root = _bootstrap()
    from .tasks.firstlook import run_firstlook

    provider = None
    prof_name = "none"
    if not no_narrative:
        try:
            prof = resolve_profile(load_models(root), None, profile)
            if model:
                prof = replace(prof, model=model)
            provider = make_provider(prof)
            prof_name = prof.name
        except ConfigError as e:
            _fail(str(e))
            return
    if not path.exists():
        _fail(f"no such file: {path}")
        return
    log = RunLog(root, "dataset-firstlook", prof_name)
    log.write("request", path=str(path), target=target, max_rows=max_rows)
    try:
        res = run_firstlook(
            path, root, target=target, out=out, provider=provider, memory_profile=load_memory_profile(root),
            max_rows=max_rows, on_progress=_progress_printer(quiet),
        )
    except Exception as e:  # noqa: BLE001
        log.write("error", error=f"{type(e).__name__}: {e}")
        _fail(f"{type(e).__name__}: {e}")
        return
    p = res.profile
    log.write(
        "done", rows=p.n_rows, cols=p.n_cols, target=p.target, leakage=[s.column for s in p.leakage],
        warnings=p.warnings, narrative_error=res.narrative_error, usage=res.usage.as_dict(), seconds=res.seconds,
        report=str(res.report_path),
    )
    console.print()
    console.print(res.report_path.read_text(), markup=False, highlight=False)
    rel = res.report_path.parent
    try:
        rel = rel.relative_to(root)
    except ValueError:
        pass
    console.print(
        f"[dim]{p.n_rows:,} rows × {p.n_cols} cols · target={p.target or 'none'} · leakage suspects={len(p.leakage)} · "
        f"{res.seconds}s · in={res.usage.input_tokens} out={res.usage.output_tokens} · "
        f"written to {rel}/ (report.md, starter.ipynb, profile.json) · log={log.path.relative_to(root)}[/dim]"
    )
    if res.narrative_error:
        err.print(f"[yellow]observations section failed: {res.narrative_error}[/yellow]")


# ------------------------------------------------------------------ paper notes


@app.command("paper-notes")
def paper_notes(
    source: str = typer.Argument(..., help="arXiv link or id, PDF or article URL, or a local .pdf/.md/.txt file"),
    tags: str = typer.Option("", "--tags", help="Extra comma-separated tags"),
    profile: str | None = typer.Option(None, "--profile", "-p"),
    model: str | None = typer.Option(None, "--model"),
    out: Path | None = typer.Option(None, "--out", help="Write the note here instead of notes/papers/<date>-<slug>.md"),
    no_index: bool = typer.Option(False, "--no-index", help="Do not add the note to the document index"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Turn a paper into a structured note (problem, method, data, results, limitations, relevance) and index it."""
    root = _bootstrap()
    from .config import load_rag_config
    from .tasks.papernotes import make_paper_note
    from .watch.seen import SeenStore

    try:
        prof = resolve_profile(load_models(root), None, profile)
        if model:
            prof = replace(prof, model=model)
        provider = make_provider(prof)
    except ConfigError as e:
        _fail(str(e))
        return
    store = SeenStore(root / load_rag_config(root).data_dir / "agentkit.sqlite")
    log = RunLog(root, "paper-notes", prof.name)
    log.write("request", source=source, tags=tags, index=not no_index)
    try:
        res = make_paper_note(
            source, root, provider, memory_profile=load_memory_profile(root),
            tags=[t.strip() for t in tags.split(",") if t.strip()], cache=store, index=not no_index, out=out,
            on_progress=_progress_printer(quiet),
        )
    except Exception as e:  # noqa: BLE001
        log.write("error", error=f"{type(e).__name__}: {e}")
        _fail(f"{type(e).__name__}: {e}")
        return
    finally:
        store.close()
    log.write(
        "done", path=str(res.path), title=res.meta.title, tags=res.fields.get("tags"), chars=res.text_chars, trimmed=res.trimmed,
        indexed=res.indexed.status if res.indexed else None, warnings=res.warnings, usage=res.usage.as_dict(), seconds=res.seconds,
    )
    console.print()
    console.print(res.path.read_text(), markup=False, highlight=False)
    idx = f"indexed ({res.indexed.n_chunks} chunks)" if res.indexed and res.indexed.status != "error" else "not indexed"
    console.print(
        f"[dim]model={prof.model} chars={res.text_chars:,}{' trimmed' if res.trimmed else ''} {idx} {res.seconds}s "
        f"in={res.usage.input_tokens} out={res.usage.output_tokens} saved={res.path.relative_to(root)} log={log.path.relative_to(root)}[/dim]"
    )
    for w in res.warnings:
        err.print(f"[yellow]{w}[/yellow]")


# --------------------------------------------------------------------- skills


@app.command()
def skills(name: str | None = typer.Argument(None, help="Skill to print; omit to list them")) -> None:
    """Reusable procedures under skills/ that agents load on demand (see skills/README.md)."""
    root = _bootstrap()
    from .skills import load_skills

    all_skills = load_skills(root)
    if name:
        s = next((s for s in all_skills if s.name == name), None)
        if s is None:
            _fail(f"unknown skill '{name}' (known: {', '.join(x.name for x in all_skills) or 'none'})")
            return
        console.print(f"[bold]{s.name}[/bold] — {s.description}\n[dim]agents: {', '.join(s.agents)} · {s.path.relative_to(root)}[/dim]\n")
        console.print(s.body, markup=False, highlight=False)
        return
    if not all_skills:
        console.print("no skills yet: add skills/<name>.md (format in skills/README.md)")
        return
    table = Table(title=f"Skills ({len(all_skills)})")
    for c in ("name", "agents", "description", "lines"):
        table.add_column(c)
    for s in all_skills:
        table.add_row(s.name, ", ".join(s.agents), s.description[:80], str(s.body.count(chr(10)) + 1))
    console.print(table)


# ------------------------------------------------------------------- episodes

episodes_app = typer.Typer(help="Episodic memory: what each agent did on earlier requests, recalled before new ones.", no_args_is_help=True)
app.add_typer(episodes_app, name="episodes")


@episodes_app.command("list")
def episodes_list(
    agent: str | None = typer.Option(None, "--agent", "-a"),
    limit: int = typer.Option(20, "--limit", "-n"),
) -> None:
    """Recent episodes, newest first."""
    root = _bootstrap()
    from .harness.context import open_episodes

    store = open_episodes(root, embed=False)
    eps = store.recent(limit, agent)
    if not eps:
        console.print("no episodes yet: they are recorded after finished chat turns; `agentkit episodes index` backfills from runs/")
        store.close()
        return
    table = Table(title=f"Episodes ({store.count(agent)} {'for ' + agent if agent else 'total'})")
    for c in ("id", "when", "agent", "rating", "steps", "tools", "request"):
        table.add_column(c)
    for e in eps:
        rating = {1: "[green]good[/green]", -1: "[red]bad[/red]"}.get(e.rating, "")
        table.add_row(e.id[:8], e.ts[:16], e.agent, rating, str(e.steps), ",".join(e.tool_names())[:40], e.request[:60])
    console.print(table)
    store.close()


@episodes_app.command("index")
def episodes_index(limit: int = typer.Option(2000, "--limit", help="Newest run logs to scan")) -> None:
    """Backfill episodes from runs/ (finished chat and API turns, passed eval cases)."""
    root = _bootstrap()
    from .harness.context import open_episodes
    from .harness.episodes import episode_from_log
    from .harness.runlog import list_runs

    store = open_episodes(root)
    added = present = 0
    for path in list_runs(root, limit):
        rel = str(path.relative_to(root))
        if store.by_run(rel):
            present += 1
            continue
        ep = episode_from_log(path, root)
        if ep is not None:
            store.add(ep)
            added += 1
    console.print(f"indexed {added} new episodes ({present} already present, {store.count()} total)")
    store.close()


@episodes_app.command("search")
def episodes_search(
    query: str = typer.Argument(..., help="A request, as you would type it to the agent"),
    agent: str = typer.Option("assistant", "--agent", "-a"),
    k: int = typer.Option(3, "-k"),
) -> None:
    """Show what would be recalled for a request."""
    root = _bootstrap()
    from .harness.context import open_episodes
    from .harness.episodes import render_episodes

    store = open_episodes(root)
    eps = store.recall(agent, query, k=k)
    console.print(render_episodes(eps) or f"nothing similar recorded for {agent}", markup=False, highlight=False)
    store.close()


@episodes_app.command("rate")
def episodes_rate(
    episode_id: str = typer.Argument(..., help="Episode id or its first characters (agentkit episodes list)"),
    verdict: str = typer.Argument(..., help="good | bad | clear"),
    note: str = typer.Option("", "--note"),
) -> None:
    """Prefer (good) or exclude (bad) an episode in recall."""
    root = _bootstrap()
    from .harness.context import open_episodes

    rating = {"good": 1, "bad": -1, "clear": 0}.get(verdict)
    if rating is None:
        _fail("verdict must be good, bad or clear")
        return
    store = open_episodes(root, embed=False)
    ep = store.rate(episode_id, rating, note)
    store.close()
    if ep is None:
        _fail(f"no single episode matches '{episode_id}'")
        return
    console.print(f"{ep.id[:8]} ({ep.agent}) → {verdict}: {ep.request[:70]}")


@episodes_app.command("clear")
def episodes_clear(
    agent: str | None = typer.Option(None, "--agent", "-a", help="Only this agent's episodes"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Forget recorded episodes."""
    root = _bootstrap()
    from .harness.context import open_episodes

    store = open_episodes(root, embed=False)
    n = store.count(agent)
    if not yes and not typer.confirm(f"Forget {n} episodes{' of ' + agent if agent else ''}?", default=False):
        store.close()
        return
    store.clear(agent)
    store.close()
    console.print(f"forgot {n} episodes")


notes_app = typer.Typer(help="Saved notes and paper notes under notes/.", no_args_is_help=True)
app.add_typer(notes_app, name="notes")


@notes_app.command("list")
def notes_list(
    limit: int = typer.Option(30, "--limit", "-n"),
    since: str | None = typer.Option(None, "--since", help="YYYY-MM-DD or YYYY-MM"),
    tag: str | None = typer.Option(None, "--tag"),
) -> None:
    """List notes, newest first."""
    root = _bootstrap()
    from .notes import list_notes

    infos = list_notes(root, since=since, tag=tag)[:limit]
    if not infos:
        console.print("no notes yet: agentkit paper-notes <arxiv link>")
        return
    table = Table(title=f"Notes ({len(infos)})")
    for col in ("date", "type", "title", "tags", "file"):
        table.add_column(col)
    for n in infos:
        table.add_row(n.date, n.kind, n.title[:70], ", ".join(n.tags), str(n.path.relative_to(root)))
    console.print(table)


@notes_app.command("index")
def notes_index(force: bool = typer.Option(False, "--force", help="Re-index unchanged notes too")) -> None:
    """Add every note under notes/ to the document index (doc-qa can then find them)."""
    root = _bootstrap()
    from .notes import index_paths, notes_dir

    folder = notes_dir(root)
    if not folder.exists():
        console.print("no notes folder yet")
        return
    results = index_paths(root, [folder], force=force)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        if r.status == "error":
            err.print(f"[red]{Path(r.path).name}: {r.error}[/red]")
    console.print(f"[dim]{counts or 'nothing to index'}[/dim]")


@app.command("remember")
def remember_cmd(fact: str = typer.Argument(..., help="One short, durable fact about you or your work")) -> None:
    """Append a fact to memory/profile.md, which every agent reads."""
    root = _bootstrap()
    from .tools.memory import remember_fact

    added, path, size = remember_fact(root, fact)
    console.print(f"{'remembered' if added else 'already there'} · {path.relative_to(root)} is {size:,} chars")


# --------------------------------------------------------------------- sandbox

sandbox_app = typer.Typer(help="The Python sandbox that run_python uses.", no_args_is_help=True)
app.add_typer(sandbox_app, name="sandbox")


@sandbox_app.command("info")
def sandbox_info_cmd() -> None:
    """Show the interpreter, workspace and importable packages."""
    root = _bootstrap()
    from .config import load_tools_config
    from .sandbox import Sandbox

    sb = Sandbox(root, load_tools_config(root).sandbox)
    for k, v in sb.describe(probe_packages=True).items():
        console.print(f"{k:>16}: {' '.join(v) if isinstance(v, list) else v}")


@sandbox_app.command("run")
def sandbox_run(
    code: str = typer.Argument(..., help="Python source, or - to read it from stdin"),
    timeout: int = typer.Option(60, "--timeout"),
) -> None:
    """Run a snippet in the sandbox exactly as the run_python tool would."""
    root = _bootstrap()
    from .config import load_tools_config
    from .sandbox import Sandbox, format_result

    src = sys.stdin.read() if code == "-" else code
    sb = Sandbox(root, load_tools_config(root).sandbox)
    console.print(format_result(sb.run(src, timeout=timeout), sb.cfg.max_output_chars), markup=False, highlight=False)


# ------------------------------------------------------------------------- mcp

mcp_app = typer.Typer(help="External tool servers (config/mcp.yaml).", no_args_is_help=True)
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("list")
def mcp_list(
    tools: bool = typer.Option(False, "--tools", help="Also list each server's tools"),
    server: str | None = typer.Option(None, "--server", "-s", help="Only this server"),
) -> None:
    """Connect to each enabled server and show what it offers."""
    root = _bootstrap()
    from .mcp import McpError, connect_server, load_mcp_config, select_tools

    try:
        cfg = load_mcp_config(root, only=[server] if server else None)
    except ConfigError as e:
        _fail(str(e))
        return
    if not cfg.servers:
        console.print("no MCP servers configured; see config/mcp.yaml")
        return
    for spec in cfg.servers.values():
        if not spec.enabled:
            console.print(f"[dim]{spec.name}: disabled[/dim]")
            continue
        started = time.monotonic()
        try:
            conn = connect_server(spec)
        except McpError as e:
            err.print(f"[red]{spec.name}[/red]: {e}")
            continue
        info = conn.client.server_info
        chosen = select_tools(spec, conn.tools)
        console.print(
            f"[green]{spec.name}[/green] ({spec.transport}): {info.get('name', '?')} {info.get('version', '')[:30]} · "
            f"{len(chosen)} of {len(conn.tools)} tools exposed · {time.monotonic() - started:.1f}s"
        )
        if tools:
            for t in chosen:
                ro = "read-only" if t.read_only else "asks first"
                first = (t.description or "").strip().splitlines()[0][:110] if t.description else ""
                console.print(f"  - {spec.name}_{t.name} ({ro}) {first}", markup=False, highlight=False)
        conn.close()


@mcp_app.command("call")
def mcp_call(
    server: str = typer.Argument(..., help="Server name from config/mcp.yaml"),
    tool: str = typer.Argument(..., help="Tool name as the server exposes it (without the server prefix)"),
    arguments: str = typer.Argument("{}", help="JSON object of arguments"),
) -> None:
    """Call one tool directly, for debugging a server."""
    root = _bootstrap()
    from .mcp import McpError, connect_server, load_mcp_config

    try:
        cfg = load_mcp_config(root, only=[server])
        spec = cfg.get(server)
        args = json.loads(arguments)
    except (ConfigError, json.JSONDecodeError) as e:
        _fail(str(e))
        return
    try:
        conn = connect_server(spec)
        text = conn.client.call_tool(tool, args)
    except McpError as e:
        _fail(str(e))
        return
    console.print(text, markup=False, highlight=False)
    conn.close()


if __name__ == "__main__":
    app()
