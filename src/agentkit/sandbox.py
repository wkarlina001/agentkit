"""Run model-written Python in a subprocess: own interpreter, own working folder, scrubbed
environment, timeout, and a list of the files it wrote.

This is isolation against accidents, not against a hostile model: the code runs as you.
That is why `run_python` asks for confirmation by default.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import SandboxConfig

DEFAULT_VENV = Path.home() / ".venvs" / "agentkit-sandbox"
# Environment variables handed to the child. Everything else (API keys, tokens) is dropped.
ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "USER", "SHELL", "TZ")
SKIP_DIRS = {".cells", ".ipynb_checkpoints", "__pycache__"}


@dataclass
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    seconds: float
    timed_out: bool = False
    new_files: list[str] = field(default_factory=list)  # relative to the workspace, written or modified
    script: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Sandbox:
    def __init__(self, root: Path, cfg: SandboxConfig | None = None):
        self.root = root
        self.cfg = cfg or SandboxConfig()
        self._cell = 0

    # -- paths ------------------------------------------------------------------

    @property
    def workspace(self) -> Path:
        path = Path(os.path.expanduser(self.cfg.workspace))
        if not path.is_absolute():
            path = self.root / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def python(self) -> str:
        """The interpreter: configured path, else the dedicated venv, else the current one."""
        if self.cfg.python:
            candidate = Path(os.path.expanduser(self.cfg.python))
            if candidate.exists():
                return str(candidate)
        venv_python = DEFAULT_VENV / "bin" / "python"
        if venv_python.exists():
            return str(venv_python)
        return sys.executable

    def is_dedicated(self) -> bool:
        return self.python() != sys.executable

    def describe(self, probe_packages: bool = False) -> dict[str, object]:
        info: dict[str, object] = {
            "python": self.python(),
            "dedicated_venv": self.is_dedicated(),
            "workspace": str(self.workspace),
            "timeout_seconds": self.cfg.timeout_seconds,
        }
        if probe_packages:
            code = (
                "import importlib.util as u\n"
                f"mods={self.cfg.packages!r}\n"
                "print(' '.join(m for m in mods if u.find_spec(m)))\n"
                "print('MISSING', ' '.join(m for m in mods if not u.find_spec(m)))"
            )
            res = self.run(code, timeout=30)
            lines = res.stdout.strip().splitlines() if res.ok else ["", "MISSING ?"]
            info["packages"] = lines[0].split() if lines else []
            info["missing"] = lines[-1].replace("MISSING", "").split() if len(lines) > 1 else []
        return info

    # -- execution --------------------------------------------------------------

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k in ENV_PASSTHROUGH}
        env.update(
            {
                # Bytecode caching stays on: pandas imports take 3 s uncached, under 1 s cached.
                "PYTHONUNBUFFERED": "1",
                "MPLBACKEND": "Agg",  # never pop a window
                "AGENTKIT_WORKSPACE": str(self.workspace),
            }
        )
        return env

    def _snapshot(self) -> dict[str, float]:
        snap: dict[str, float] = {}
        ws = self.workspace
        for p in ws.rglob("*"):
            if any(part in SKIP_DIRS or part.startswith(".") for part in p.relative_to(ws).parts):
                continue
            if p.is_file():
                try:
                    snap[str(p.relative_to(ws))] = p.stat().st_mtime
                except OSError:
                    continue
            if len(snap) > 5000:
                break
        return snap

    def run(self, code: str, *, timeout: float | None = None, cwd: Path | None = None) -> SandboxResult:
        """Write `code` to a cell file and run it with `python -I`."""
        ws = self.workspace
        cells = ws / ".cells"
        cells.mkdir(exist_ok=True)
        self._cell += 1
        script = cells / f"cell_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{self._cell:03d}.py"
        script.write_text(code, encoding="utf-8")
        before = self._snapshot()
        limit = timeout or self.cfg.timeout_seconds
        started = time.monotonic()
        timed_out = False
        proc = subprocess.Popen(  # noqa: S603 - running the model's code is the point; the user confirmed
            [self.python(), "-I", str(script)],
            cwd=str(cwd or ws),
            env=self._env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
        seconds = time.monotonic() - started
        after = self._snapshot()
        new_files = sorted(p for p, m in after.items() if p not in before or before[p] != m)
        return SandboxResult(
            exit_code=proc.returncode,
            stdout=out or "",
            stderr=err or "",
            seconds=round(seconds, 2),
            timed_out=timed_out,
            new_files=new_files,
            script=str(script),
        )

    def install(self, packages: list[str], timeout: float = 600) -> SandboxResult:
        """Install packages into the sandbox interpreter with uv when available, else pip."""
        python = self.python()
        uv = shutil.which("uv")
        cmd = [uv, "pip", "install", "--python", python, *packages] if uv else [python, "-m", "pip", "install", *packages]
        started = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603
            return SandboxResult(proc.returncode, proc.stdout, proc.stderr, round(time.monotonic() - started, 2))
        except subprocess.TimeoutExpired as e:
            return SandboxResult(None, e.stdout or "", e.stderr or "", round(time.monotonic() - started, 2), timed_out=True)


def clip(text: str, max_chars: int) -> str:
    """Keep the head and tail of long output, with a marker in between."""
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted:,} chars omitted ...]\n{text[-tail:]}"


def format_result(res: SandboxResult, max_chars: int = 8000) -> str:
    status = "timed out" if res.timed_out else f"exit code {res.exit_code}"
    parts = [f"{status} · {res.seconds} s"]
    body_budget = max(1000, max_chars - 400)
    out = res.stdout.strip()
    err = res.stderr.strip()
    if out:
        parts.append("--- stdout ---\n" + clip(out, body_budget * 2 // 3 if err else body_budget))
    if err:
        parts.append("--- stderr ---\n" + clip(err, body_budget // 3 if out else body_budget))
    if not out and not err:
        parts.append("(no output; print() what you want to see)")
    if res.new_files:
        shown = ", ".join(res.new_files[:20])
        more = f" and {len(res.new_files) - 20} more" if len(res.new_files) > 20 else ""
        parts.append(f"files written in the workspace: {shown}{more}")
    return "\n".join(parts)
