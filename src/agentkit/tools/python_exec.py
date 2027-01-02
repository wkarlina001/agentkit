"""Tools that run Python in the sandbox (see agentkit.sandbox)."""

from __future__ import annotations

import re
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field

from ..config import load_tools_config, project_root
from ..harness.registry import tool
from ..sandbox import Sandbox, format_result


@lru_cache(maxsize=1)
def get_sandbox() -> Sandbox:
    root = project_root()
    return Sandbox(root, load_tools_config(root).sandbox)


_MISSING_FILE_RE = re.compile(r"No such file or directory: ['\"]([^'\"]+)['\"]")
_READ_CSV_RE = re.compile(r"read_csv\(\s*[rRfFuUbB]?['\"]([^'\"]+)['\"]([^)]*)\)")


def normalise_code(code: str) -> str:
    """Undo the double escaping some model and tool-call stacks apply to multi-line strings.

    qwen3 through Ollama sometimes sends `import pandas as pd\\ndf = ...` with a literal backslash-n
    instead of a newline. Python then fails on the first line and a small model repeats the same
    call. When the code has no real newline, does not compile, and compiles once the escapes are
    turned into newlines, run the fixed version.
    """
    if "\n" in code or "\\n" not in code:
        return code
    try:
        compile(code, "<cell>", "exec")
        return code  # a genuine one-liner with '\n' inside a string
    except SyntaxError:
        pass
    fixed = code.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    try:
        compile(fixed, "<cell>", "exec")
    except SyntaxError:
        return code
    return fixed


def csv_hints(code: str, stderr: str, root: Path) -> list[str]:
    """After a KeyError on a DataFrame loaded with read_csv and no separator, check the file's
    first line: European CSVs use ';' or tabs, and pandas then yields one wide column."""
    if "KeyError" not in stderr and "not in index" not in stderr and "Usecols" not in stderr:
        return []
    for m in _READ_CSV_RE.finditer(code):
        path, rest = m.group(1), m.group(2)
        if "sep=" in rest or "delimiter=" in rest:
            continue
        p = Path(path).expanduser()
        for candidate in [p] if p.is_absolute() else [root / p, Path.home() / p]:
            if not candidate.is_file():
                continue
            try:
                with candidate.open(encoding="utf-8", errors="replace") as fh:
                    head = fh.readline().rstrip("\r\n")
            except OSError:
                continue
            commas = head.count(",")
            for sep, shown in ((";", "';'"), ("\t", "'\\t'"), ("|", "'|'")):
                if head.count(sep) >= 2 and head.count(sep) > commas:
                    return [f"hint: {candidate.name} separates columns with {shown}, not ','. Use pd.read_csv(path, sep={shown}). First line: {head[:160]}"]
    return []


def path_hints(stderr: str, workspace: Path, root: Path) -> list[str]:
    """When code failed on a relative path that exists under the project root (or home), say so.

    The sandbox runs in the workspace folder, so a path the user typed relative to the project
    ('evals/data/flights.csv') does not resolve there. Small models loop on this; one line fixes it.
    """
    hints: list[str] = []
    for m in _MISSING_FILE_RE.finditer(stderr):
        rel = Path(m.group(1)).expanduser()
        if rel.is_absolute():
            continue
        for candidate in (root / rel, Path.home() / rel):
            if candidate.exists():
                hints.append(f"hint: '{m.group(1)}' is not in the working directory ({workspace}); it exists at {candidate}. Use that absolute path.")
                break
    return list(dict.fromkeys(hints))


@tool(requires_confirmation=True, untrusted=True)
def run_python(
    code: Annotated[
        str,
        Field(
            description="Python source to run. print() what you want to see; keep output small. "
            "The working directory is the workspace folder, not the project: open other files by absolute path "
            "(profile_dataset and list_dir print them). Files you save land in the workspace."
        ),
    ],
    timeout_seconds: Annotated[int, Field(description="Kill the run after this many seconds", ge=1, le=900)] = 60,
) -> str:
    """Run Python code in the sandbox interpreter (pandas and pyarrow available) and return stdout, stderr, the exit code and any files written."""
    sb = get_sandbox()
    code = normalise_code(code)
    res = sb.run(code, timeout=timeout_seconds)
    out = format_result(res, sb.cfg.max_output_chars)
    hints: list[str] = []
    if not res.ok:
        root = project_root()
        hints = path_hints(res.stderr, sb.workspace, root) + csv_hints(code, res.stderr, root)
    return out + ("\n" + "\n".join(hints) if hints else "")


@tool(requires_confirmation=True)
def pip_install(
    packages: Annotated[str, Field(description="Space-separated package names, e.g. 'scikit-learn seaborn'")],
) -> str:
    """Install Python packages into the sandbox interpreter so run_python can import them."""
    names = [p for p in shlex.split(packages) if p and not p.startswith("-")]
    if not names:
        return "No package names given."
    sb = get_sandbox()
    res = sb.install(names)
    tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-5:]
    status = "installed" if res.ok else "failed"
    return f"{status} {' '.join(names)} into {sb.python()} ({res.seconds} s)\n" + "\n".join(tail)


@tool(read_only=True)
def sandbox_info() -> str:
    """Describe the Python sandbox: interpreter, working folder and which data packages are importable."""
    info = get_sandbox().describe(probe_packages=True)
    lines = [
        f"interpreter: {info['python']} ({'dedicated venv' if info['dedicated_venv'] else 'project venv'})",
        f"workspace (cwd for run_python): {info['workspace']}",
        f"timeout: {info['timeout_seconds']} s by default",
        f"packages available: {' '.join(info.get('packages') or []) or 'none of the expected ones'}",
    ]
    if info.get("missing"):
        lines.append(f"missing: {' '.join(info['missing'])} (pip_install can add them)")
    return "\n".join(lines)
