import os
from pathlib import Path

import pytest

from agentkit.config import FilesConfig, SandboxConfig, load_tools_config
from agentkit.sandbox import Sandbox, clip, format_result
from agentkit.tools import files as files_tools
from agentkit.tools.files import FilePolicy, list_dir, read_file, search_files, write_file

# ------------------------------------------------------------------------- sandbox


def test_sandbox_runs_code_in_workspace_with_scrubbed_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "x")
    sb = Sandbox(tmp_path, SandboxConfig(workspace="ws", python=""))
    res = sb.run("import os, sys\nprint(os.getcwd())\nprint(os.environ.get('SUPER_SECRET_TOKEN'))\nopen('out.txt','w').write('hi')\nprint(sys.flags.isolated)")
    assert res.ok and res.exit_code == 0
    lines = res.stdout.strip().splitlines()
    assert Path(lines[0]).resolve() == (tmp_path / "ws").resolve()
    assert lines[1] == "None"  # secrets do not reach the child
    assert lines[2] == "1"  # -I isolated mode
    assert res.new_files == ["out.txt"]
    assert Path(res.script).exists() and ".cells" in res.script


def test_sandbox_timeout_and_errors(tmp_path):
    sb = Sandbox(tmp_path, SandboxConfig(workspace="ws", timeout_seconds=1))
    res = sb.run("import time\ntime.sleep(5)")
    assert res.timed_out and not res.ok
    bad = sb.run("raise ValueError('boom')")
    assert bad.exit_code == 1 and "boom" in bad.stderr and "ValueError" in format_result(bad)


def test_sandbox_python_fallback_and_describe(tmp_path):
    sb = Sandbox(tmp_path, SandboxConfig(python="/nonexistent/python"))
    assert Path(sb.python()).exists()  # falls back to something runnable
    info = sb.describe()
    assert info["workspace"].endswith("workspace") and "python" in info


def test_clip_and_format_result():
    text = "a" * 1000
    out = clip(text, 100)
    assert "chars omitted" in out and len(out) < 200
    from agentkit.sandbox import SandboxResult

    res = SandboxResult(0, "hello", "", 0.1, new_files=["a.png", "b.csv"])
    formatted = format_result(res)
    assert formatted.startswith("exit code 0") and "hello" in formatted and "a.png, b.csv" in formatted
    empty = format_result(SandboxResult(0, "", "", 0.1))
    assert "no output" in empty


def test_tools_config_defaults_and_file(tmp_path):
    cfg = load_tools_config(tmp_path)
    assert cfg.sandbox.timeout_seconds == 60 and "." in cfg.files.roots
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "tools.yaml").write_text("sandbox:\n  timeout_seconds: 5\nfiles:\n  roots: ['.', '/tmp/x']\n")
    cfg = load_tools_config(tmp_path)
    assert cfg.sandbox.timeout_seconds == 5 and cfg.files.roots == [".", "/tmp/x"]


# --------------------------------------------------------------------------- files


@pytest.fixture
def sandboxed_root(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "data").mkdir()
    (root / "data" / "a.csv").write_text("x,y\n1,2\n3,4\n")
    (root / "notes.md").write_text("# Title\nhello world\nsecond line\n")
    (root / ".env").write_text("API_KEY=nope\n")
    (root / "blob.parquet").write_bytes(b"\x00\x01\x02binary")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    policy = FilePolicy.from_config(root, FilesConfig(roots=["."], max_chars=200))
    files_tools.use_policy(policy)
    yield root, outside
    files_tools.use_policy(None)


def test_policy_blocks_outside_and_denied(sandboxed_root):
    root, outside = sandboxed_root
    with pytest.raises(PermissionError, match="outside"):
        files_tools.policy().resolve(str(outside))
    with pytest.raises(PermissionError, match="deny"):
        files_tools.policy().resolve(".env")
    with pytest.raises(PermissionError, match="outside"):
        files_tools.policy().resolve("../outside.txt")
    assert files_tools.policy().resolve("data/a.csv") == (root / "data" / "a.csv").resolve()


def test_read_file_numbered_and_limits(sandboxed_root):
    root, _ = sandboxed_root
    out = read_file("notes.md")
    assert "lines 1-3 of 3" in out and "2  hello world" in out
    out2 = read_file("notes.md", start_line=2, max_lines=1)
    assert "lines 2-2 of 3" in out2 and "hello world" in out2 and "Title" not in out2
    assert "binary file" in read_file("blob.parquet")
    assert "No such file" in read_file("missing.txt")
    assert "folder" in read_file("data")
    big = root / "big.txt"
    big.write_text("\n".join(f"line {i} " + "x" * 50 for i in range(100)))
    limited = read_file("big.txt")
    assert "output limit reached" in limited


def test_list_and_search(sandboxed_root):
    root, _ = sandboxed_root
    listing = list_dir(".")
    assert "data/" in listing and "notes.md" in listing and ".env" not in listing
    csvs = list_dir(".", pattern="*.csv", recursive=True)
    assert "a.csv" in csvs
    hits = search_files("hello", ".")
    assert "notes.md:2: hello world" in hits
    assert "No matches" in search_files("zzz", ".")
    assert "Bad regex" in search_files("(", ".")


def test_write_file_creates_and_appends(sandboxed_root):
    root, _ = sandboxed_root
    msg = write_file("out/new.txt", "abc")
    assert msg.startswith("wrote") and (root / "out" / "new.txt").read_text() == "abc"
    write_file("out/new.txt", "def", append=True)
    assert (root / "out" / "new.txt").read_text() == "abcdef"
    assert write_file("out/new.txt", "x").startswith("overwrote")
    with pytest.raises(PermissionError, match="protected"):
        write_file(".git/config", "x")
    with pytest.raises(PermissionError):
        write_file(str(Path(os.sep) / "etc" / "agentkit_test"), "x")


def test_run_python_path_hint_points_at_project_file(tmp_path):
    from agentkit.tools.python_exec import path_hints

    root = tmp_path / "proj"
    (root / "evals" / "data").mkdir(parents=True)
    (root / "evals" / "data" / "flights.csv").write_text("a;b\n1;2\n")
    ws = root / "data" / "workspace"
    stderr = (
        "Traceback (most recent call last):\n  File \"cell.py\", line 3, in <module>\n"
        "FileNotFoundError: [Errno 2] No such file or directory: 'evals/data/flights.csv'\n"
    )
    hints = path_hints(stderr, ws, root)
    assert len(hints) == 1 and str(root / "evals" / "data" / "flights.csv") in hints[0] and str(ws) in hints[0]
    # an absolute or truly missing path gets no hint; duplicates collapse
    assert path_hints("No such file or directory: '/nope/x.csv'", ws, root) == []
    assert path_hints("No such file or directory: 'missing.csv'", ws, root) == []
    assert len(path_hints(stderr + stderr, ws, root)) == 1


def test_normalise_code_undoes_escaped_newlines():
    from agentkit.tools.python_exec import normalise_code

    broken = "import pandas as pd\\ndf = pd.read_csv('x.csv')\\nprint(df['a'].nunique())"
    fixed = normalise_code(broken)
    assert fixed == "import pandas as pd\ndf = pd.read_csv('x.csv')\nprint(df['a'].nunique())"
    # real newlines, a valid one-liner with '\n' in a string, and hopeless code are left alone
    assert normalise_code("a = 1\nprint(a)") == "a = 1\nprint(a)"
    assert normalise_code("print('a\\nb')") == "print('a\\nb')"
    assert normalise_code("def (:\\n  x") == "def (:\\n  x"


def test_csv_hint_detects_semicolon_files(tmp_path):
    from agentkit.tools.python_exec import csv_hints

    root = tmp_path
    (root / "evals" / "data").mkdir(parents=True)
    (root / "evals" / "data" / "flights.csv").write_text("flight_id;origin;dep_time;load\nF1;EDDF;2024-01-01;1.5\n")
    (root / "plain.csv").write_text("a,b,c\n1,2,3\n")
    code = "import pandas as pd\ndf = pd.read_csv('evals/data/flights.csv')\nprint(df['origin'])"
    hints = csv_hints(code, "KeyError: 'origin'", root)
    assert len(hints) == 1 and "sep=';'" in hints[0] and "flight_id;origin" in hints[0]
    # absolute path works too; an explicit sep, a comma file, or a different error give nothing
    assert csv_hints(f"pd.read_csv('{root / 'evals/data/flights.csv'}')", "KeyError: 'x'", root)
    assert csv_hints("pd.read_csv('evals/data/flights.csv', sep=';')", "KeyError: 'x'", root) == []
    assert csv_hints("pd.read_csv('plain.csv')", "KeyError: 'x'", root) == []
    assert csv_hints(code, "ZeroDivisionError", root) == []
