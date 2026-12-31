import json

import numpy as np
import pandas as pd
import pytest

from agentkit.llm.base import Capabilities, Message, Response, Usage
from agentkit.tasks.firstlook import (
    infer_target,
    load_frame,
    make_notebook,
    narrate,
    profile_dataset,
    render_report,
    run_firstlook,
)


@pytest.fixture
def csv_path(tmp_path):
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame(
        {
            "flight_id": [f"F{i:05d}" for i in range(n)],
            "origin": rng.choice(["EDDF", "LFPG", "EGLL"], n),
            "dep_time": pd.date_range("2024-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
            "load": rng.normal(10, 3, n).round(2),
            "unit": "ACC",
            "empty": [None] * n,
            "delay_min": np.clip(rng.normal(8, 10, n), 0, None).round(0),
            "amount_txt": [f"{v:,.1f}" for v in rng.normal(10_000, 500, n)],  # "10,234.5": text to pandas
        }
    )
    df.loc[:59, "load"] = np.nan
    df.loc[:9, "origin"] = "eddf"
    df["is_delayed"] = (df["delay_min"] > 15).astype(int)
    df["load_copy"] = df["load"] * 3 + 0.001
    df = pd.concat([df, df.head(12)], ignore_index=True)
    p = tmp_path / "flights.csv"
    df.to_csv(p, index=False, sep=";")
    return p


def test_load_frame_sniffs_separator(csv_path):
    df, fmt, total, opts = load_frame(csv_path, max_rows=100)
    assert fmt == "csv" and opts["sep"] == ";" and len(df) == 100 and total == 612
    assert "is_delayed" in df.columns


def test_profile_finds_planted_issues(csv_path):
    prof = profile_dataset(csv_path)
    by = {c.name: c for c in prof.columns}
    assert prof.n_rows == 612 and prof.duplicate_rows == 12
    assert prof.target == "is_delayed" and prof.target_summary["task"] == "classification"
    assert by["flight_id"].kind == "id"
    assert by["unit"].kind == "constant" and by["empty"].kind == "empty"
    assert by["dep_time"].kind == "datetime" and any("stored as text" in f for f in by["dep_time"].flags)
    assert by["amount_txt"].kind == "numeric" and "numbers stored as text" in by["amount_txt"].flags
    assert by["origin"].kind == "categorical" and any("case or whitespace" in f for f in by["origin"].flags)
    # 60 nulls in the first 600 rows, plus the 12 duplicated head rows that are also null: 72 / 612
    assert any("missing" in f for f in by["load"].flags) and by["load"].pct_null == pytest.approx(72 / 612 * 100, abs=0.01)
    leak_cols = [s.column for s in prof.leakage]
    assert "delay_min" in leak_cols  # every delay value maps to one target value
    assert ("load", "load_copy", pytest.approx(1.0, abs=0.01)) in [(a, b, r) for a, b, r in prof.correlated_pairs]
    assert any("duplicate rows" in w for w in prof.warnings) and any("constant or empty" in w for w in prof.warnings)


def test_explicit_and_inferred_target(csv_path):
    prof = profile_dataset(csv_path, target="delay_min")
    assert prof.target == "delay_min" and prof.target_summary["task"] == "regression"
    missing = profile_dataset(csv_path, target="nope")
    assert missing.target == "is_delayed" and any("not a column" in w for w in missing.warnings)
    assert infer_target(pd.DataFrame({"a": [1], "Churn": [0]})) == "Churn"
    assert infer_target(pd.DataFrame({"a": [1]})) is None


def test_report_and_notebook(csv_path):
    prof = profile_dataset(csv_path)
    md = render_report(prof, "**Observations**\n- fine")
    assert md.startswith("# First look: flights.csv") and "| `delay_min` |" in md
    assert "| Load with | `df = pd.read_csv(" in md and "sep=';'" in md
    assert "## Leakage suspects" in md and "**Observations**" in md and "agentkit firstlook" in md
    nb = make_notebook(prof)
    json.dumps(nb)  # serialisable
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 10
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "read_csv" in src and "sep=';'" in src and "target = 'is_delayed'" in src and "suspects = [" in src
    assert all(c["cell_type"] in ("code", "markdown") for c in nb["cells"])


class FakeProvider:
    name = "fake"
    model = "fake"
    capabilities = Capabilities()

    def __init__(self, text="<think>hmm</think>**Observations**\n- `load` has gaps\n\n**Next steps**\n- drop `unit`"):
        self.text = text
        self.calls = []

    def complete(self, *, system, messages, tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append((system, messages))
        return Response(self.text, [], Usage(input_tokens=50, output_tokens=20), "end_turn")


def test_narrate_strips_thinking_and_passes_profile(csv_path):
    prof = profile_dataset(csv_path)
    provider = FakeProvider()
    text, usage = narrate(render_report(prof), provider, memory_profile="works in ATM")
    assert text.startswith("**Observations**") and "<think>" not in text and usage.output_tokens == 20
    system, messages = provider.calls[0]
    assert "works in ATM" in system and "| `delay_min` |" in messages[0].content
    assert "## Observations and next steps" not in messages[0].content


def test_run_firstlook_writes_outputs(csv_path, tmp_path):
    stages = []
    res = run_firstlook(csv_path, tmp_path, provider=FakeProvider(), on_progress=lambda s, m: stages.append(s))
    assert res.report_path.exists() and res.notebook_path.exists() and res.profile_path.exists()
    assert res.report_path.parent == tmp_path / "reports" / "firstlook" / "flights"
    report = res.report_path.read_text()
    assert "`load` has gaps" in report and res.narrative_error == ""
    assert json.loads(res.profile_path.read_text())["target"] == "is_delayed"
    assert stages[:2] == ["profile", "profile"] and "narrate" in stages


def test_run_firstlook_survives_model_failure(csv_path, tmp_path):
    class Broken(FakeProvider):
        def complete(self, **kw):
            raise RuntimeError("server down")

    res = run_firstlook(csv_path, tmp_path, provider=Broken(), out=tmp_path / "o")
    assert "server down" in res.narrative_error and res.report_path.exists()
    assert "Model step failed" in res.report_path.read_text()


def test_parquet_and_unsupported(tmp_path):
    df = pd.DataFrame({"a": range(50), "b": ["x"] * 50})
    p = tmp_path / "d.parquet"
    df.to_parquet(p)
    frame, fmt, total, _ = load_frame(p, max_rows=10)
    assert fmt == "parquet" and len(frame) == 10 and total == 50
    with pytest.raises(ValueError, match="unsupported"):
        load_frame(tmp_path / "x.docx", 10)
