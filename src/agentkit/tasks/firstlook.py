"""Dataset first look: a deterministic pandas profile, a Markdown report, a starter notebook,
and an optional model-written "observations and next steps" section.

The numbers come from code, never from the model; the model only interprets them.
"""

from __future__ import annotations

import csv
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..llm.base import Message, Provider, Usage
from ..watch.digest import slugify

SUPPORTED = {".csv", ".tsv", ".txt", ".parquet", ".pq", ".feather", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls"}
TARGET_HINTS = {"target", "label", "outcome", "class", "churn", "default", "fraud", "y", "is_delayed", "delayed"}
LEAK_NAME_HINTS = ("target", "label", "outcome", "result", "actual", "pred", "score", "leak", "final")
DATE_NAME_HINTS = ("date", "time", "_at", "_ts", "timestamp", "day", "month", "year")
ID_NAME_HINTS = ("id", "uuid", "guid", "key", "code", "number", "no", "ref", "callsign", "icao24")


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    kind: str  # numeric | boolean | datetime | categorical | text | id | constant | empty
    n_null: int
    pct_null: float
    n_unique: int
    pct_unique: float
    stats: dict[str, Any] = field(default_factory=dict)
    top: list[tuple[str, int]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def summary(self) -> str:
        s = self.stats
        if self.kind == "numeric":
            return f"min {_fmt(s.get('min'))} · median {_fmt(s.get('median'))} · mean {_fmt(s.get('mean'))} · max {_fmt(s.get('max'))}"
        if self.kind == "datetime":
            return f"{s.get('min', '?')} → {s.get('max', '?')} ({s.get('span_days', '?')} days)"
        if self.kind == "boolean":
            return f"true {s.get('pct_true', 0):.0f}%"
        if self.kind in ("categorical", "constant"):
            total = max(1, sum(c for _, c in self.top))
            return "top: " + ", ".join(f"{v} ({c / total * 100:.0f}%)" for v, c in self.top[:3])
        if self.kind == "text":
            return f"avg {s.get('mean_len', 0):.0f} chars, max {s.get('max_len', 0)}"
        if self.kind == "id":
            return "all values unique"
        return ""


@dataclass
class LeakageSuspect:
    column: str
    reason: str
    strength: float


@dataclass
class DatasetProfile:
    path: str
    format: str
    n_rows: int
    total_rows: int | None
    n_cols: int
    memory_mb: float
    sampled: bool
    duplicate_rows: int
    columns: list[ColumnProfile]
    target: str | None
    target_summary: dict[str, Any]
    leakage: list[LeakageSuspect]
    correlated_pairs: list[tuple[str, str, float]]
    warnings: list[str]
    read_options: dict[str, Any]
    created: str
    seconds: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=2, ensure_ascii=False)

    def by_kind(self, *kinds: str) -> list[str]:
        return [c.name for c in self.columns if c.kind in kinds]


# -------------------------------------------------------------------------------- loading


def sniff_sep(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace") as f:
        head = f.read(65536)
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _encoding(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(65536)
    try:
        head.decode("utf-8")
        return "utf-8-sig" if head.startswith(b"\xef\xbb\xbf") else "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def _count_rows(path: Path) -> int:
    n = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return max(0, n - 1)


def load_frame(path: Path, max_rows: int | None = 200_000) -> tuple[pd.DataFrame, str, int | None, dict[str, Any]]:
    """Read a dataset (sampling the first `max_rows`). Returns frame, format, total rows, read options."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix or '(none)'}; supported: {', '.join(sorted(SUPPORTED))}")
    if suffix in {".csv", ".tsv", ".txt"}:
        enc = _encoding(path)
        sep = "\t" if suffix == ".tsv" else sniff_sep(path, enc)
        df = pd.read_csv(path, sep=sep, nrows=max_rows, encoding=enc, low_memory=False)
        total = _count_rows(path) if max_rows and len(df) >= max_rows else len(df)
        return df, "csv", total, {"sep": sep, "encoding": enc}
    if suffix in {".parquet", ".pq"}:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        total = pf.metadata.num_rows
        if max_rows and total > max_rows:
            batches = []
            got = 0
            for batch in pf.iter_batches(batch_size=min(max_rows, 65536)):
                batches.append(batch.to_pandas())
                got += batch.num_rows
                if got >= max_rows:
                    break
            df = pd.concat(batches, ignore_index=True).head(max_rows)
        else:
            df = pf.read().to_pandas()
        return df, "parquet", total, {}
    if suffix == ".feather":
        df = pd.read_feather(path)
        total = len(df)
        if max_rows:
            df = df.head(max_rows)
        return df, "feather", total, {}
    if suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True, nrows=max_rows)
        total = _count_rows(path) + 1 if max_rows and len(df) >= max_rows else len(df)
        return df, "jsonl", total, {"lines": True}
    if suffix == ".json":
        df = pd.read_json(path)
        total = len(df)
        if max_rows:
            df = df.head(max_rows)
        return df, "json", total, {}
    try:
        df = pd.read_excel(path, nrows=max_rows)
    except ImportError as e:
        raise ValueError("reading Excel needs openpyxl: uv add openpyxl") from e
    return df, "excel", len(df), {}


# ------------------------------------------------------------------------------ profiling


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.3e}"
    return str(v)[:40]


def _looks_like_id(name: str) -> bool:
    n = name.lower()
    return n in ID_NAME_HINTS or any(n.endswith(("_" + h, h)) for h in ("id", "uuid", "guid", "key", "_no", "_ref"))


def _parse_datetime(non_null: pd.Series) -> pd.Series | None:
    sample = non_null.astype(str).head(2000)
    try:
        with pd.option_context("mode.chained_assignment", None):
            parsed = pd.to_datetime(sample, errors="coerce", utc=False)
    except (ValueError, TypeError):
        return None
    if parsed.notna().mean() < 0.9:
        return None
    try:
        return pd.to_datetime(non_null.astype(str), errors="coerce")
    except (ValueError, TypeError):
        return None


def profile_column(s: pd.Series, n_rows: int) -> ColumnProfile:
    name = str(s.name)
    n_null = int(s.isna().sum())
    non_null = s.dropna()
    n_valid = len(non_null)
    try:
        n_unique = int(non_null.nunique())
    except TypeError:  # lists, dicts
        non_null = non_null.astype(str)
        n_unique = int(non_null.nunique())
    pct_null = n_null / n_rows * 100 if n_rows else 0.0
    pct_unique = n_unique / n_valid * 100 if n_valid else 0.0
    flags: list[str] = []
    stats: dict[str, Any] = {}
    top: list[tuple[str, int]] = []

    def top_values(series: pd.Series, k: int = 10) -> list[tuple[str, int]]:
        vc = series.astype(str).value_counts().head(k)
        return [(str(v)[:60], int(c)) for v, c in vc.items()]

    if n_valid == 0:
        kind = "empty"
        flags.append("empty")
    elif n_unique <= 1:
        kind = "constant"
        top = top_values(non_null, 1)
        flags.append("constant")
    elif pd.api.types.is_bool_dtype(s):
        kind = "boolean"
        stats["pct_true"] = float(non_null.astype(bool).mean() * 100)
    elif pd.api.types.is_datetime64_any_dtype(s):
        kind = "datetime"
        stats.update(_datetime_stats(non_null))
    elif pd.api.types.is_numeric_dtype(s):
        is_int = pd.api.types.is_integer_dtype(s)
        nearly_unique = n_valid > 20 and n_unique >= 0.98 * n_valid
        if nearly_unique and (_looks_like_id(name) or (is_int and n_unique == n_valid)):
            kind = "id"
            flags.append("id-like (unique per row)" if n_unique == n_valid else "id-like (nearly unique)")
        else:
            kind = "numeric"
            stats.update(_numeric_stats(non_null))
            if abs(stats.get("skew") or 0) > 3:
                flags.append("heavily skewed")
            if stats.get("pct_outliers", 0) > 1:
                flags.append(f"{stats['pct_outliers']:.1f}% outliers (IQR rule)")
            if stats.get("pct_zero", 0) > 50:
                flags.append(f"{stats['pct_zero']:.0f}% zeros")
            if n_unique <= 10 and n_valid > 100:
                flags.append(f"only {n_unique} distinct values; maybe categorical")
    else:
        as_str = non_null.astype(str)
        parsed = _parse_datetime(non_null) if any(h in name.lower() for h in DATE_NAME_HINTS) or _mostly_dateish(as_str) else None
        numeric_share = pd.to_numeric(as_str.str.replace(",", "", regex=False), errors="coerce").notna().mean()
        if parsed is not None:
            kind = "datetime"
            stats.update(_datetime_stats(parsed.dropna()))
            flags.append("dates stored as text; parse with pd.to_datetime")
        elif numeric_share >= 0.9 and n_unique > 10:
            kind = "numeric"
            nums = pd.to_numeric(as_str.str.replace(",", "", regex=False), errors="coerce").dropna()
            stats.update(_numeric_stats(nums))
            flags.append("numbers stored as text")
        elif n_valid > 20 and (n_unique == n_valid or (n_unique >= 0.98 * n_valid and _looks_like_id(name))):
            kind = "id"
            stats["mean_len"] = float(as_str.str.len().mean())
            flags.append("id-like (unique per row)" if n_unique == n_valid else "id-like (nearly unique)")
        elif n_unique <= 50 or pct_unique < 50:
            kind = "categorical"
            top = top_values(as_str)
            normalised = as_str.str.strip().str.lower().nunique()
            if normalised < n_unique:
                flags.append("case or whitespace variants of the same value")
            if n_unique > 100:
                flags.append(f"high cardinality ({n_unique:,} values)")
        else:
            kind = "text"
            lens = as_str.str.len()
            stats.update({"mean_len": float(lens.mean()), "max_len": int(lens.max())})
            top = top_values(as_str, 3)
        if kind in ("categorical", "text") and n_valid > 0:
            mixed = pd.to_numeric(as_str, errors="coerce").notna().mean()
            if 0.05 < mixed < 0.9:
                flags.append("mixed numbers and text")

    if 5 <= pct_null <= 50:
        flags.append(f"{pct_null:.0f}% missing")
    elif pct_null > 50:
        flags.append(f"mostly missing ({pct_null:.0f}%)")

    return ColumnProfile(
        name=name,
        dtype=str(s.dtype),
        kind=kind,
        n_null=n_null,
        pct_null=round(pct_null, 2),
        n_unique=n_unique,
        pct_unique=round(pct_unique, 2),
        stats={k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
        top=top,
        flags=flags,
    )


def _mostly_dateish(as_str: pd.Series) -> bool:
    sample = as_str.head(200)
    return bool(sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9)


def _numeric_stats(x: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(x, errors="coerce").dropna().astype(float)
    if x.empty:
        return {}
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    outliers = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean() * 100 if iqr > 0 else 0.0
    return {
        "min": float(x.min()),
        "q25": float(q1),
        "median": float(med),
        "mean": float(x.mean()),
        "q75": float(q3),
        "max": float(x.max()),
        "std": float(x.std()) if len(x) > 1 else 0.0,
        "skew": float(x.skew()) if len(x) > 2 else 0.0,
        "pct_zero": float((x == 0).mean() * 100),
        "pct_negative": float((x < 0).mean() * 100),
        "pct_outliers": float(outliers),
    }


def _datetime_stats(d: pd.Series) -> dict[str, Any]:
    d = pd.to_datetime(d, errors="coerce").dropna()
    if d.empty:
        return {}
    lo, hi = d.min(), d.max()
    return {"min": str(lo)[:19], "max": str(hi)[:19], "span_days": int((hi - lo).days)}


def infer_target(df: pd.DataFrame) -> str | None:
    lowered = {c.lower(): c for c in map(str, df.columns)}
    for hint in TARGET_HINTS:
        if hint in lowered:
            return lowered[hint]
    for low, orig in lowered.items():
        if low.endswith(("_target", "_label", "_flag")):
            return orig
    return None


def _target_summary(df: pd.DataFrame, target: str, prof: ColumnProfile) -> dict[str, Any]:
    y = df[target].dropna()
    out: dict[str, Any] = {"kind": prof.kind, "n_unique": prof.n_unique, "pct_null": prof.pct_null}
    if prof.kind in ("categorical", "boolean", "constant") or prof.n_unique <= 20:
        vc = y.astype(str).value_counts(normalize=True).head(10)
        out["distribution"] = {str(k): round(float(v) * 100, 2) for k, v in vc.items()}
        if len(vc) >= 2 and vc.iloc[0] > 0.9:
            out["imbalanced"] = True
        out["task"] = "classification"
    else:
        out["task"] = "regression"
        out["stats"] = prof.stats
    return out


def leakage_suspects(df: pd.DataFrame, target: str, cols: dict[str, ColumnProfile]) -> list[LeakageSuspect]:
    out: list[LeakageSuspect] = []
    y = df[target]
    y_num = pd.to_numeric(y, errors="coerce") if cols[target].kind in ("numeric", "boolean") else None
    if y_num is None and cols[target].kind in ("categorical", "constant") and cols[target].n_unique <= 20:
        y_codes = y.astype("category").cat.codes.where(y.notna())
    else:
        y_codes = None
    n = len(df)
    for name, prof in cols.items():
        if name == target or prof.kind in ("constant", "empty", "id", "text"):
            continue
        s = df[name]
        reasons: list[tuple[str, float]] = []
        low = name.lower()
        if any(h in low for h in LEAK_NAME_HINTS):
            reasons.append(("name suggests an outcome-derived column", 0.5))
        if prof.kind == "numeric" and (y_num is not None or y_codes is not None):
            ref = y_num if y_num is not None else y_codes
            x = pd.to_numeric(s, errors="coerce")
            mask = x.notna() & ref.notna()
            if mask.sum() > 10 and x[mask].std() > 0 and ref[mask].std() > 0:
                r = float(np.corrcoef(x[mask].astype(float), ref[mask].astype(float))[0, 1])
                if abs(r) >= 0.95:
                    reasons.append((f"|corr| = {abs(r):.2f} with the target", min(1.0, abs(r))))
        if prof.kind in ("categorical", "boolean", "numeric") and prof.n_unique < 0.5 * n and prof.n_unique >= 2:
            try:
                per_group = df.loc[s.notna() & y.notna()].groupby(s.astype(str), observed=True)[target].nunique()
                if len(per_group) >= 2 and int(per_group.max()) == 1 and cols[target].n_unique >= 2:
                    reasons.append(("every value maps to exactly one target value", 0.9))
            except (TypeError, ValueError):
                pass
        if reasons:
            reason, strength = max(reasons, key=lambda r: r[1])
            if len(reasons) > 1:
                reason += "; " + "; ".join(r for r, _ in reasons if r != reason)
            out.append(LeakageSuspect(column=name, reason=reason, strength=round(strength, 2)))
    out.sort(key=lambda x: -x.strength)
    return out[:10]


def correlated_pairs(df: pd.DataFrame, numeric_cols: list[str], threshold: float = 0.9) -> list[tuple[str, str, float]]:
    cols = numeric_cols[:60]
    if len(cols) < 2:
        return []
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    corr = num.corr().abs()
    pairs: list[tuple[str, str, float]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = corr.at[a, b]
            if pd.notna(r) and r >= threshold:
                pairs.append((a, b, round(float(r), 3)))
    pairs.sort(key=lambda p: -p[2])
    return pairs[:15]


def profile_dataset(path: str | Path, target: str | None = None, max_rows: int | None = 200_000) -> DatasetProfile:
    started = time.monotonic()
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(p)
    df, fmt, total, opts = load_frame(p, max_rows)
    df.columns = [str(c) for c in df.columns]
    n_rows = len(df)
    warnings: list[str] = []
    if n_rows == 0:
        raise ValueError("the file has no rows")
    cols = {c: profile_column(df[c], n_rows) for c in df.columns}
    if target and target not in cols:
        warnings.append(f"target '{target}' is not a column; inferred instead")
        target = None
    target = target or infer_target(df)
    try:
        duplicates = int(df.duplicated().sum())
    except TypeError:
        duplicates = int(df.astype(str).duplicated().sum())
    if duplicates:
        warnings.append(f"{duplicates:,} duplicate rows ({duplicates / n_rows * 100:.1f}%)")
    unnamed = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed:
        warnings.append(f"{len(unnamed)} unnamed column(s), probably a saved index: {', '.join(unnamed[:3])}")
    if total and total > n_rows:
        warnings.append(f"profiled the first {n_rows:,} of {total:,} rows; distributions may differ in the rest")
    constant = [c.name for c in cols.values() if c.kind in ("constant", "empty")]
    if constant:
        warnings.append(f"{len(constant)} constant or empty column(s): {', '.join(constant[:5])}")
    numeric_cols = [c.name for c in cols.values() if c.kind == "numeric" and c.name != target]
    pairs = correlated_pairs(df, numeric_cols)
    leakage = leakage_suspects(df, target, cols) if target else []
    tsum = _target_summary(df, target, cols[target]) if target else {}
    return DatasetProfile(
        path=str(p),
        format=fmt,
        n_rows=n_rows,
        total_rows=total,
        n_cols=len(df.columns),
        memory_mb=round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        sampled=bool(total and total > n_rows),
        duplicate_rows=duplicates,
        columns=list(cols.values()),
        target=target,
        target_summary=tsum,
        leakage=leakage,
        correlated_pairs=pairs,
        warnings=warnings,
        read_options=opts,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        seconds=round(time.monotonic() - started, 2),
    )


# --------------------------------------------------------------------------------- report


def render_report(prof: DatasetProfile, narrative: str = "", *, repro: bool = True) -> str:
    name = Path(prof.path).name
    rows_txt = f"{prof.n_rows:,}" + (f" of {prof.total_rows:,} (sampled)" if prof.sampled else "")
    lines = [
        f"# First look: {name}",
        "",
        f"_{prof.created[:10]} · `{prof.path}` · {prof.format}_",
        "",
        "## Overview",
        "",
        "| | |",
        "|---|---|",
        f"| Rows | {rows_txt} |",
        f"| Columns | {prof.n_cols} |",
        f"| Memory (profiled rows) | {prof.memory_mb} MB |",
        f"| Duplicate rows | {prof.duplicate_rows:,} |",
        f"| Likely target | {('`' + prof.target + '`') if prof.target else 'none detected (pass --target)'} |",
        f"| Load with | `{_load_snippet(prof)}` |",
        "",
    ]
    kinds = {}
    for c in prof.columns:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    lines.append("Column kinds: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
    lines.append("")
    if prof.warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in prof.warnings] + [""]
    lines += ["## Columns", "", "| column | kind | dtype | missing | unique | summary | flags |", "|---|---|---|---:|---:|---|---|"]
    for c in prof.columns:
        flags = "; ".join(f for f in c.flags if not f.startswith(("id-like", "constant", "empty")) or c.kind not in ("id", "constant", "empty"))
        lines.append(
            f"| `{c.name}` | {c.kind} | {c.dtype} | {c.pct_null:.1f}% | {c.n_unique:,} | {c.summary()} | {flags} |"
        )
    lines.append("")
    if prof.target:
        ts = prof.target_summary
        lines += ["## Target", "", f"`{prof.target}`: {ts.get('task', '?')} ({ts.get('kind')}, {ts.get('n_unique')} distinct, {ts.get('pct_null', 0)}% missing)"]
        if ts.get("distribution"):
            lines.append("")
            lines.append("| value | share |")
            lines.append("|---|---:|")
            lines += [f"| {k} | {v:.1f}% |" for k, v in ts["distribution"].items()]
            if ts.get("imbalanced"):
                lines.append("")
                lines.append("The majority class exceeds 90%: use stratified splits and look beyond accuracy.")
        lines.append("")
        lines += ["## Leakage suspects", ""]
        if prof.leakage:
            lines += [f"- `{s.column}` ({s.strength:.2f}): {s.reason}" for s in prof.leakage]
        else:
            lines.append("- none found by the automatic checks (correlation, one-to-one mapping, name hints)")
        lines.append("")
    if prof.correlated_pairs:
        lines += ["## Highly correlated numeric pairs (|r| ≥ 0.9)", ""]
        lines += [f"- `{a}` ~ `{b}`: {r:.3f}" for a, b, r in prof.correlated_pairs]
        lines.append("")
    lines += ["## Observations and next steps", ""]
    lines.append(narrative.strip() if narrative.strip() else "_Run with a model profile to fill this section, or write it yourself._")
    lines.append("")
    if repro:
        lines += [
            "## Reproduce",
            "",
            "```",
            f"agentkit firstlook {prof.path}" + (f" --target {prof.target}" if prof.target else ""),
            "```",
            "",
            "The starter notebook next to this report loads the data the same way and plots the basics.",
            "",
        ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------- notebook


def _cell(kind: str, source: str) -> dict[str, Any]:
    cell: dict[str, Any] = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _load_snippet(prof: DatasetProfile) -> str:
    p = prof.path
    o = prof.read_options
    if prof.format == "csv":
        return f"df = pd.read_csv(r\"{p}\", sep={o.get('sep', ',')!r}, encoding={o.get('encoding', 'utf-8')!r}, low_memory=False)"
    if prof.format == "parquet":
        return f'df = pd.read_parquet(r"{p}")'
    if prof.format == "feather":
        return f'df = pd.read_feather(r"{p}")'
    if prof.format == "jsonl":
        return f'df = pd.read_json(r"{p}", lines=True)'
    if prof.format == "json":
        return f'df = pd.read_json(r"{p}")'
    return f'df = pd.read_excel(r"{p}")'


def make_notebook(prof: DatasetProfile) -> dict[str, Any]:
    name = Path(prof.path).name
    numeric = prof.by_kind("numeric")
    categorical = prof.by_kind("categorical", "boolean")
    datetimes = [c for c in prof.columns if c.kind == "datetime"]
    text_dates = [c.name for c in datetimes if any(f.startswith("dates stored as text") for f in c.flags)]
    cells = [
        _cell("markdown", f"# First look: {name}\n\nGenerated {prof.created[:10]} by `agentkit firstlook`. Edit freely: this is a starting point, not a report."),
        _cell(
            "code",
            "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n\npd.set_option('display.max_columns', 100)\npd.set_option('display.width', 160)\n\n"
            + _load_snippet(prof)
            + (("\nfor col in " + repr(text_dates) + ":\n    df[col] = pd.to_datetime(df[col], errors='coerce')") if text_dates else "")
            + "\nprint(df.shape)\ndf.head()",
        ),
        _cell("markdown", "## Schema and missing values"),
        _cell("code", "df.info(memory_usage='deep')"),
        _cell(
            "code",
            "missing = df.isna().mean().sort_values(ascending=False)\nmissing = missing[missing > 0]\nif len(missing):\n    missing.head(30).plot.barh(figsize=(8, max(3, 0.3 * min(30, len(missing)))), title='Share missing')\n    plt.gca().invert_yaxis()\nelse:\n    print('no missing values')",
        ),
        _cell("markdown", "## Distributions"),
        _cell("code", "df.describe(include='all').T"),
    ]
    if numeric:
        cells.append(_cell("code", f"numeric_cols = {numeric[:30]!r}\ndf[numeric_cols].hist(figsize=(16, 3 * ((len(numeric_cols) + 3) // 4)), bins=30, layout=((len(numeric_cols) + 3) // 4, 4))\nplt.tight_layout()"))
    if categorical:
        cells.append(_cell("code", f"categorical_cols = {categorical[:12]!r}\nfor col in categorical_cols:\n    print(f'--- {{col}} ---')\n    print(df[col].value_counts(dropna=False).head(10))\n    print()"))
    if datetimes:
        first = datetimes[0].name
        cells.append(_cell("code", f"date_col = {first!r}\nprint(df[date_col].min(), '→', df[date_col].max())\ndf[date_col].dt.to_period('M').value_counts().sort_index().plot(kind='bar', figsize=(14, 3), title=f'Rows per month ({{date_col}})')"))
    if len(numeric) >= 2:
        cells.append(_cell("code", "corr = df[numeric_cols].corr(numeric_only=True)\nfig, ax = plt.subplots(figsize=(min(14, 0.5 * len(corr) + 3), min(12, 0.5 * len(corr) + 2)))\nim = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)\nax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)\nax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)\nplt.colorbar(im); plt.title('Correlation'); plt.tight_layout()"))
    if prof.target:
        cells.append(_cell("markdown", f"## Target: `{prof.target}`"))
        cells.append(_cell("code", f"target = {prof.target!r}\nprint(df[target].value_counts(dropna=False, normalize=True).head(20) if df[target].nunique() <= 20 else df[target].describe())"))
        suspects = [s.column for s in prof.leakage]
        cells.append(
            _cell(
                "code",
                f"# Leakage check: columns the profile flagged. A feature that is (almost) a function of the target\n# is usually recorded after the outcome and must not be used for prediction.\nsuspects = {suspects!r}\nfor col in suspects:\n    sub = df[[col, target]].dropna()\n    if pd.api.types.is_numeric_dtype(sub[col]) and pd.api.types.is_numeric_dtype(sub[target]):\n        print(f'{{col}}: corr with target = {{sub[col].corr(sub[target]):.3f}}')\n    else:\n        print(f'{{col}}: max target values per level = {{sub.groupby(col, observed=True)[target].nunique().max()}}')",
            )
        )
        cells.append(_cell("markdown", "## Baseline model (edit before trusting)"))
        cells.append(
            _cell(
                "code",
                f"from sklearn.model_selection import train_test_split\n\ndrop = [target] + suspects + {prof.by_kind('id', 'constant', 'empty', 'text')!r}\nX = df.drop(columns=[c for c in drop if c in df.columns])\nX = pd.get_dummies(X.select_dtypes(exclude=['datetime64[ns]']), dummy_na=True)\ny = df[target]\nmask = y.notna()\nX_train, X_test, y_train, y_test = train_test_split(X[mask], y[mask], test_size=0.2, random_state=0{', stratify=y[mask]' if prof.target_summary.get('task') == 'classification' else ''})\nprint(X_train.shape, X_test.shape)\n# from sklearn.ensemble import HistGradientBoosting{'Classifier' if prof.target_summary.get('task') == 'classification' else 'Regressor'}",
            )
        )
    checklist = ["- [ ] " + w for w in prof.warnings] + [f"- [ ] `{c.name}`: {'; '.join(c.flags)}" for c in prof.columns if c.flags and c.kind not in ("id", "constant", "empty")][:15]
    cells.append(_cell("markdown", "## Next steps\n\n" + ("\n".join(checklist) if checklist else "- [ ] decide the question this data should answer")))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# -------------------------------------------------------------------------------- narrate

SYSTEM_NARRATE = """You are a senior data scientist writing the "Observations and next steps" section of a
first-look report on a dataset you have not seen; you only have the automated profile below.
Write Markdown with two bold headings, **Observations** and **Next steps**, each followed by 3 to 6
short bullets. Put column names in backticks. Every number must come from the profile; never
invent values. Cover data quality, the likely target and leakage risks, feature ideas and what to
verify before modelling. Use the user's domain knowledge when the columns suggest it. No preamble."""


def narrate(report_md: str, provider: Provider, memory_profile: str = "", effort: str | None = None) -> tuple[str, Usage]:
    system = SYSTEM_NARRATE + (f"\n\n## About the user\n{memory_profile}" if memory_profile else "")
    body = re.split(r"\n## Observations and next steps", report_md)[0]
    resp = provider.complete(system=system, messages=[Message(role="user", content=body[:24000])], effort=effort)
    text = resp.text.strip()
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.S)
    return text, resp.usage


# ------------------------------------------------------------------------------------ run


@dataclass
class FirstLookResult:
    profile: DatasetProfile
    report_path: Path
    notebook_path: Path
    profile_path: Path
    narrative: str
    usage: Usage
    seconds: float
    narrative_error: str = ""


def output_dir(root: Path, dataset: Path, out: Path | None) -> Path:
    if out:
        return out
    return root / "reports" / "firstlook" / slugify(dataset.stem)[:60]


def run_firstlook(
    path: str | Path,
    root: Path,
    *,
    target: str | None = None,
    out: Path | None = None,
    provider: Provider | None = None,
    memory_profile: str = "",
    max_rows: int | None = 200_000,
    effort: str | None = None,
    on_progress=None,
) -> FirstLookResult:
    progress = on_progress or (lambda stage, msg: None)
    started = time.monotonic()
    dataset = Path(path).expanduser().resolve()
    progress("profile", f"reading {dataset.name}")
    prof = profile_dataset(dataset, target=target, max_rows=max_rows)
    progress("profile", f"{prof.n_rows:,} rows × {prof.n_cols} columns in {prof.seconds} s")
    report = render_report(prof)
    narrative, usage, error = "", Usage(), ""
    if provider is not None:
        progress("narrate", f"writing observations with {provider.model}")
        try:
            narrative, usage = narrate(report, provider, memory_profile, effort=effort)
        except Exception as e:  # noqa: BLE001 - the report is still useful without the narrative
            error = f"{type(e).__name__}: {e}"
            narrative = f"_Model step failed: {error}_"
    report = render_report(prof, narrative)
    out_dir = output_dir(root, dataset, out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.md"
    notebook_path = out_dir / "starter.ipynb"
    profile_path = out_dir / "profile.json"
    report_path.write_text(report, encoding="utf-8")
    notebook_path.write_text(json.dumps(make_notebook(prof), indent=1, ensure_ascii=False), encoding="utf-8")
    profile_path.write_text(prof.to_json(), encoding="utf-8")
    progress("write", f"{report_path}")
    return FirstLookResult(
        profile=prof,
        report_path=report_path,
        notebook_path=notebook_path,
        profile_path=profile_path,
        narrative=narrative,
        usage=usage,
        seconds=round(time.monotonic() - started, 1),
        narrative_error=error,
    )
