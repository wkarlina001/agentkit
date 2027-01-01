"""Regenerate evals/data/flights.csv: a small synthetic ATM-flavoured dataset with planted
issues for the dataset-firstlook suite. Deterministic (seed 1)."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
n = 600
df = pd.DataFrame(
    {
        "flight_id": [f"F{i:05d}" for i in range(n)],
        "origin": rng.choice(["EDDF", "LFPG", "EGLL"], n),
        "dep_time": pd.date_range("2024-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
        "load": rng.normal(10, 3, n).round(2),
        "unit": "ACC",
        "delay_min": np.clip(rng.normal(8, 10, n), 0, None).round(0),
    }
)
df.loc[:59, "load"] = np.nan
df.loc[:9, "origin"] = "eddf"
df["is_delayed"] = (df["delay_min"] > 15).astype(int)
df["delay_bucket"] = pd.cut(df["delay_min"], [-1, 15, 60, 1e9], labels=["on_time", "late", "very_late"]).astype(str)
df["load_copy"] = (df["load"] * 3 + 0.001).round(3)
df = pd.concat([df, df.head(12)], ignore_index=True)
out = Path(__file__).with_name("flights.csv")
df.to_csv(out, index=False, sep=";")
print(out, df.shape)
