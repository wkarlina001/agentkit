---
name: dataset-firstlook
description: Order of work for a first look at a new tabular dataset, and what to report.
agents: [dataset-firstlook, task-runner]
tags: [data, pandas]
---
# First look at a tabular dataset

1. `profile_dataset` on the exact path the user gave. Never write pandas before this: the
   profile gives the real column names, the separator, the encoding and the "Load with" line.
2. Read the profile in this order: row and column counts; columns with more than 30% missing;
   constant or near-constant columns; columns with one value per row (ids, free text); the
   likely target; leakage suspects (a column that maps one-to-one to the target, or is
   computed from it, or would not exist at prediction time).
3. Only for questions the profile does not answer, run short pandas with `run_python`, loading
   the file with the profile's "Load with" call (absolute path). One question per run; print
   small results (`head()`, `value_counts().head(10)`, `describe()`, one `groupby`).
4. Time columns: parse with `pd.to_datetime(..., utc=True)` when they carry a zone or are
   epoch seconds; report the span (min, max) and whether rows are sorted by time. Duplicate
   rows and duplicate keys are separate checks.
5. Report as bullets, column names in backticks, every number from a tool result:
   - size and grain (what one row is)
   - data quality: missing, constants, duplicates, suspicious values (negative counts,
     impossible dates, units mixed)
   - target and leakage suspects, each with the evidence
   - three things to check next

If `run_python` fails, show the first line of the error and try a smaller step. Do not guess
a separator or a column name; the profile has them.
