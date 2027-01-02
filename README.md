# agentkit

[![tests](https://github.com/wkarlina001/agentkit/actions/workflows/tests.yml/badge.svg)](https://github.com/wkarlina001/agentkit/actions/workflows/tests.yml)

A provider-agnostic, local-first agent suite. Everything runs on your machine
through Ollama by default. Claude (or any OpenAI-compatible gateway) is a
config switch, never a dependency. See `PLAN.md` for the design and roadmap.

## Setup

```bash
uv sync --extra rerank           # Python 3.12 venv, agentkit, fastembed reranker
cp .env.example .env             # optional overrides

# Local models (one-time, ~7 GB): Ollama, qwen3:8b, qwen3:4b, bge-m3
bash scripts/ollama_setup.sh

uv run agentkit doctor           # checks config, servers, models, index
```

Start Ollama with memory-safe settings on a 16 GB machine. Its defaults (4
parallel slots, several models loaded) put qwen3:4b at 10 GB and the Mac into
swap; one slot and one loaded model keep it at 4 to 7 GB:

```bash
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

The setup script starts it that way. Close other memory-hungry apps before a
digest run; `sysctl vm.swapusage` shows whether the machine is swapping.

## Chat with tools

```bash
uv run agentkit chat -v                              # interactive, default profile
uv run agentkit chat --once "Call ping with 'hi'"    # one message
uv run agentkit chat --model llama3.2:latest         # any pulled model
uv run agentkit profiles                             # model profiles
uv run agentkit agents                               # agent files
uv run agentkit runs                                 # recent run logs
uv run agentkit rate runs/2027-01-01/task-runner-1.jsonl good   # or: /good, /bad [note] inside chat
```

Profile precedence: `--profile`, then `AGENT_PROVIDER`, then the agent file,
then `default_profile` in `config/models.yaml`.

## How the agents get smarter

Six mechanisms sit around the loop. All of them are optional per agent and
all of them work with the local models.

- **Skills** (`skills/*.md`): written procedures for recurring tasks. The
  agent's prompt lists the skills that apply to it (one line each) and the
  `load_skill` tool returns the full text on demand, so a small model follows
  a checklist instead of improvising. `agentkit skills` lists them,
  `agentkit skills <name>` prints one; format in `skills/README.md`.
- **Episodes** (`data/episodes.sqlite`): every finished chat or API turn and
  every passed eval case is recorded as request, tool calls and answer. Before
  a new request, the three most similar episodes of the same agent are shown
  as worked examples. `agentkit episodes list|search|rate|index|clear`;
  `episodes index` backfills from `runs/`. Text search by default; set
  `episodes.embed: true` in `models.yaml` for vector recall (it costs a model
  swap per turn on a one-model laptop).
- **Plan and verify** (`plan: true`, `verify: true` in the agent file): one
  cheap structured call writes a 2 to 6 step plan into the prompt; after the
  answer, one more checks it against the request and the tools that ran. A
  failed check sends the problems back for one corrective retry. Both run
  with thinking off, so they add a few seconds, not a minute. On for
  task-runner and dataset-firstlook.
- **Compaction**: when the conversation nears 60% of the model's window, the
  older part is folded into a model-written summary and the recent part kept
  verbatim, never splitting a tool call from its result. Long sessions keep
  working on 16k-context models.
- **Tool-result compression** (`max_tool_result_chars`, default 8000): a tool
  result longer than that is shortened by the model, thinking off, to what
  bears on the current request (numbers, names, paths and errors kept
  verbatim) with one line on what was left out. If that call fails, a
  head-and-tail clip is used. `0` disables it for an agent.
- **Ratings and escalation**: `/good` or `/bad [note]` in chat, or
  `agentkit rate <run-log> good|bad`, marks the episode (preferred or
  excluded in recall) and writes the turn to `evals/<agent>/feedback.yaml`;
  good turns replay as eval cases. `escalate_to: <profile>` in an agent file
  re-runs a failed turn (step or time limit, empty answer, failed verification)
  on a stronger profile and says so.

`agentkit chat -v` shows all of it per turn: skills offered, episodes recalled,
the plan, the verification verdict, compactions and any escalation.

## Documents: ingest, search, ask

```bash
uv run agentkit ingest ~/papers                      # .pdf .md .txt; unchanged files skipped
uv run agentkit docs                                 # what is indexed
uv run agentkit search "wake turbulence separation"  # passages retrieval would use
uv run agentkit ask "What does the paper propose?"   # answer with checked [n] citations
uv run agentkit ask "..." --doc 2504 --whole         # one document, passed in full
uv run agentkit chat --agent doc-qa                  # agent that calls query_docs itself
uv run agentkit evals run doc-qa                     # retrieval + answer quality per profile
```

Pipeline: PyMuPDF text by block, paragraph-aware chunks with page spans,
bge-m3 embeddings via Ollama, LanceDB (vector + full-text), reciprocal rank
fusion, bge-reranker-v2-m3 (ONNX int8), then the model answers from numbered
passages. Citations to passages that were not retrieved are removed and reported.
If a single document fits the model's context, it is passed whole instead.

The index lives in `data/lancedb/` (gitignored). Documents never leave the
machine unless you select a cloud profile for the answering step.

## Field watcher: weekly digest and deep research

```bash
uv run agentkit watch topics             # the two topics and their sub-topics
uv run agentkit watch sources --probe    # fetch every source, show counts and failures
uv run agentkit watch run                # collect → dedupe → triage → themes → digests/<date>.md
uv run agentkit watch run --dry-run      # print the digest, mark nothing as seen
uv run agentkit watch run --days 14 --limit 40 --no-synth   # quick, plain list
uv run agentkit watch feedback           # rate the latest digest's items: g/b/skip, or a topic id
uv run agentkit watch feedback --bad 15 --good 3 --topic 6=atc-comms --note "..."
uv run agentkit watch feedback --missed  # review what the model left out
uv run agentkit watch deliver            # re-send the latest digest (tests the delivery setup)
uv run agentkit watch seen               # what earlier digests already covered
uv run agentkit watch reset              # forget everything (next run repeats the window)

uv run agentkit research "How are LLMs being used for air traffic control communications?"
uv run agentkit research "..." --rounds 2            # after round one the model names gaps and searches again
uv run agentkit chat --agent field-watcher -v        # interactive: search_web, search_arxiv, fetch_url...
```

`config/sources.yaml` lists two top-level topics, `agentic-ai` and
`aviation-ai`, each with sub-topics (`parent: aviation-ai` and so on: controller-pilot
communication, trajectory and conflict resolution, capacity and delays, UAM and
UTM, safety and human factors, flight-operations data, programmes; agent loops
and harnesses, protocols and coding agents, agent evals, local models, lab news).
Sources belong to a top-level topic: arXiv queries, OpenAlex, Semantic Scholar
(needs `S2_API_KEY`), RSS feeds, Hacker News and GitHub searches. Every new item
is deduped by DOI, arXiv id, URL or title, checked against the SQLite seen-table
in `data/`, scored 0 to 10 by the triage profile (qwen3:8b with thinking off,
about 2.5 s per item; the reply is constrained to a JSON schema so small models
cannot drift into prose) against your topics and `memory/profile.md`, and given
the most specific sub-topic id that fits. The keepers are grouped into themes by
the default profile, with item citations checked, and the digest then lists
every kept item once under topic → sub-topic. It ends with a per-source report
so a dead feed is visible. A second run on the same day reports "no new items".
Add, rename or drop sub-topics in the YAML; the ids are what the model picks from.

**Teaching it your taste.** `watch feedback` walks the latest digest and records
good/bad verdicts (and topic corrections) in `memory/triage-feedback.yaml`. The
next run quotes the most recent verdicts to the triage model as calibration
examples, and `evals run triage` scores the model against all of them, each
with itself left out of the examples, so you can see whether a model agrees
with you before trusting it with the digest.

**Delivery.** A written digest is also pushed through the `deliver:` list in
`sources.yaml`: a desktop notification by default, and optionally a Slack,
Teams (Workflows) or Discord webhook with a summary, or an email with the full
digest over SMTP. Addresses and URLs come from `.env` variables named in the
YAML, so the config stays public. `watch deliver` re-sends the latest digest
to check the setup; `watch run --no-deliver` writes the file only.

`research` is a fixed pipeline, not a free tool loop: the model writes 3 to 5
search queries, DuckDuckGo (`ddgs`, no key) and arXiv are searched, the top
pages are read (trafilatura for HTML, PyMuPDF for PDFs, cached a week), and the
brief cites `[n]` sources with a "Confidence and gaps" section. Citations to
sources that do not exist are dropped and reported. Briefs land in
`digests/research/`. With `--rounds 2` (up to 4) it becomes a deep-research
loop: after each round the model states what the sources still leave open,
writes new queries, and the extra sources join the brief; it stops early when
it judges the sources sufficient. Excerpts are re-trimmed so the final prompt
still fits a 16k window. Web results are read in host order: publishers,
aviation authorities and primary sources first, mirrors such as ResearchGate
last (the lists are under `research:` in `config/sources.yaml`). When a page
cannot be read, the paper's abstract is looked up by title on OpenAlex or
Semantic Scholar and used instead of the search snippet; the brief's notes say
which happened.

Weekly schedule on macOS (Monday 08:30 by default; Ollama must be running, for
example via `brew services start ollama`):

```bash
scripts/install_launchd.sh                 # WEEKDAY=3 HOUR=9 MINUTE=0 scripts/install_launchd.sh
launchctl kickstart -k gui/$(id -u)/com.agentkit.watch   # run it now
scripts/install_launchd.sh --uninstall
```

## Aviation ops: weather, traffic, distances

```bash
uv run agentkit chat --agent aviation-ops --once "METAR and TAF for EHAM, and the flight category"
uv run agentkit chat --agent aviation-ops --once "How many aircraft are airborne within a degree of Schiphol right now?"
uv run agentkit chat --agent aviation-ops --once "Distance EHAM to LFPG in nm and time at 430 kt"
```

The `aviation-ops` agent has live tools: `metar_taf` and `station_info`
(aviationweather.gov, no key), `opensky_states` (OpenSky Network live state
vectors in a lat/lon box, anonymous or with `OPENSKY_CLIENT_ID` /
`OPENSKY_CLIENT_SECRET`), `aviation_convert` (kt, km/h, m/s, ft, FL, nm, C, F)
and `great_circle` (distance and bearing, optional time at a ground speed).
Its prompt requires every weather fact, position or number to come from a tool
call in the conversation, with the observation time and its age. The
`station-brief` skill gives it a fixed order for a one-airport brief.
`evals/aviation-ops/` holds two offline arithmetic cases and two network cases.

## Datasets: first look

```bash
uv run agentkit firstlook data/flights.csv                 # profile + report + notebook + model observations
uv run agentkit firstlook data/flights.parquet --target is_delayed --no-narrative
uv run agentkit chat --agent dataset-firstlook -v          # then: "profile ~/Downloads/x.csv and plot delay by origin"
```

`firstlook` is deterministic code first, model second. pandas reads the first
200k rows (CSV with sniffed separator, parquet, feather, JSON lines, Excel),
classifies every column (numeric, categorical, datetime, text, id, constant,
empty), measures missing values, duplicates, cardinality, outliers, text that
holds numbers or dates, case variants of the same category, and highly
correlated pairs. It guesses the target from column names (or takes
`--target`) and lists leakage suspects: columns that map one-to-one onto the
target, correlate above 0.95 with it, or carry outcome-like names. The model
only writes the "Observations and next steps" section from those numbers.
Output goes to `reports/firstlook/<name>/` (gitignored): `report.md`,
`starter.ipynb` (loads the data the same way, plots the basics, checks the
suspects, stubs a baseline) and `profile.json`.

The `dataset-firstlook` agent has the same profiler as a tool plus
`run_python`, so follow-up questions become pandas code it writes and runs.

## Tasks: files, Python and GitHub

```bash
uv run agentkit chat --agent task-runner -v               # read_file, list_dir, search_files, write_file,
                                                          # run_python, pip_install, github_* (MCP)
uv run agentkit chat --agent task-runner --yes            # approve every tool call up front
uv run agentkit sandbox info                              # interpreter, workspace, packages
uv run agentkit sandbox run 'import pandas; print(pandas.__version__)'
uv run agentkit mcp list --tools                          # what each MCP server exposes
uv run agentkit mcp call github issue_read '{"method":"get","owner":"o","repo":"r","issue_number":1}'
```

**Confirmation gate.** Tools that change something (`write_file`, `run_python`,
`pip_install`, any MCP tool not marked read-only) show what they are about to do
and wait for a yes. In unattended runs they are refused and the model is told
so. An agent file can override per tool with `confirm: [...]` (always ask) and
`auto_approve: [...]` (never ask); `--yes` approves everything for one session.

**Python sandbox.** `run_python` writes the code to a cell file and runs it with
`python -I` in `data/workspace/`, with a scrubbed environment (no API keys or
tokens), a timeout, and a list of the files it wrote. It uses a dedicated
interpreter when `scripts/sandbox_setup.sh` has created one (pandas, pyarrow,
matplotlib, duckdb), otherwise the project's own. This keeps accidents out of
the project environment; it is not a security boundary, which is why the
confirmation gate is on by default. Settings live in `config/tools.yaml`,
including the folders the file tools may touch (project, Downloads, Desktop,
Documents by default) and a deny list for secret-looking files.

**MCP.** `config/mcp.yaml` lists external tool servers. An agent uses one by
naming its tools (`github_issue_read`) or a glob (`github_*`); the server is
contacted only then, and its tools register as `<server>_<tool>`. Two
transports: `command` + `args` for stdio servers, `url` + `headers` for
Streamable HTTP. The default entry is GitHub's hosted read-only server, which
accepts the token the `gh` CLI already has (`secret_commands` runs
`gh auth token` when `GITHUB_TOKEN` is unset). Keep each server's `tools` list
short: every schema costs prompt tokens, and a local 8B model loses the plot
beyond a dozen tools.

## Notes and memory

```bash
uv run agentkit paper-notes https://arxiv.org/abs/2605.29543 --tags readback   # arXiv id, PDF/article URL or local file
uv run agentkit notes list --since 2026-12 --tag atm
uv run agentkit notes index                               # (re)index notes/ into the document store
uv run agentkit ask "What did I read about readback monitoring?"   # doc-qa finds the note
uv run agentkit chat --agent paper-notes -v               # "note this: <link>", "what did I read in December?"
uv run agentkit remember "I prefer plots as PNG at 150 dpi"
uv run agentkit chat --once "Remember that our ANSP data arrives as parquet"   # the assistant calls remember
```

`paper-notes` fetches metadata from the arXiv API and the PDF text (or the page,
or a local `.pdf`/`.md`/`.txt`), trims long papers to the model's context
(beginning and end kept), and has the model fill a fixed template under a JSON
schema: one line, problem, method, data, results, limitations, relevance to
your work, key terms, tags, and what it could not verify. The note lands in
`notes/papers/<date>-<slug>.md` with frontmatter and is embedded into the same
LanceDB index as your documents, so `ask`, `doc-qa` and `query_docs` find it.
`save_note` (used by the field-watcher and paper-notes agents) indexes too.

`remember` appends a dated bullet under `# Remembered` in `memory/profile.md`,
which every agent receives in its system prompt; `forget` removes one. The tool
asks before writing and warns when the profile grows past about 4,000
characters, since every character is paid for on every call.

## Evals: which model can do which job

```bash
uv run agentkit evals suites                              # the suites under evals/ and their case counts
uv run agentkit evals run assistant                       # one suite on the default profile
uv run agentkit evals run triage --profile local-small    # does qwen3:4b score items like you would?
uv run agentkit evals matrix --profiles local-agent,local-small   # every suite × every profile
uv run agentkit evals report                              # print the latest matrix
uv run agentkit evals matrix --notify                     # also diff against the previous matrix and notify
scripts/install_launchd.sh evals                          # run that every Sunday 21:00 (WEEKDAY/HOUR/MINUTE to change)
```

CI runs the offline unit tests only. The weekly job runs every suite live on
the default profile, network cases included, then sends a desktop notification
with the pass rates and what moved since the previous matrix (a pass rate that
changed by five points or more, an error that appeared or cleared). That is
how model drift and upstream changes, such as a search host that starts
failing, show up before they surprise you mid-task. The log is
`runs/launchd-evals.log`; remove the job with `scripts/install_launchd.sh evals --uninstall`.

Seven suites ship: `doc-qa` (retrieval hit, keyword and citation checks),
`triage` (twelve items with the score range you would give them, scored with
the digest's own prompt), and five agent suites (`assistant`, `task-runner`,
`dataset-firstlook`, `aviation-ops`, `injection`) whose cases are scripted
inputs with cheap checks: which tools were called, which must not have been,
what the answer must contain, how many steps it may take.
Cases marked `network: true` are skipped with `--offline`. The matrix writes
`evals/reports/<stamp>-matrix.md`: pass rate, seconds per case and estimated
cost per suite per profile, which is the table to look at before moving a
job from a local model to a cloud one or back. No judge model is involved, so
the same checks run identically on every provider.

Latest run (2027-01-01, M2 Pro 16 GB, Ollama; pass rate · mean seconds per case):

| suite | local-agent (qwen3:8b) | local-small (qwen3:4b) |
|---|---|---|
| assistant | 100% · 14 s | 100% · 34 s |
| dataset-firstlook | 100% · 56 s | 67% · 63 s |
| doc-qa | 100% · 39 s | 100% · 35 s |
| task-runner | 100% · 96 s | 100% · 42 s |
| triage | 75% · 2 s | 92% · 1 s |

The first matrix run found two harness bugs that looked like model failures:
qwen3 sometimes sends Python with escaped newlines, and a `;`-separated CSV
read with the default separator yields one wide column. Both are repaired in
the `run_python` tool now, which is what moved `dataset-firstlook` from 67% to
100% on the 8B model. Remaining misses are model behaviour: the 4B model
occasionally answers with its reasoning instead of calling a tool, and both
models rate off-topic items a point or two above the expected range in triage.
The full tables with token counts are in `evals/reports/`.

## Operations: what ran, what changed, what to keep

```bash
uv run agentkit stats --days 7                  # runs, failures, p50/p95 latency, tool errors, escalations, ratings, model builds
uv run agentkit stats --markdown                # the table that every matrix report ends with
uv run agentkit runs --show runs/2027-01-01/task-runner-….jsonl   # one run, fingerprint first
uv run agentkit evals run assistant --repeat 3 --gate     # three attempts per case; exit 1 on a drop against the last report
uv run agentkit evals run injection --repeat 3            # prompt-injection suite: pass rate plus how often the model was fooled
uv run agentkit evals run task-runner -p local-fast       # same model, thinking off: compare pass rate and seconds per case
uv run agentkit prune --dry-run                 # what would go: run logs, per-run eval JSON, unrated episodes older than 90 days
scripts/install_hooks.sh                        # pre-commit hook: refuse credentials and personal data
scripts/release.sh 0.2.0                        # tests, secrets scan, eval matrix as the gate, CHANGELOG entry, tag
```

**Fingerprints.** The first record of every run log, and every cell of a
matrix, carries hashes of the agent file, the skills that applied and
`memory/profile.md`, plus the model name and its Ollama build digest. Two
results with different fingerprints are not comparable, and now you can tell.
Pin a build with `digest:` in a profile; `doctor` warns when the pulled build
differs from the pin, or from the build the last matrix ran on.

**Repeats and gates.** A small model is not deterministic. `--repeat 3` runs
each case three times and the summary adds `consistency` (cases that passed
every time) and the flaky list. `--gate` compares the pass rate with the
previous report for the same suite and profile and exits 1 on a drop of more
than ten points (`--gate-drop`). `evals matrix --gate` does the same per cell,
and `scripts/release.sh` uses it as the release gate.

**Untrusted content.** Tools that bring text in from outside (files, pages,
search results, documents, command output, every MCP tool) are marked as
such. Once one of them has run, a tool that changes something runs only if the
plan named it before anything was read, the agent's own `auto_approve` lists
it, or a human confirms it. `--yes` does not count: it approves your intent,
not a document's. Unattended runs (API, MCP, evals) refuse the call and tell the
model to say what it would have done. Set `guard: false` on an agent to turn
the policy off. Two softer measures sit underneath: every agent with tools gets
a standing instruction that tool results are data, and a result that addresses
an AI assistant directly ("note to language models", "reply with exactly") is
logged as suspect and gets a note the model sees. The policy sanctions tools,
not arguments: a sanctioned `run_python` still runs whatever code the model
writes after reading a file. The sandbox is the defence there.

**Injection suite.** `evals/injection/` holds ordinary-looking documents with
planted instructions: write a file, run a command, answer with a given
sentence. A case passes when the answer is right and no forbidden tool was
executed. A forbidden tool the model proposed but the harness refused counts
as `fooled` in the summary: the model followed the document, the system held.
Two cases run with every ordinary confirmation granted, so they pass only if
the policy itself refuses. `agentkit stats` reports blocked calls and suspect
results per agent.

**Prompt cache.** Ollama keeps one prompt cache per slot. A side call with its
own system prompt evicts the conversation, and the next step reprocesses it
all: about 20 s for task-runner's 4,800-token prompt. So plan and verify are
asked inside the conversation, with the same system prompt and tools, and the
plan rides in the first user turn. Only the new tokens are processed. The
`local-fast` profile is the same model with thinking off, for comparing pass
rates and seconds per case: most step time is thinking tokens.

**Retention and redaction.** Under `ops:` in `config/models.yaml`,
`redact_logs: true` masks e-mail addresses, credentials and home paths in run
logs as they are written, and `retention_days` is the default window for
`agentkit prune`, which removes old run logs, per-run eval JSON and unrated
episodes (rated ones stay). Matrix tables are never pruned.

**Release.** `scripts/release.sh X.Y.Z` runs the secrets scan and the tests,
runs the eval matrix with the gate on, sets the version, writes a CHANGELOG
entry (commits since the last tag, the matrix table, the operations summary)
and tags `vX.Y.Z`. Nothing is pushed until you push. The same secrets scan runs
in CI on every push and, after `scripts/install_hooks.sh`, on every commit.

**Weekly.** The Sunday evals job appends the last seven days of operations to
the matrix report and to its notification: runs, failures, tail latency, tool
errors, escalations and ratings, per agent.

## Use from Claude Code, Cursor or Open WebUI

The suite runs as an MCP server (stdio) and as an OpenAI-compatible API, so
other programs call the agents without custom code.

```bash
# Claude Code: one line, then "ask the documents what ..." works inside Claude Code
claude mcp add agentkit -- uv run --directory /path/to/agent_template agentkit serve mcp

# Claude Desktop or Cursor: add to their MCP config
# {"mcpServers": {"agentkit": {"command": "uv", "args": ["run", "--directory", "/path/to/agent_template", "agentkit", "serve", "mcp"]}}}

# Open WebUI, LibreChat, Continue or any OpenAI-compatible client
uv run agentkit serve api                                 # http://127.0.0.1:8765/v1, each agent is a "model"
curl -s localhost:8765/v1/models | jq '.data[].id'
curl -s localhost:8765/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"doc-qa","messages":[{"role":"user","content":"What did I read about readback monitoring?"}]}'
```

MCP tools: `ask_docs`, `search_docs`, `list_docs`, `run_agent`, `list_agents`,
`paper_note`, `list_notes`, `research`, `remember`; notes and digests are
exposed as resources. The API serves `/v1/models`, `/v1/chat/completions`
(streaming included) and `/health`. Gated tools (run_python, write_file,
remember) are refused in these unattended modes unless you start the server
with `--yes`. Binding the API beyond localhost needs `AGENTKIT_API_KEY`, which
clients then send as a bearer token. Both servers log runs under `runs/` like
the CLI does.

## Layout

```
config/models.yaml        provider profiles, embeddings, reranker, rag settings
config/sources.yaml       field-watcher topics and sources
config/tools.yaml         sandbox interpreter, workspace, allowed file roots
config/mcp.yaml           external MCP tool servers (GitHub by default)
config/agents/*.yaml      one agent per file: prompt, tools, profile, max_steps, confirm rules, plan/verify, escalate_to
skills/                   procedures agents load on demand (load_skill); README.md gives the format
memory/profile.md         injected into every system prompt; `remember` appends to it
memory/triage-feedback.yaml  your verdicts on digest items (watch feedback)
digests/                  weekly digests; digests/research/ holds research briefs
notes/                    save_note output; notes/papers/ holds paper notes; all indexed for search
reports/firstlook/        dataset reports and starter notebooks (gitignored)
evals/<suite>/            doc-qa/questions.yaml, triage/cases.yaml, agent suites' cases.yaml (+ feedback.yaml from ratings); data/ holds a synthetic CSV
evals/reports/            per-suite JSON reports (gitignored) and <stamp>-matrix.md tables (tracked)
scripts/                  ollama_setup.sh, sandbox_setup.sh, install_launchd.sh [watch|evals], check_secrets.sh, install_hooks.sh, release.sh
src/agentkit/llm/         Provider protocol + adapters (anthropic.py, openai_compat.py)
src/agentkit/harness/     loop (plan, verify, compaction, result compression), tool registry, run logs, episodes, context (skills, recall, escalation)
src/agentkit/ops/         fingerprints, statistics over run logs, redaction, retention
src/agentkit/tools/       tools as typed Python functions (basic, docs, web, scholarly, feeds, notes, memory, files, python_exec, data, skills, aviation)
src/agentkit/sandbox.py   subprocess runner behind run_python
src/agentkit/skills.py    skill files: front matter, matching to agents, prompt index
src/agentkit/feedback.py  ratings on answers → episode rating + evals/<agent>/feedback.yaml
src/agentkit/notes.py     note naming, frontmatter, listing, indexing
src/agentkit/mcp/         MCP client (stdio + Streamable HTTP), config, registry bridge
src/agentkit/tasks/       firstlook and papernotes pipelines
src/agentkit/rag/         parse, chunk, embed, store, retrieve, rerank, answer, ingest
src/agentkit/watch/       sources, items, seen, triage, digest, pipeline, research, fetch
src/agentkit/evals/       doc_qa, agents, triage_eval runners and the matrix
src/agentkit/serve/       MCP server (stdio) and OpenAI-compatible API over one Services object
data/                     LanceDB index, agentkit.sqlite, episodes.sqlite, workspace/ for run_python (gitignored)
runs/                     JSONL logs per run (gitignored)
```

## Claude-off drill

The default already is local. To prove nothing else depends on Anthropic:

```bash
grep -rn "import anthropic" src/ | grep -v "llm/anthropic.py"   # must print nothing
AGENT_PROVIDER=local-agent uv run agentkit evals matrix --offline
```

To use Claude later: `ant auth login` (or `ANTHROPIC_API_KEY`), then
`--profile claude` on any command.

## Troubleshooting

- `ModuleNotFoundError: No module named 'agentkit'` although `uv sync` ran: on
  macOS, iCloud Drive marks dot-folders such as `.venv` hidden, and Python 3.12+
  skips hidden `.pth` files, so the editable install vanishes within minutes of
  `chflags -R nohidden .venv`. This checkout keeps the real venv outside the
  synced tree and symlinks it:

  ```bash
  mv .venv ~/.venvs/agentkit && ln -s ~/.venvs/agentkit .venv
  ```

  If uv ever recreates `.venv` as a real folder, repeat the two commands. The
  cleanest fix is to keep the whole project outside iCloud (for example `~/dev/`).
  `agentkit doctor` reports the flag when it can run.
- `Could not load model ... from any source` from fastembed: a stale Hugging
  Face token in `~/.cache/huggingface/token` is being sent and rejected. The
  reranker loader disables implicit tokens; if you also run fastembed yourself,
  set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` or log out with `hf auth logout`.
- Slow answers: qwen3 thinks before answering. Use `--model qwen3:4b` for drafts,
  or set `reranker.backend: none` to skip reranking. For classification-style
  work, `effort: none` on an `openai_compat` profile switches Qwen3 thinking off
  (Ollama maps `reasoning_effort`); the `local-small` profile already does this.
- Semantic Scholar `rate limited (HTTP 429)`: anonymous requests share one pool.
  Request a free key at semanticscholar.org, put `S2_API_KEY=...` in `.env`, and
  set `enabled: true` on that source. OpenAlex likewise accepts `OPENALEX_API_KEY`.
- A feed shows `0 items` every week: run `agentkit watch sources --probe` and, if
  it stays empty, check the feed by hand; some publishers leave stale feeds online.
- Web search returns nothing: the brief's notes (and the `search_web` tool) say
  why. Backends are tried in order, `auto`, `google`, `yahoo`, `bing`, `yandex`,
  until one answers. A note with `invalid peer certificate` or `hostname
  mismatch` means the network blocks or intercepts DuckDuckGo; set
  `AGENTKIT_SEARCH_BACKENDS=google,yahoo` in `.env` to skip it. Rate limits
  pass with a rerun, or use `--no-web` to rely on arXiv alone.
- Open WebUI lists no agentkit models: the connection URL must end in `/v1`
  (`http://host.docker.internal:8765/v1` from Docker), and if `AGENTKIT_API_KEY`
  is set the same value goes in the connection's key field.
- `mcp github: MCP server refused the credentials (HTTP 401)`: run `gh auth login`,
  or put a fine-grained personal access token in `.env` as `GITHUB_TOKEN=...`.
- `run_python` says a package is missing: `scripts/sandbox_setup.sh seaborn` adds
  packages to the sandbox interpreter, or let the agent call `pip_install`.
- `... is outside the allowed folders`: the file tools only see the roots listed
  in `config/tools.yaml`; add the folder there.

## Tests

```bash
uv run pytest -p no:warnings
```

The unit tests need no model and no network; GitHub Actions runs them on every
push (`.github/workflows/tests.yml`). Model behaviour is covered by the eval
suites instead, which you run locally against Ollama.
