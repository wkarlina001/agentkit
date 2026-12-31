# agentkit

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
```

Profile precedence: `--profile`, then `AGENT_PROVIDER`, then the agent file,
then `default_profile` in `config/models.yaml`.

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
uv run agentkit watch sources --probe    # fetch every source, show counts and failures
uv run agentkit watch run                # collect → dedupe → triage → themes → digests/<date>.md
uv run agentkit watch run --dry-run      # print the digest, mark nothing as seen
uv run agentkit watch run --days 14 --limit 40 --no-synth   # quick, plain list
uv run agentkit watch seen               # what earlier digests already covered
uv run agentkit watch reset              # forget everything (next run repeats the window)

uv run agentkit research "How are LLMs being used for air traffic control communications?"
uv run agentkit chat --agent field-watcher -v        # interactive: search_web, search_arxiv, fetch_url...
```

`config/sources.yaml` lists the topics (with descriptions the triage model reads)
and the sources: arXiv queries, OpenAlex, Semantic Scholar (needs `S2_API_KEY`),
RSS feeds, Hacker News and GitHub searches. Every new item is deduped by DOI,
arXiv id, URL or title, checked against the SQLite seen-table in `data/`, scored
0 to 10 by the triage profile (qwen3:8b with thinking off, about 2.5 s per item;
the reply is constrained to a JSON schema so small models cannot drift into
prose) against your topics and `memory/profile.md`, and the keepers are grouped
into themes by the default profile. Item citations inside theme summaries are
checked; items the model did not place are listed under "Also new". The digest
ends with a per-source report so a dead feed is visible. A second run on the
same day reports "no new items".

`research` is a fixed pipeline, not a free tool loop: the model writes 3 to 5
search queries, DuckDuckGo (`ddgs`, no key) and arXiv are searched, the top
pages are read (trafilatura for HTML, PyMuPDF for PDFs, cached a week), and the
brief cites `[n]` sources with a "Confidence and gaps" section. Citations to
sources that do not exist are dropped and reported. Briefs land in
`digests/research/`.

Weekly schedule on macOS (Monday 08:30 by default; Ollama must be running, for
example via `brew services start ollama`):

```bash
scripts/install_launchd.sh                 # WEEKDAY=3 HOUR=9 MINUTE=0 scripts/install_launchd.sh
launchctl kickstart -k gui/$(id -u)/com.agentkit.watch   # run it now
scripts/install_launchd.sh --uninstall
```

## Layout

```
config/models.yaml        provider profiles, embeddings, reranker, rag settings
config/sources.yaml       field-watcher topics and sources
config/agents/*.yaml      one agent per file: prompt, tools, profile, max_steps
memory/profile.md         injected into every system prompt
digests/                  weekly digests; digests/research/ holds research briefs
notes/                    notes saved by the save_note tool
evals/doc-qa/             questions.yaml; reports land in evals/reports/
scripts/                  ollama_setup.sh, install_launchd.sh, launchd plist template
src/agentkit/llm/         Provider protocol + adapters (anthropic.py, openai_compat.py)
src/agentkit/harness/     loop, tool registry, run logs
src/agentkit/tools/       tools as typed Python functions (basic, docs, web, scholarly, feeds, notes)
src/agentkit/rag/         parse, chunk, embed, store, retrieve, rerank, answer, ingest
src/agentkit/watch/       sources, items, seen, triage, digest, pipeline, research, fetch
src/agentkit/evals/       eval runners
data/                     LanceDB index, agentkit.sqlite seen-table and page cache (gitignored)
runs/                     JSONL logs per run (gitignored)
```

## Claude-off drill

The default already is local. To prove nothing else depends on Anthropic:

```bash
grep -rn "import anthropic" src/ | grep -v "llm/anthropic.py"   # must print nothing
AGENT_PROVIDER=local-agent uv run agentkit evals run doc-qa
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
- Web search returns nothing: `ddgs` is occasionally rate limited; rerun, or use
  `--no-web` to rely on arXiv alone.

## Tests

```bash
uv run pytest -p no:warnings
```
