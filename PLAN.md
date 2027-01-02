# Agent Suite Plan: provider-agnostic, local-first

Status: 2026-12-31. Phase 0 done (harness, two adapters, CLI; qwen3:8b smoke test
passed). Phase 1 done (ingest, hybrid retrieval, rerank, cited answers, whole-document
mode, eval runner). Phase 2 done (six source adapters, SQLite seen-table, schema-constrained
triage on qwen3:8b with thinking off, themed digest on qwen3:8b, `research` command,
launchd installer). Phase 3 done (file tools with a path policy, Python sandbox, confirmation
policy per agent, MCP client with stdio and Streamable HTTP transports bridged into the tool
registry, GitHub read-only server, `firstlook` dataset pipeline, `task-runner` and
`dataset-firstlook` agents). Phase 4 done (paper notes from arXiv, URL or file under a JSON
schema, notes indexed into the document store, `remember`/`forget` tools on the memory profile,
`paper-notes` agent). Phase 5 done (eval suites per agent plus triage, model matrix, MCP server
over stdio, OpenAI-compatible API; 126 unit tests). Ollama is the default; the user has no
Anthropic API key, so the Anthropic adapter is untested against the live API. Code is on GitHub,
public under MIT since 2027-01-01: https://github.com/wkarlina001/agentkit. All planned phases
are complete; what remains is use, and re-running the matrix when a model or prompt changes.

Latest model matrix (2027-01-01, M2 Pro 16 GB, Ollama; pass rate · mean seconds per case):

| suite | local-agent (qwen3:8b) | local-small (qwen3:4b) |
|---|---|---|
| assistant | 100% · 14 s | 100% · 34 s |
| dataset-firstlook | 100% · 56 s | 67% · 63 s |
| doc-qa | 100% · 39 s | 100% · 35 s |
| task-runner | 100% · 96 s | 100% · 42 s |
| triage | 75% · 2 s | 92% · 1 s |

Reading: the first run (same day) scored dataset-firstlook at 67% / 33% and task-runner at
80% on the 8B model. The run logs showed harness problems, not model limits: qwen3 sends
Python with literal `\n` escapes at times, relative paths fail in the sandbox workspace, and a
`;` CSV read with the default separator gives one wide column. `run_python` now repairs the
escapes and hints at the real path and separator, and the firstlook agent profiles a file
before writing pandas for it. What remains is model behaviour (the 4B model sometimes answers
with its reasoning instead of a tool call; triage is a point generous on off-topic items).
Both local models are usable for every agent; the 8B model is the default where citations or
data reasoning matter. Cloud profiles get a column the day credentials exist
(`agentkit evals matrix --profiles local-agent,claude`).

## 1. Goal and constraints

Build a small suite of agents for a data scientist's daily work (research digests,
document Q&A, tool-using tasks) that:

- runs on **Claude today** and on **local open-weight models tomorrow** with a config
  change, not a rewrite;
- does **not depend on Claude Code** or any single vendor's harness. Claude Code can be
  a client of the suite while it is available, never a dependency;
- keeps **documents, indexes and memory on the local machine** (or the company network),
  so the only thing that ever leaves is a prompt, and only when a cloud provider is selected;
- is understandable and maintainable by one person.

Assumptions (correct me where wrong):

| Assumption | Value |
| --- | --- |
| Language | Python |
| Machine | Apple M2 Pro, 16 GB unified memory, macOS. uv installed. No Ollama or Docker yet. System Python is 3.9, so uv will manage a 3.12 interpreter. |
| Documents | Can be read locally. Sending them to a cloud model is a per-run choice, off by default. |
| Digest delivery | Markdown files in this repo first. Email or Teams webhook later. |
| Domain | Aviation and air traffic management (ATM), plus agentic AI and harness engineering. |

## 2. Design principles

1. **One model interface, many providers.** Every agent talks to a `Provider` protocol.
   Two adapters cover almost everything: the Anthropic SDK, and the OpenAI-compatible
   chat API that Ollama, llama.cpp, vLLM, LM Studio, OpenAI, Azure and most company
   gateways expose.
2. **Agents are data, not code.** An agent is a YAML or markdown file: name, prompt,
   tool allowlist, model profile, output format. The harness is generic. If the harness
   is replaced by a framework later, the agent files carry over.
3. **Tools are portable.** Tools are plain Python functions with typed arguments, exposed
   through the Model Context Protocol (MCP) when another client needs them. MCP is
   supported by every major client and framework, so tools built once are not stranded.
4. **Degrade gracefully.** A local 8B model will be weaker at long tool-using loops than
   Claude. Agents are designed with few, well-described tools and short loops, and every
   agent has a "no tools" fallback mode (retrieval and summarisation still work).
5. **Measure before trusting.** A small eval set per agent runs against every model
   profile, so the decision "which tasks can go local" is a table, not a guess.
6. **The Claude-off drill must pass.** With `AGENT_PROVIDER=local` and the network off,
   every agent must still run. Nothing outside `llm/anthropic.py` may import `anthropic`.

## 3. Architecture

```
 ┌──────────────── clients ─────────────────┐
 │ CLI  │ MCP server (Claude Code, Cursor,  │
 │      │ Open WebUI, VS Code, ...)  │ cron │
 └──────┴───────────────┬───────────┴───────┘
                        ▼
 ┌────────────────── harness ───────────────┐
 │ agent loader · loop · tool dispatch ·    │
 │ budgets · context trimming · run logs    │
 └───────┬────────────────┬─────────────────┘
         ▼                ▼
 ┌─── Provider ───┐  ┌─── tools ───────────────────────────┐
 │ anthropic.py   │  │ search_web · fetch_url · arxiv ·    │
 │ openai_compat  │  │ semantic_scholar · rss · hn ·       │
 │ (ollama, vllm, │  │ query_docs (RAG) · run_python ·     │
 │  llama.cpp,    │  │ files · save_note · MCP client      │
 │  lm studio,    │  └──────────┬──────────────────────────┘
 │  company gw)   │             ▼
 └────────────────┘  ┌─── local data ──────────────────────┐
                     │ LanceDB index · SQLite (seen, runs) │
                     │ memory/profile.md · notes/ · digests│
                     └─────────────────────────────────────┘
```

## 4. Component decisions

Each row says what people commonly use, what this plan picks, and why.

| Concern | Common choices | Pick | Why |
| --- | --- | --- | --- |
| Model access | LiteLLM, LangChain wrappers, raw SDKs | Own `Provider` protocol with 2 adapters (Anthropic SDK, `openai` package with `base_url`) | Two adapters cover Claude plus every local and company server. No dependency on a gateway's release cadence for new Claude features. LiteLLM stays an optional third adapter. |
| Agent loop | LangGraph, Pydantic AI, CrewAI, smolagents, own loop | Own thin loop (target under 400 lines) | Maximum understanding of the harness, which is also a learning goal. Migration path: Pydantic AI if multi-agent graphs are needed; it is model-agnostic and speaks MCP. |
| Tool protocol | Framework-specific tool classes, MCP | Python functions + MCP | Portable across clients and frameworks. |
| PDF parsing | PyMuPDF, Unstructured, Docling, Marker | PyMuPDF (block order, largest-font title); Docling as a later optional backend | PyMuPDF is light and fast. Docling keeps tables and headings but pulls in torch and large layout models; add it when a corpus needs it. |
| Embeddings | OpenAI, Voyage, bge, nomic, Qwen3-Embedding | bge-m3 served by Ollama's embeddings endpoint (sentence-transformers optional) | Multilingual, long input, no torch in the project. No data leaves. |
| Vector store | Chroma, LanceDB, Qdrant, pgvector, FAISS | LanceDB | Embedded, file-based, hybrid vector + full-text search built in. No server to run. Qdrant if a server is wanted later. |
| Retrieval | Vector only, hybrid + rerank | Hybrid (vector + full-text) with reciprocal rank fusion, then bge-reranker-v2-m3 int8 via fastembed (ONNX) | The standard recipe; the reranker is the single biggest quality win for RAG. ONNX int8 avoids torch and fits in memory. |
| Web search | Tavily, Brave, Serper, SearXNG, ddgs | `ddgs` (no key) to start, Brave API when a key is approved, SearXNG if Docker becomes available | Pluggable backend behind one `search_web` tool. |
| Scholarly sources | arXiv API, Semantic Scholar, OpenAlex | All three as separate tools | Free, structured, no scraping. |
| Page fetching | requests + BeautifulSoup, trafilatura, Jina reader | httpx + trafilatura, PDF via Docling | Clean main text, local, cached in SQLite. |
| Scheduling | cron, launchd, APScheduler, Airflow, GitHub Actions | launchd/cron now; Airflow or Prefect if the company has one | Simplest thing that fires weekly. |
| Memory | Vendor memory features, mem0, files | `memory/profile.md` + SQLite seen-table + notes indexed into RAG | Transparent, editable, portable. |
| Observability | Langfuse, Phoenix, LangSmith, OpenTelemetry | JSONL run logs + CLI viewer; Langfuse (self-hosted) optional | Zero infra to start. |
| Evals | promptfoo, DeepEval, pydantic-evals, pytest | pytest cases + optional LLM judge, run as a model matrix | Fits a data scientist's workflow. |
| UI | Streamlit, Gradio, Open WebUI, Chainlit | CLI first; Open WebUI via the MCP server or OpenAI-compatible endpoint later | The suite stays UI-independent. |

### 4.1 Model layer

```python
class Provider(Protocol):
    def complete(self, *, system: str, messages: list[Message],
                 tools: list[ToolSpec] | None, response_schema: dict | None,
                 stream: bool) -> Response: ...
    capabilities: Capabilities  # tools, json_schema, vision, context_window, cost
```

- `Response` is normalised: `text`, `tool_calls[{id, name, args}]`, `usage`, `stop_reason`.
- `AnthropicProvider`: native SDK, default `claude-opus-5-6`, adaptive thinking, prompt
  caching on system prompt and tools. Anthropic-only extras (citations, server-side web
  search) are exposed as optional capabilities that an agent may use but never requires.
- `OpenAICompatProvider`: `openai` package with `base_url`. Handles native function
  calling. A `TextToolParser` fallback extracts a JSON tool call from plain text for
  models without native tool support.
- `config/models.yaml` holds profiles, for example:

```yaml
profiles:
  claude:        {provider: anthropic, model: claude-opus-5-6}
  claude-cheap:  {provider: anthropic, model: claude-haiku-5-5}
  local-agent:   {provider: openai_compat, base_url: http://localhost:11434/v1, model: qwen3:8b}
  local-small:   {provider: openai_compat, base_url: http://localhost:11434/v1, model: qwen3:4b}
  company-gw:    {provider: openai_compat, base_url: ${COMPANY_LLM_URL}, model: ${COMPANY_LLM_MODEL}}
embeddings:      {backend: sentence_transformers, model: BAAI/bge-m3}
reranker:        {backend: sentence_transformers, model: BAAI/bge-reranker-v2-m3}
```

- Each agent names a default profile. `AGENT_PROVIDER=local` overrides all profiles at
  once; `--profile` overrides per run.

### 4.2 Harness

- Loop: build system prompt (agent prompt + memory profile) → call provider → dispatch
  tool calls (parallel when tools are marked read-only) → append results → repeat until
  no tool calls, or a budget trips (max steps, max tokens, wall clock).
- Context trimming: when the transcript exceeds a threshold, replace the oldest tool
  results with one-line summaries. Simple and provider-independent.
- Confirmation gate: tools marked `requires_confirmation` (send email, write to an
  external system) pause for a yes in the CLI, or are refused in unattended runs.
- Every run writes `runs/<date>/<id>.jsonl` with messages, tool calls, latency, tokens
  and estimated cost.

### 4.3 Tools

Core set, each a typed Python function with a docstring that doubles as the tool
description:

`search_web`, `fetch_url`, `search_arxiv`, `search_semantic_scholar`, `search_openalex`,
`read_rss`, `search_hn`, `search_github`, `query_docs`, `read_file`, `list_dir`,
`run_python` (subprocess in a dedicated venv with a timeout; Docker later if allowed),
`save_note`, `remember`.

External systems (GitHub, Jira, Confluence, Drive) attach through an MCP client so no
custom integration code is owned. The suite also runs as an MCP server, which is how
Claude Code, Claude Desktop, Cursor or Open WebUI can call the agents today.

As built (Phase 3):

- `tools/files.py`: `read_file`, `list_dir`, `search_files`, `write_file` behind a `FilePolicy`
  (allowed roots and a deny list from `config/tools.yaml`; `.git` and `.venv` never written).
- `sandbox.py` + `tools/python_exec.py`: `run_python` writes a cell file and runs
  `python -I` in `data/workspace/` with an allow-listed environment, a timeout (process group
  killed), and a before/after snapshot that reports the files written. The interpreter is
  `~/.venvs/agentkit-sandbox` when `scripts/sandbox_setup.sh` created it, else the project's.
  `pip_install` and `sandbox_info` round it out. Not a security boundary; the gate is.
- Confirmation policy: tools declare `requires_confirmation`; an agent file can add `confirm`
  and `auto_approve` lists; the CLI shows the code or file about to be written and asks, or
  `--yes` approves all. Unattended runs refuse and tell the model why.
- `mcp/`: a 300-line synchronous client (initialize, tools/list with paging, tools/call;
  server requests answered "not supported"), stdio and Streamable HTTP transports (SSE
  parsing, session id), `config/mcp.yaml` with `secret_commands` (for example `gh auth token`
  when `GITHUB_TOKEN` is unset, run only when a server is actually used), and a bridge that
  registers tools as `<server>_<tool>` with `readOnlyHint` deciding whether the gate applies.
  Agent tool lists accept globs (`github_*`); a glob that matches nothing is skipped so a
  down server does not stop the agent. GitHub's hosted read-only server is the default entry
  and accepted the gh CLI's OAuth token in testing (28 tools; 8 exposed).
- `tasks/firstlook.py`: deterministic profile (column kinds, nulls, duplicates, outliers,
  text-held numbers and dates, case variants, correlated pairs, target inference, leakage
  suspects by one-to-one mapping, correlation and name hints), Markdown report, nbformat-4
  starter notebook written as plain JSON, and a model-written observations section whose
  numbers can only come from the profile. The `dataset-firstlook` agent has the profiler as a
  tool plus `run_python` for follow-ups.
- Lesson: keep MCP tool lists short. The GitHub server's full 28 read-only tools would add
  several thousand prompt tokens per step; 8 well-chosen ones keep qwen3:8b within 16k context.

### 4.4 Document pipeline (RAG)

1. Ingest a folder: Docling → markdown with headings, tables and page numbers.
   Also docx, pptx, html, md, txt.
2. Chunk by structure (heading-aware), roughly 500 to 800 tokens, small overlap.
   Prefix each chunk with `doc title > section path` (cheap contextual retrieval).
   Optional: a local small model writes a one-sentence context per chunk, free of charge.
3. Embed with bge-m3, store in LanceDB with the text indexed for BM25.
4. Query: hybrid search → fusion → rerank → top k chunks with `doc`, `page`, `section`.
5. Answer: the prompt requires `[doc p.N]` markers; a post-check rejects citations to
   chunks that were not retrieved.
6. Long-context mode: if the whole document fits the selected model's context, skip
   retrieval and pass it whole (Claude: 1M tokens; local: 32k to 128k). Threshold in config.
7. Eval: a golden question set per corpus; report retrieval hit rate and answer
   faithfulness per model profile.

### 4.5 Research pipeline (field watcher)

- `config/sources.yaml`: arXiv categories and queries (cs.AI, cs.MA, cs.SE for harnesses;
  ATM-specific queries), Semantic Scholar and OpenAlex queries, RSS feeds (EUROCONTROL,
  SESAR JU, FAA NextGen, ICAO newsroom, Anthropic, OpenAI, DeepMind, selected blogs),
  Hacker News, GitHub search for "built with" projects in aviation.
- Pipeline: collect over a lookback window → dedup against the seen-table (URL, DOI,
  title hash) → triage relevance against `memory/profile.md` with a small model →
  cluster by theme with the best available model → synthesise one paragraph, strongest
  sources and a "so what" line per cluster → write `digests/YYYY-MM-DD.md` → deliver
  (file now; email or Teams webhook later) → mark seen.
- Sub-topics (added 2027-01-01 at the user's request): a topic may carry `parent: <top-level
  id>`; sources stay attached to the two top-level topics and sub-topics inherit them. The
  triage prompt lists sub-topics under their parent and asks for the most specific id; the
  digest keeps the model themes as highlights (citing item numbers only) and lists every kept
  item once under topic → sub-topic, with "General" for items that fit the parent only and
  "Unsorted" for items the model left without a topic. One level only, by design.
- On-demand deep research: a question is decomposed into sub-questions, each searched
  and fetched, then synthesised with inline citations and a "confidence and gaps" section.
- Cost: with Claude, a weekly digest is typically cents to a few dollars. Local: free, slower.
- As built (Phase 2): `src/agentkit/watch/` holds `sources.py` (arXiv API, Semantic Scholar,
  OpenAlex, RSS/Atom via feedparser, Hacker News Algolia, GitHub search; parsers separated
  from fetching), `items.py` (dedupe keys: DOI > arXiv id > normalised URL > title hash),
  `seen.py` (SQLite seen-table plus a page cache), `triage.py` (batched 0-10 scoring, JSON
  parsed leniently, unparseable batches split once), `digest.py` (themes as JSON, item
  citations checked, Markdown render), `pipeline.py`, `research.py` (plan queries → ddgs web
  search + arXiv → trafilatura/PyMuPDF page text → cited brief with a gaps section), and
  `fetch.py`. Semantic Scholar is configured but disabled: anonymous calls are rate limited.
- Speed trick that matters locally: Ollama's OpenAI endpoint accepts `reasoning_effort`,
  and `"none"` switches Qwen3 thinking off (a trivial reply drops from 11 s to 0.2 s). The
  `effort` profile key maps to it. Two lessons from the first run: qwen3:4b with thinking
  off reasons in prose instead and never reaches the JSON, so triage replies are now
  constrained with a JSON schema (`response_format: json_schema`, with a fallback when a
  server rejects it); and 4b's judgement was poor (score 8 for an irrelevant paper), so
  triage defaults to qwen3:8b with thinking off, about 2.5 s per item, same model as the
  synthesis step so nothing is swapped in and out of memory.
- Memory: Ollama's defaults (4 parallel slots, several loaded models) put qwen3:4b at 10 GB
  and the 16 GB laptop into 17 GB of swap during the first run. The setup script now starts
  Ollama with `OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1`.

### 4.6 Memory

- `memory/profile.md`: interests, glossary (ATM terms, internal project names),
  preferences. Injected into every system prompt. Edited by hand or via `remember`.
- SQLite `seen` table for the watcher.
- `notes/`: saved summaries and paper notes, indexed into LanceDB, so the document
  agent can answer "what did I read about X in November".
- As built (Phase 4): `notes.py` (frontmatter, dated unique file names, listing with
  date/tag/type filters, best-effort indexing through the RAG service), `tasks/papernotes.py`
  (source resolution for arXiv ids and links, URLs and local files; arXiv API metadata; PDF or
  page text through the cached fetcher; head-and-tail trimming sized from the provider's context
  window; the note as JSON under a schema with a prose fallback; Markdown render with
  frontmatter), `tools/notes.py` (`save_note` now indexes, `write_paper_note`, `list_notes`),
  `tools/memory.py` (`remember` appends dated bullets under `# Remembered`, deduplicated, with a
  size warning; `forget` removes them; both ask first). The `assistant` agent can remember and
  forget; the `paper-notes` agent writes notes and recalls them through `list_notes` and
  `query_docs`. Notes and papers share one index, so doc-qa needs no change.

### 4.7 Evals and integration (as built, Phase 5)

- Suites under `evals/<name>/`: `doc-qa/questions.yaml` (retrieval, keyword and citation
  checks), `triage/cases.yaml` (items with the score range the user would give; scored by the
  digest's own `triage()`), and agent suites (`assistant`, `task-runner`, `dataset-firstlook`)
  whose cases are scripted inputs with deterministic checks (`expect_tools`, `expect_contains`,
  `expect_any`, `expect_regex`, `max_steps`, `expect_no_tools`). No judge model: the same checks
  run identically on every provider. `network: true` cases are skipped with `--offline`.
- `evals/matrix.py` runs every suite against every profile and writes a Markdown table plus
  JSON under `evals/reports/`: pass rate, seconds per case, token counts and estimated cost. One
  broken cell becomes an error entry, never a crashed run.
- `serve/core.py` holds one `Services` object (config, cached providers per profile, MCP
  connections, run logs) that both servers use. `serve/mcp_server.py` is a small stdio MCP server
  (protocol 2025-06-18, tools + resources) written against the same framing as the client in
  `mcp/`; `serve/openai_api.py` is a standard-library HTTP server where each agent is a model
  (`/v1/models`, `/v1/chat/completions` with streaming, `/health`, optional bearer token). Gated
  tools stay refused in these unattended modes unless the server is started with `--yes`.
- No UI was built: Open WebUI, LibreChat and Continue all speak the OpenAI API, and Claude Code,
  Claude Desktop and Cursor speak MCP, so the suite stays UI-independent as §3 intended.

## 5. The agents

| Agent | Purpose | Tools | Default profile | Local feasibility |
| --- | --- | --- | --- | --- |
| field-watcher | Weekly digest on configured topics; on-demand deep research | search_web, fetch_url, arxiv, semantic_scholar, openalex, rss, hn, github, save_note | claude (triage on local-small) | Good for collect, dedup and triage. Synthesis quality drops on 8B; acceptable for a digest. |
| doc-qa | Ask questions over a folder of documents with page citations; summarise one document | query_docs, read_file | local-agent | Excellent. Designed to run fully offline. |
| paper-notes | Turn a PDF or arXiv link into a fixed-template note (problem, method, data, results, limitations, relevance to ATM); recall what was read | write_paper_note, list_notes, query_docs, fetch_url, save_note | local-agent | Good. The note is a schema-constrained single call; long papers are trimmed to the context window. |
| task-runner | Multi-step tasks with tools: files, scripts, GitHub (read-only) via MCP | read_file, list_dir, search_files, write_file, run_python, pip_install, github_* | local-agent (claude when available) | Weakest locally. Tool count kept at 15; expect to hand-hold an 8B model. |
| dataset-firstlook | Profile a CSV or parquet: schema, nulls, distributions, leakage suspects, starter notebook; follow-ups in pandas | profile_dataset, run_python, read_file, list_dir | local-agent | Good: the profile is deterministic code and the model only interprets it or writes short pandas snippets. |

Each agent is one file under `config/agents/`, for example:

```yaml
name: doc-qa
profile: local-agent
tools: [query_docs, read_file]
max_steps: 6
system: |
  You answer questions strictly from retrieved passages. Cite every claim as [doc p.N].
  If the passages do not contain the answer, say so.
```

## 6. Local models on this machine (M2 Pro, 16 GB)

Budget about 10 to 11 GB for the model plus KV cache, leaving room for the OS, the
embedding model and the reranker. Sizes below are approximate at Q4_K_M quantisation.

| Role | Candidates | Approx. memory | Note |
| --- | --- | --- | --- |
| Agent and tool calling | Qwen3 8B, Llama 3.1 8B, Ministral 8B | 5 to 6 GB | Qwen3 8B has the strongest tool calling in this class as of mid-2026. |
| Fast triage and extraction | Qwen3 4B, Gemma 3 4B, Llama 3.2 3B | 2.5 to 3 GB | Used for relevance scoring and chunk context. |
| Summarisation-heavy | Gemma 3 12B | about 8 GB | Good prose, weaker tool calls. Short context only at 16 GB. |
| Embeddings | bge-m3, nomic-embed-text, Qwen3-Embedding-0.6B | 0.5 to 1.2 GB | bge-m3 is the default. |
| Reranker | bge-reranker-v2-m3 | about 1 GB | |

Not recommended at 16 GB: 14B models with long context, anything 20B and above,
30B mixture-of-experts models.

Runtimes: Ollama first (one install, OpenAI-compatible endpoint at `/v1`). LM Studio or
`mlx-lm` for a faster Apple-silicon backend later. llama.cpp server if fine control is
needed. All of them plug into the same `openai_compat` adapter.

Two caveats. Model recommendations age fast; check the Berkeley Function Calling
Leaderboard and similar before pinning a model. And if the company has a shared GPU
server, vLLM serving a 32B to 70B model through the same adapter changes the feasibility
column above substantially. Worth asking.

## 7. Repository layout

```
agent_template/
  PLAN.md
  README.md
  pyproject.toml              # uv-managed, Python 3.12
  config/
    models.yaml               # provider profiles, embeddings, reranker
    sources.yaml              # field-watcher sources
    agents/
      field-watcher.yaml
      doc-qa.yaml
      paper-notes.yaml
      task-runner.yaml
      dataset-firstlook.yaml
  src/agentkit/
    llm/        base.py, anthropic.py, openai_compat.py, text_tool_parser.py
    harness/    loop.py, registry.py, budget.py, context.py, confirm.py, runlog.py
    tools/      web.py, scholarly.py, feeds.py, files.py, python_exec.py, docs.py, notes.py
    rag/        ingest.py, chunk.py, embed.py, store.py, retrieve.py, cite.py
    agents/     loader.py, watcher.py, research.py
    memory/     profile.py, seen.py
    mcp/        server.py, client.py
    cli.py                    # agentkit chat | ask | ingest | watch | research | evals | runs
  memory/profile.md
  data/                       # gitignored: raw docs, lancedb/, agentkit.sqlite, cache/
  digests/
  notes/
  evals/                      # cases per agent, model-matrix runner
  tests/
  scripts/                    # launchd plist, cron line, ollama pull list
```

## 8. Roadmap

Effort is for one person working part-time on it.

| Phase | Deliverable | Done when |
| --- | --- | --- |
| 0. Scaffold (done) | uv project, config loader, both providers, `ping` tool, run logs | `agentkit chat --profile local-agent` answers and calls `ping` (passed with qwen3:8b and llama3.2). Claude profile wired, untested without credentials. |
| 1. doc-qa (done) | ingest, index, hybrid retrieval, rerank, cited answers, long-context mode, eval runner | Two arXiv ATM papers queryable offline with page citations; `agentkit evals run doc-qa` reports retrieval, keyword and citation rates per profile. |
| 2. field-watcher (done) | source adapters, dedup, triage, digest writer, launchd job, deep-research command | First weekly digest lands in `digests/`; a second run reports no repeats. Both verified 2026-12-31. |
| 3. task-runner and dataset-firstlook (done) | run_python sandbox, file tools, confirmation gate, MCP client to GitHub | A new CSV gets a first-look report and starter notebook; a GitHub issue can be read and summarised. Both verified 2026-12-31 with qwen3:8b. |
| 4. paper-notes and memory (done) | note template, notes indexed into RAG, `remember` tool | An arXiv link becomes a note that doc-qa can later find. Verified 2026-12-31 with qwen3:8b. |
| 5. Evals, MCP server, UI (done) | model matrix report, MCP server exposing agents, OpenAI-compatible API instead of a UI | A table shows pass rate, cost and latency per agent per profile; Claude Code or Open WebUI can call doc-qa through MCP. Verified 2027-01-01: matrix over five suites and two local models (28 min); MCP server driven by the suite's own client; API answered a chat completion with a tool call. |
| 5b. Watcher feedback and delivery, CI (done 2027-01-01) | `watch feedback` verdicts → triage calibration examples and eval cases; `deliver:` (notification, webhook, email); GitHub Actions running the unit tests | A verdict recorded today is quoted to the scorer on the next run and shows up as a case in `evals run triage`; the digest arrives as a notification; the badge is green. |
| 6. Smarter agents (done 2027-01-01) | skills loaded on demand; episodic memory with recall; plan and verify steps; conversation compaction; answer ratings that feed evals; escalation to a stronger profile | dataset-firstlook on qwen3:8b: 2 skills offered, 3 episodes recalled, plan written, verification passed, 57 s for the turn (no slower than before); 158 unit tests. |
| 7. Domain tools and depth (done 2027-01-01) | aviation-ops agent (METAR/TAF, station info, OpenSky traffic, units, great circle) with the station-brief skill and an eval suite; question-aware compression of oversized tool results; `research --rounds N` gap-driven deep research | Offline aviation cases pass on qwen3:8b; a 20 KB tool result reaches the model as a few hundred characters that answer the request; a two-round research brief lists the gaps it pursued. |
| 7b. Research quality and drift watch (done 2027-01-01) | Web search backend fallback with the reason reported; host preference lists (publishers first, mirrors last); abstract lookup by title when a page is blocked; cross-round dedupe by key; `evals matrix --notify` with a week-over-week diff and a launchd job for it | A blocked ResearchGate page yields the paper's abstract, not a snippet; the Sunday job notifies with pass rates and changes. |
| 8. Operations (done 2027-01-01) | Run fingerprints (agent, skills, memory, model build) in every log and matrix cell; `stats` over run logs; eval repeats with consistency and regression gates; prompt-injection suite plus the untrusted-content guard; log redaction and `prune` retention; secrets scan in CI and pre-commit; `release.sh` with CHANGELOG and tags; weekly operations summary in the matrix and its notification. Follow-up (2027-01-02): untrusted-content policy (a side-effecting tool after external content needs the plan or a human, `--yes` does not count), suspect-content detector, `fooled` accounting in the injection suite; plan and verify share the conversation's prompt cache; `local-fast` profile for thinking-off comparisons | A prompt or model change is visible in the fingerprint; the injection suite runs on qwen3:8b; v0.1.0 tagged with a matrix as its release note; the `-approved` injection cases pass on the policy alone. |
| Ongoing | Quarterly model refresh; Claude-off drill each release | Drill passes. |

## 9. The Claude-off drill

Run before each tagged release:

1. `export AGENT_PROVIDER=local`, disable the network.
2. `agentkit evals run --all`.
3. Every agent completes; scores may drop but nothing errors.
4. `grep -r "import anthropic" src/ | grep -v llm/anthropic.py` returns nothing.

If the company later blocks all cloud models, step 1 becomes the permanent default and
nothing else changes. If it instead offers a company-hosted model gateway, add a profile
pointing at it; no code changes.

## 10. Known environment issues

- The project lives under `~/Documents`, which is iCloud-synced. iCloud sets the macOS
  hidden flag on dot-folders; Python 3.12+ then skips the hidden `.pth` file of the
  editable install and `import agentkit` fails. Workaround: `chflags -R nohidden .venv`.
  Recommendation: move the repo to a non-synced folder such as `~/dev/`. iCloud also
  churns on `.venv`, `data/lancedb` and `.git`.
- A stale Hugging Face token in `~/.cache/huggingface/token` makes hub downloads fail;
  the reranker loader sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` unless `HF_TOKEN` is set.

## 11. Open questions

1. Digest delivery: file only, or also email or Teams?
2. Is there a company GPU or model gateway already? It changes which agents can go local.
3. Which MCP connectors are permitted (GitHub, Jira, Confluence, Drive)?
4. Additional ATM sources beyond EUROCONTROL, SESAR JU, FAA, ICAO, ATM Seminar, DASC?
5. Can Ollama (or LM Studio) be installed on the work laptop?
