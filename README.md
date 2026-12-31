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

If Ollama was installed by the script it is started with a 16k context window.
If you start it yourself, use `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`.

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

## Layout

```
config/models.yaml        provider profiles, embeddings, reranker, rag settings
config/agents/*.yaml      one agent per file: prompt, tools, profile, max_steps
memory/profile.md         injected into every system prompt
evals/doc-qa/             questions.yaml; reports land in evals/reports/
src/agentkit/llm/         Provider protocol + adapters (anthropic.py, openai_compat.py)
src/agentkit/harness/     loop, tool registry, run logs
src/agentkit/tools/       tools as typed Python functions (basic, docs)
src/agentkit/rag/         parse, chunk, embed, store, retrieve, rerank, answer, ingest
src/agentkit/evals/       eval runners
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
  or set `reranker.backend: none` to skip reranking.

## Tests

```bash
uv run pytest -p no:warnings
```
