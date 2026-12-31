# agentkit

A provider-agnostic, local-first agent suite. Claude is one swappable provider;
every agent also runs on local open-weight models through Ollama or any
OpenAI-compatible server. See `PLAN.md` for the design and roadmap.

## Setup

```bash
uv sync                          # creates .venv with Python 3.12 and installs agentkit
cp .env.example .env             # optional: local overrides

# Local models (one-time; ~8 GB of downloads)
bash scripts/ollama_setup.sh

# Claude (pick one)
ant auth login                   # browser sign-in to a Claude Console account, no key to manage
export ANTHROPIC_API_KEY=...     # or a key, e.g. for CI
```

## Use

```bash
uv run agentkit doctor                                   # config, credentials, local servers
uv run agentkit profiles                                 # model profiles
uv run agentkit chat --profile local-agent -v            # interactive, local model
uv run agentkit chat --profile claude --once "Call ping" # one message, Claude
uv run agentkit runs                                     # recent run logs
uv run agentkit runs --show runs/2026-12-31/assistant-....jsonl
```

Profile precedence: `--profile` flag, then `AGENT_PROVIDER` env var, then the
agent file, then `default_profile` in `config/models.yaml`.

## Layout

```
config/models.yaml        provider profiles (anthropic | openai_compat)
config/agents/*.yaml      one agent per file: prompt, tools, profile, max_steps
memory/profile.md         injected into every system prompt
src/agentkit/llm/         Provider protocol + adapters (anthropic.py, openai_compat.py)
src/agentkit/harness/     loop, tool registry, run logs
src/agentkit/tools/       tools as typed Python functions
runs/                     JSONL logs per run (gitignored)
```

## Claude-off drill

```bash
AGENT_PROVIDER=local-agent uv run agentkit chat --once "Call ping and report the result"
grep -rn "import anthropic" src/ | grep -v "llm/anthropic.py"   # must print nothing
```

## Tests

```bash
uv run pytest
```
