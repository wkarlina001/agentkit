#!/usr/bin/env bash
# Install Ollama (macOS/Homebrew), start it with a larger context window, pull the models
# used by the local-* profiles in config/models.yaml.
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "installing ollama via homebrew"
  brew install ollama
fi

# Memory matters on a 16 GB machine: Ollama's default of 4 parallel slots at a 16k context
# multiplies the KV cache by 4 (about 7 GB for qwen3:4b, 10 GB with the weights) and it keeps
# several models loaded. One slot and one loaded model keep the server near 4 to 7 GB.
# With `brew services`, put these in ~/Library/LaunchAgents/homebrew.mxcl.ollama.plist or run
# `launchctl setenv OLLAMA_NUM_PARALLEL 1` (and the others) before starting the service.
if ! curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "starting ollama server (context 16384, 1 parallel slot, 1 loaded model)"
  mkdir -p "$HOME/.ollama/logs"
  OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=10m \
    nohup ollama serve >"$HOME/.ollama/logs/serve-agentkit.log" 2>&1 &
  for _ in $(seq 1 20); do
    curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
fi

ollama pull qwen3:8b      # agent / answering model (local-agent profile)
ollama pull qwen3:4b      # fast triage model (local-small profile)
ollama pull bge-m3        # embeddings for the document index
ollama list
