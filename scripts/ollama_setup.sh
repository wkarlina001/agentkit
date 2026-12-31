#!/usr/bin/env bash
# Install Ollama (macOS/Homebrew), start it with a larger context window, pull the models
# used by the local-* profiles in config/models.yaml.
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "installing ollama via homebrew"
  brew install ollama
fi

if ! curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "starting ollama server (context length 16384)"
  OLLAMA_CONTEXT_LENGTH=16384 nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 20); do
    curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
fi

ollama pull qwen3:8b      # agent / answering model (local-agent profile)
ollama pull qwen3:4b      # fast triage model (local-small profile)
ollama pull bge-m3        # embeddings for the document index
ollama list
