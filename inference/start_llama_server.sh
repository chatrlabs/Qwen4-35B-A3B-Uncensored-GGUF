#!/usr/bin/env bash
# Start a local llama.cpp OpenAI-compatible server for Qwen4-35B-A3B Uncensored.
# Usage: ./start_llama_server.sh [MODEL_GGUF] [MMPROJ_GGUF]
set -euo pipefail
MODEL="${1:-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf}"
MMPROJ="${2:-mmproj-Qwen4-35B-A3B-BF16.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
BIN="${LLAMA_SERVER_BIN:-llama-server}"
ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -ngl 99 -c "$CTX" --parallel "${LLAMA_PARALLEL:-1}" --jinja --lazy-mode off)
if [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ]; then ARGS+=(--mmproj "$MMPROJ"); fi
exec "$BIN" "${ARGS[@]}"
