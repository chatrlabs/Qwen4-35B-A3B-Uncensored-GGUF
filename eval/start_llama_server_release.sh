#!/usr/bin/env bash
# Start llama-server for release evals. Usage:
#   start_llama_server_release.sh <gpus> <port> <model> <mmproj|""> <log> <pidfile> [ctx]
set -u
GPU="$1"; PORT="$2"; MODEL="$3"; MMPROJ="$4"; LOG="$5"; PIDFILE="$6"; CTX="${7:-8192}"
BIN="${LLAMA_SERVER_BIN:-llama-server}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="$GPU"
if [ -f "$PIDFILE" ]; then
  OLD=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
    kill "$OLD" 2>/dev/null || true
    sleep 1
  fi
fi
ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -ngl 99 -c "$CTX" --parallel "${LLAMA_PARALLEL:-8}" --jinja)
if [ -n "$MMPROJ" ]; then
  ARGS+=(--mmproj "$MMPROJ" --image-min-tokens "${IMAGE_MIN:-1024}" --image-max-tokens "${IMAGE_MAX:-4096}")
fi
if [ -n "${LLAMA_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA=(${LLAMA_EXTRA_ARGS})
  ARGS+=("${EXTRA[@]}")
fi
setsid "$BIN" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"
for i in $(seq 1 600); do
  if curl -s "http://127.0.0.1:${PORT}/health" | grep -q '"status":"ok"'; then
    echo "READY pid=$PID port=$PORT gpu=$GPU"
    if [ -f "$HERE/warm_ple.py" ] && command -v python3 >/dev/null 2>&1; then
      echo "[$(date -u +%FT%TZ)] warming PLE page cache for $MODEL"
      python3 "$HERE/warm_ple.py" "$MODEL" 2>&1 | tail -n 3 || true
      echo "[$(date -u +%FT%TZ)] PLE warm done"
    fi
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "DIED pid=$PID"
    tail -25 "$LOG"
    exit 1
  fi
  sleep 2
done
echo "TIMEOUT pid=$PID"
tail -25 "$LOG"
exit 1
