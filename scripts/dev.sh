#!/usr/bin/env bash
# Start the API. Optionally also start the Next.js dev server (DEV_WEB=1).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${LISAN_API__PORT:-8000}"
DATA_DIR="${LISAN_STORAGE__DATA_DIR:-$ROOT/.lisan-dev-data}"
mkdir -p "$DATA_DIR"

export LISAN_STORAGE__DATA_DIR="$DATA_DIR"
export LISAN_API__PORT="$PORT"

echo "==> API on http://127.0.0.1:${PORT}  (data: ${DATA_DIR})"
"$ROOT/.venv/bin/lisan" serve --port "$PORT" &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
  if [[ -n "${WEB_PID:-}" ]]; then
    kill "$WEB_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${DEV_WEB:-0}" == "1" ]]; then
  echo "==> Next.js on http://localhost:3000"
  (cd "$ROOT/apps/web" && npm run dev) &
  WEB_PID=$!
fi

wait
