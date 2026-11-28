#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: ./tools/workbench.sh [--host 127.0.0.1] [--port 8765]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$ROOT/build/bindings/node/assistvoxflow_node.node" && ! -f "$ROOT/build/assistvoxflow_node.node" ]]; then
  echo "[workbench] Building native library & Node.js N-API addon..."
  make build
fi

if [[ ! -d "$ROOT/tools/workbench/web/node_modules" ]]; then
  echo "[workbench] Installing Web UI dependencies..."
  npm --prefix "$ROOT/tools/workbench/web" ci
fi

if [[ ! -f "$ROOT/tools/workbench/web/dist/index.html" ]]; then
  echo "[workbench] Building Web UI..."
  npm --prefix "$ROOT/tools/workbench/web" run build
fi

if [[ ! -d "$ROOT/tools/workbench/server/node_modules" ]]; then
  echo "[workbench] Installing Node.js server dependencies..."
  npm --prefix "$ROOT/tools/workbench/server" ci
fi

echo "[workbench] Building TypeScript server..."
npm --prefix "$ROOT/tools/workbench/server" run build >/dev/null

echo "[workbench] Starting AssistVoxFlow Workbench at http://${HOST}:${PORT}"
exec env -u VK_LOADER_DRIVERS_DISABLE HOST="$HOST" PORT="$PORT" node "$ROOT/tools/workbench/server/dist/index.js"
