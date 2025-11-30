#!/usr/bin/env bash
set -eu

# Simple server launcher that runs uvicorn under nohup and writes log/pid
# Usage: ./scripts/run-server.sh [--reload]

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT_DIR/.venv/bin/python"
LOGFILE="/private/tmp/upsc-uvicorn.log"
PIDFILE="/private/tmp/upsc-uvicorn.pid"

RELOAD_FLAG=""
if [ "${1:-}" = "--reload" ]; then
  RELOAD_FLAG="--reload"
fi

echo "Starting uvicorn (nohup). Logs -> $LOGFILE, PID -> $PIDFILE"
nohup "$PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 $RELOAD_FLAG > "$LOGFILE" 2>&1 &
echo $! > "$PIDFILE"
disown
echo "Started (PID $(cat $PIDFILE))."
