#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${CODEX_TG_REPO:-}"
if [[ -z "$REPO_ROOT" ]]; then
  if command -v git >/dev/null 2>&1 && git -C "$PWD" rev-parse --show-toplevel >/dev/null 2>&1; then
    REPO_ROOT="$(git -C "$PWD" rev-parse --show-toplevel)"
  elif command -v git >/dev/null 2>&1 && git -C "$SCRIPT_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
    REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
  else
    REPO_ROOT="$(cd "$PWD" && pwd)"
  fi
fi

CONFIG_PATH="${CODEX_TG_CONFIG:-$REPO_ROOT/.codex/telegram_bridge.json}"
PID_PATH="$REPO_ROOT/.codex/telegram_bridge.pid"
LOG_PATH="$REPO_ROOT/.codex/telegram_bridge.log"

cmd="${1:-}"

TOKEN_PATH="$REPO_ROOT/.codex/telegram_bridge.token"

ensure_requests() {
  if ! python3 -c "import requests" >/dev/null 2>&1; then
    echo "Missing Python dependency: requests"
    echo "Fix: pip install -r requirements.txt (or install requests in your env)"
    exit 2
  fi
}

ensure_token() {
  if [[ -n "${CODEX_TG_BOT_TOKEN:-}" ]]; then
    return 0
  fi
  if [[ -f "$TOKEN_PATH" ]]; then
    CODEX_TG_BOT_TOKEN="$(cat "$TOKEN_PATH" | tr -d '\r\n')"
    export CODEX_TG_BOT_TOKEN
  fi
  if [[ -z "${CODEX_TG_BOT_TOKEN:-}" ]]; then
    echo "Enter Telegram bot token (from @BotFather). It will be saved to: $TOKEN_PATH"
    read -r -s CODEX_TG_BOT_TOKEN
    echo ""
    if [[ -z "${CODEX_TG_BOT_TOKEN:-}" ]]; then
      echo "Empty token."
      exit 2
    fi
    mkdir -p "$REPO_ROOT/.codex"
    umask 077
    printf "%s\n" "$CODEX_TG_BOT_TOKEN" >"$TOKEN_PATH"
    chmod 600 "$TOKEN_PATH" 2>/dev/null || true
    export CODEX_TG_BOT_TOKEN
  fi
}

ensure_config() {
  if [[ -f "$CONFIG_PATH" ]]; then
    return 0
  fi
  python3 "$SCRIPT_DIR/codex_telegram_bridge.py" --repo "$REPO_ROOT" --config "$CONFIG_PATH" init
}

run_foreground() {
  mkdir -p "$REPO_ROOT/.codex"
  exec python3 "$SCRIPT_DIR/codex_telegram_bridge.py" --repo "$REPO_ROOT" --config "$CONFIG_PATH" run
}

run_once() {
  mkdir -p "$REPO_ROOT/.codex"
  ensure_requests
  ensure_token
  ensure_config
  echo "Next (in Telegram): send /bind"
  exec python3 "$SCRIPT_DIR/codex_telegram_bridge.py" --repo "$REPO_ROOT" --config "$CONFIG_PATH" run
}

start() {
  if [[ -f "$PID_PATH" ]] && kill -0 "$(cat "$PID_PATH")" 2>/dev/null; then
    echo "Already running (pid $(cat "$PID_PATH"))."
    exit 0
  fi
  mkdir -p "$REPO_ROOT/.codex"
  nohup python3 "$SCRIPT_DIR/codex_telegram_bridge.py" --repo "$REPO_ROOT" --config "$CONFIG_PATH" run \
    >>"$LOG_PATH" 2>&1 &
  echo $! >"$PID_PATH"
  echo "Started (pid $!). Logs: $LOG_PATH"
}

stop() {
  if [[ -f "$PID_PATH" ]]; then
    pid="$(cat "$PID_PATH")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_PATH"
    echo "Stopped."
    exit 0
  fi
  echo "Not running."
}

status() {
  if [[ -f "$PID_PATH" ]] && kill -0 "$(cat "$PID_PATH")" 2>/dev/null; then
    echo "Running (pid $(cat "$PID_PATH"))."
  else
    echo "Not running."
  fi
  echo "Config: $CONFIG_PATH"
  echo "Log: $LOG_PATH"
}

case "$cmd" in
  once) run_once ;;
  run) run_foreground ;;
  start) start ;;
  stop) stop ;;
  restart) stop || true; start ;;
  status|"") status ;;
  init) python3 "$SCRIPT_DIR/codex_telegram_bridge.py" --repo "$REPO_ROOT" --config "$CONFIG_PATH" init ;;
  *) echo "Usage: $0 [once|init|run|start|stop|restart|status]"; exit 2 ;;
esac
