#!/usr/bin/env bash
set -euo pipefail

# Allow opt-in selftest flag without changing default startup behavior.
SELFTEST=0
CLOUDTEST=0
KANBANTEST=0
if [[ "${1:-}" == "selftest" ]]; then
  SELFTEST=1
  export MCP_SELFTEST_ON_START=1
  echo "[selftest] MCP_SELFTEST_ON_START=1"
  shift
fi
if [[ "${1:-}" == "cloudtest" ]]; then
  CLOUDTEST=1
  echo "[cloudtest] starting end-to-end cloud run"
  shift
fi
if [[ "${1:-}" == "kanbantest" ]]; then
  KANBANTEST=1
  export MCP_KANBAN_TEST_ON_START=1
  echo "[kanbantest] MCP_KANBAN_TEST_ON_START=1"
  shift
fi

# ====== EDIT THESE IF YOUR PATHS DIFFER ======
THESIS_ROOT="/Users/jerry/Desktop/THThesis"
SERVER_PY="$THESIS_ROOT/thesis_mcp_server.py"
VENV_PY="$THESIS_ROOT/.venv/bin/python"

export MCP_THESIS_DIR="$THESIS_ROOT/Thesis"
export MCP_THTHESIS_DIR="$THESIS_ROOT"
export MCP_CODEX_ENV_ID="${MCP_CODEX_ENV_ID:-THThesis}"
# Auto git commit & push after each job completes (opt-out: export MCP_AUTO_GIT_PUSH=0).
export MCP_AUTO_GIT_PUSH="${MCP_AUTO_GIT_PUSH:-1}"
export MCP_CLOUD_RESULT_MODE="${MCP_CLOUD_RESULT_MODE:-local}"
export MCP_CLOUD_WATCHDOG_POLL_SECONDS="${MCP_CLOUD_WATCHDOG_POLL_SECONDS:-60}"
export MCP_CLOUD_TIMEOUT_SECONDS="${MCP_CLOUD_TIMEOUT_SECONDS:-60}"
export MCP_CLOUD_CALLBACK_TIMEOUT_SECONDS="${MCP_CLOUD_CALLBACK_TIMEOUT_SECONDS:-900}"
export MCP_CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS="${MCP_CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS:-60}"
export MCP_CLOUD_LOCAL_DIFF_TIMEOUT_SECONDS="${MCP_CLOUD_LOCAL_DIFF_TIMEOUT_SECONDS:-60}"
export MCP_CLOUD_LOCAL_APPLY_TIMEOUT_SECONDS="${MCP_CLOUD_LOCAL_APPLY_TIMEOUT_SECONDS:-60}"
export MCP_CLI_TIMEOUT_SECONDS="${MCP_CLI_TIMEOUT_SECONDS:-60}"
export MCP_WATCHDOG_HEARTBEAT_SECONDS="${MCP_WATCHDOG_HEARTBEAT_SECONDS:-60}"
MCP_CALLBACK_PORT="${MCP_CALLBACK_PORT:-3334}"
export MCP_CALLBACK_PORT
CALLBACK_TUNNEL="${MCP_CALLBACK_TUNNEL:-}"
USE_CALLBACK_TUNNEL=1
if [[ "$MCP_CLOUD_RESULT_MODE" == "local" ]]; then
  USE_CALLBACK_TUNNEL=0
  CALLBACK_TUNNEL="none"
fi
if [[ -z "$CALLBACK_TUNNEL" ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    CALLBACK_TUNNEL="cloudflared"
  else
    CALLBACK_TUNNEL="ngrok"
  fi
fi

# Ensure codex binary is discoverable when launched via mcp-proxy.
# Prefer: PATH, then Cursor extensions, then VS Code extensions.
CODEX_BIN="${CODEX_BIN:-}"
if [[ -z "$CODEX_BIN" ]]; then
  if command -v codex >/dev/null 2>&1; then
    CODEX_BIN="$(command -v codex)"
  else
    for candidate in \
      "$HOME/Library/Application Support/Cursor/extensions/openai.chatgpt-"*/bin/*/codex \
      "$HOME"/.vscode/extensions/openai.chatgpt-*/bin/*/codex; do
      if [[ -x "$candidate" ]]; then
        CODEX_BIN="$candidate"
        break
      fi
    done
  fi
fi
if [[ -n "$CODEX_BIN" ]]; then
  export CODEX_BIN
  export PATH="$(dirname "$CODEX_BIN"):$PATH"
fi

PORT="${PORT:-3333}"
if [[ -n "${1:-}" && "${1}" =~ ^[0-9]+$ ]]; then
  PORT="${1}"
fi
NGROK_DOMAIN="${NGROK_DOMAIN:-dove-causal-reliably.ngrok-free.app}"
# ============================================

free_port() {
  local port="$1"
  local pids
  pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
  if [[ -n "$pids" ]]; then
    echo "[cleanup] freeing port $port (pids: $pids)"
    kill $pids 2>/dev/null || true
    sleep 1
    pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
      kill -9 $pids 2>/dev/null || true
    fi
  fi
}

free_ngrok_agent() {
  if pgrep -f "[n]grok" >/dev/null 2>&1; then
    echo "[cleanup] stopping existing ngrok agent(s)"
    pkill ngrok 2>/dev/null || true
    sleep 1
    pkill -9 ngrok 2>/dev/null || true
  fi
}

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1"; exit 1; }; }

need mcp-proxy
need ngrok
need python3
need lsof

cloudtest_e2e() {
  MCP_CODEX_ENV_ID="${MCP_CODEX_ENV_ID:-THThesis}" MCP_TOKEN="${MCP_TOKEN:-}" "$VENV_PY" - <<'PY'
import json
import os
import selectors
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

THESIS_ROOT = Path("/Users/jerry/Desktop/THThesis")
CALLBACK_LOCAL = "http://127.0.0.1:3334/codex/callback"


def log(msg):
    print(msg, flush=True)


def get_authtoken_line() -> str:
    env_token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if env_token:
        return f"authtoken: {env_token}"
    paths = [
        Path.home() / ".config/ngrok/ngrok.yml",
        Path.home() / "Library/Application Support/ngrok/ngrok.yml",
        Path.home() / ".ngrok2/ngrok.yml",
    ]
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.lstrip()
            if stripped.startswith("authtoken:"):
                return stripped.strip()
    return ""


def start_ngrok(port: int, callback_port: int) -> tuple[subprocess.Popen, str]:
    authtoken_line = get_authtoken_line()
    if not authtoken_line:
        raise RuntimeError(
            "Missing ngrok authtoken. Run: ngrok config add-authtoken <token> OR export NGROK_AUTHTOKEN=..."
        )
    cfg_path = Path("/tmp/thesis-ngrok.yml")
    cfg_path.write_text(
        "\n".join(
            [
                'version: "2"',
                authtoken_line,
                "tunnels:",
                "  mcp:",
                "    proto: http",
                f"    addr: 127.0.0.1:{port}",
                "    domain: dove-causal-reliably.ngrok-free.app",
                "  callback:",
                "    proto: http",
                f"    addr: 127.0.0.1:{callback_port}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log("starting ngrok")
    proc = subprocess.Popen(
        ["ngrok", "start", "--all", "--config", str(cfg_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2)
    if proc.poll() is not None:
        raise RuntimeError("ngrok failed to start (check authtoken / verification).")

    callback_url = ""
    for _ in range(60):
        try:
            data = json.loads(
                urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels").read()
            )
        except Exception:
            time.sleep(0.5)
            continue
        for t in data.get("tunnels", []):
            pub = t.get("public_url", "")
            addr = (t.get("config", {}) or {}).get("addr", "")
            if str(addr).endswith(f":{callback_port}"):
                callback_url = pub
                break
        if callback_url:
            break
        time.sleep(0.5)
    if not callback_url:
        proc.terminate()
        raise RuntimeError("Failed to discover callback public URL from ngrok API")
    return proc, f"{callback_url}/codex/callback"


def start_server(callback_url: str) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "MCP_THESIS_DIR": str(THESIS_ROOT / "Thesis"),
            "MCP_THTHESIS_DIR": str(THESIS_ROOT),
            "MCP_CALLBACK_URL": callback_url,
            "MCP_CODEX_ENV_ID": os.environ.get("MCP_CODEX_ENV_ID", "THThesis"),
            "MCP_TOKEN": os.environ.get("MCP_TOKEN", ""),
            "PYTHONWARNINGS": "ignore",
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    proc = subprocess.Popen(
        [str(THESIS_ROOT / "venv" / "bin" / "python"), str(THESIS_ROOT / "thesis_mcp_server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return proc


def read_response(proc: subprocess.Popen, req_id: int, timeout: float = 10.0):
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    end = time.time() + timeout
    while time.time() < end:
        events = sel.select(timeout=0.5)
        for key, _ in events:
            line = key.fileobj.readline()
            if not line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == req_id:
                return msg
    raise TimeoutError(f"Timeout waiting for response id={req_id}")


def send_request(proc: subprocess.Popen, req_id: int, method: str, params: dict):
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    return read_response(proc, req_id)


def wait_for_task_url(job_id: str, timeout: float = 60.0) -> str:
    log_path = THESIS_ROOT / "results" / job_id / "cloud" / "risk_analysis_stdout.log"
    end = time.time() + timeout
    while time.time() < end:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="ignore").strip()
            if text.startswith("https://"):
                return text
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for codex cloud task URL")


def wait_for_ready(task_url: str, timeout: float = 180.0) -> str:
    task_id = task_url.rstrip("/").split("/")[-1]
    end = time.time() + timeout
    while time.time() < end:
        proc = subprocess.run(
            ["codex", "cloud", "status", task_id],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and "READY" in proc.stdout:
            return proc.stdout.strip()
        time.sleep(2)
    raise TimeoutError("Timed out waiting for codex cloud task READY")


def post_callback(job_id: str, task_url: str):
    payload = {
        "job_id": job_id,
        "subtask": "risk_analysis",
        "status": "success",
        "content": {
            "summary": "codex cloud task complete",
            "details": f"task_url: {task_url}",
            "artifacts": [task_url],
        },
    }
    body = json.dumps(payload).encode("utf-8")
    token = os.environ.get("MCP_TOKEN", "")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-MCP-TOKEN"] = token
    req = urllib.request.Request(CALLBACK_LOCAL, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError(f"callback status {resp.status}")


ngrok_proc = None
server_proc = None
try:
    ngrok_proc, cb_url = start_ngrok(3333, 3334)
    log(f"callback_url={cb_url}")
    server_proc = start_server(cb_url)

    init = send_request(
        server_proc,
        1,
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "manual", "version": "0.1"},
        },
    )
    log("initialized")
    notif = {"jsonrpc": "2.0", "method": "initialized", "params": {}}
    server_proc.stdin.write(json.dumps(notif) + "\n")
    server_proc.stdin.flush()

    create = send_request(
        server_proc,
        2,
        "tools/call",
        {"name": "create_job", "arguments": {"intent": "codex cloud smoke test", "job_type": "experiment"}},
    )
    job_id = create.get("result", {}).get("structuredContent", {}).get("job_id")
    if not job_id:
        raise RuntimeError(f"create_job failed: {create}")
    log(f"job_id={job_id}")

    send_request(
        server_proc,
        3,
        "tools/call",
        {"name": "submit_job", "arguments": {"job_id": job_id, "start_cloud": True, "cli_args": []}},
    )
    log("submitted")

    task_url = wait_for_task_url(job_id)
    log(f"task_url={task_url}")
    status_text = wait_for_ready(task_url)
    log(status_text)

    post_callback(job_id, task_url)
    log("callback posted")

    res = send_request(
        server_proc,
        4,
        "tools/call",
        {"name": "get_job", "arguments": {"job_id": job_id}},
    )
    payload = res.get("result", {}).get("structuredContent", {})
    log(f"final_status={payload.get('status')}")
    log(f"observations={payload.get('observations')}")
finally:
    if server_proc is not None:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except Exception:
            server_proc.kill()
    if ngrok_proc is not None:
        ngrok_proc.terminate()
        try:
            ngrok_proc.wait(timeout=5)
        except Exception:
            ngrok_proc.kill()
PY
}

if [[ ! -x "$VENV_PY" ]]; then
  echo "Venv python not found at: $VENV_PY"
  echo "Create it with: cd \"$THESIS_ROOT\" && /opt/homebrew/bin/python3 -m venv .venv"
  exit 1
fi

free_port "$PORT"
free_port "${MCP_CALLBACK_PORT:-3334}"
free_ngrok_agent

if [[ "$CLOUDTEST" -eq 1 ]]; then
  cloudtest_e2e
  exit 0
fi

cleanup() {
  echo
  echo "Stopping..."
  kill "$PROXY_PID" 2>/dev/null || true
  kill "$NGROK_PID" 2>/dev/null || true
  if [[ -n "${CLOUDFLARED_PID:-}" ]]; then
    kill "$CLOUDFLARED_PID" 2>/dev/null || true
  fi
  wait "$PROXY_PID" 2>/dev/null || true
  wait "$NGROK_PID" 2>/dev/null || true
  if [[ -n "${CLOUDFLARED_PID:-}" ]]; then
    wait "$CLOUDFLARED_PID" 2>/dev/null || true
  fi
  exit 0
}
trap cleanup INT TERM

if [[ "$USE_CALLBACK_TUNNEL" -eq 1 && "$CALLBACK_TUNNEL" == "ngrok" ]]; then
  echo "[2/3] Starting ngrok agent with 2 tunnels (mcp + callback) ..."
else
  echo "[2/3] Starting ngrok agent for mcp tunnel ..."
fi
NGROK_CFG_DIR="${NGROK_CFG_DIR:-/tmp}"
NGROK_CFG_PATH="${NGROK_CFG_DIR}/thesis-ngrok.yml"
mkdir -p "$NGROK_CFG_DIR"
# Preserve existing ngrok authtoken when using a temporary config file
AUTHTOKEN_LINE=""
if [[ -n "${NGROK_AUTHTOKEN:-}" ]]; then
  AUTHTOKEN_LINE="authtoken: ${NGROK_AUTHTOKEN}"
else
  for p in "$HOME/.config/ngrok/ngrok.yml" "$HOME/Library/Application Support/ngrok/ngrok.yml" "$HOME/.ngrok2/ngrok.yml"; do
    if [[ -f "$p" ]]; then
      t="$(grep -E '^[[:space:]]*authtoken:[[:space:]]*' "$p" | head -n 1 | sed -E 's/^[[:space:]]*//' | tr -d '\r' || true)"
      if [[ -n "$t" ]]; then
        AUTHTOKEN_LINE="$t"
        break
      fi
    fi
  done
fi
if [[ -z "$AUTHTOKEN_LINE" ]]; then
  echo "Missing ngrok authtoken. Run: ngrok config add-authtoken <token> OR export NGROK_AUTHTOKEN=..."
  exit 1
fi
cat >"$NGROK_CFG_PATH" <<EOF
version: "2"
${AUTHTOKEN_LINE}
tunnels:
  mcp:
    proto: http
    addr: 127.0.0.1:${PORT}
    domain: dove-causal-reliably.ngrok-free.app
EOF
if [[ "$CALLBACK_TUNNEL" == "ngrok" ]]; then
  cat >>"$NGROK_CFG_PATH" <<EOF
  callback:
    proto: http
    addr: 127.0.0.1:${MCP_CALLBACK_PORT}
EOF
fi

ngrok start --all --config "$NGROK_CFG_PATH" >/dev/null &
NGROK_PID=$!

sleep 2
if ! kill -0 "$NGROK_PID" 2>/dev/null; then
  echo "ngrok failed to start (check authtoken / verification)."
  exit 1
fi
CB_PUBLIC_URL=""
if [[ "$USE_CALLBACK_TUNNEL" -eq 1 && "$CALLBACK_TUNNEL" == "ngrok" ]]; then
CB_PUBLIC_URL="$(python3 - <<'PY'
import json, os, urllib.request
j = json.loads(urllib.request.urlopen('http://127.0.0.1:4040/api/tunnels').read())
scheme = os.environ.get('MCP_CALLBACK_SCHEME', 'http').strip().lower()

def find_by_scheme(target):
    for t in j.get('tunnels', []):
        pub = t.get('public_url','')
        addr = (t.get('config', {}) or {}).get('addr','')
        if addr.endswith(':3334') and pub.startswith(target + '://'):
            return pub
    return ''

pub = find_by_scheme(scheme)
if not pub:
    other = 'https' if scheme == 'http' else 'http'
    pub = find_by_scheme(other)
if not pub:
    for t in j.get('tunnels', []):
        pub = t.get('public_url','')
        addr = (t.get('config', {}) or {}).get('addr','')
        if addr.endswith(':3334'):
            break
if not pub:
    print('')
else:
    if scheme == 'http' and pub.startswith('https://'):
        pub = 'http://' + pub[len('https://'):]
    print(pub)
PY
)"
elif [[ "$USE_CALLBACK_TUNNEL" -eq 1 ]]; then
  CLOUDFLARED_LOG="${CLOUDFLARED_LOG:-/tmp/thesis-cloudflared.log}"
  : >"$CLOUDFLARED_LOG"
  cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${MCP_CALLBACK_PORT}" >"$CLOUDFLARED_LOG" 2>&1 &
  CLOUDFLARED_PID=$!
  for _ in $(seq 1 40); do
    CB_PUBLIC_URL="$(grep -Eo 'https://[a-z0-9.-]*trycloudflare.com' "$CLOUDFLARED_LOG" | head -n 1 || true)"
    if [[ -n "$CB_PUBLIC_URL" ]]; then
      break
    fi
    sleep 0.5
  done
fi
if [[ "$USE_CALLBACK_TUNNEL" -eq 1 ]]; then
  if [[ -z "$CB_PUBLIC_URL" ]]; then
    if [[ "$CALLBACK_TUNNEL" == "ngrok" ]]; then
      echo "Failed to discover callback public URL from ngrok API (http://127.0.0.1:4040/api/tunnels)."
      echo "Make sure no other ngrok instance is running (pkill ngrok) and port 4040 is available."
    else
      echo "Failed to discover callback public URL from cloudflared logs."
    fi
    exit 1
  fi
  export MCP_CALLBACK_URL="${CB_PUBLIC_URL}/codex/callback"
else
  export MCP_CALLBACK_URL="http://127.0.0.1:${MCP_CALLBACK_PORT}/codex/callback"
fi

echo "[1/3] Starting mcp-proxy on port $PORT ..."
mcp-proxy --port "$PORT" --pass-environment "$VENV_PY" "$SERVER_PY" &
PROXY_PID=$!

# Give uvicorn a moment
sleep 1

echo "[3/3] MCP Server URL:"
echo "https://$NGROK_DOMAIN/sse"
echo "Callback URL:"
if [[ "$USE_CALLBACK_TUNNEL" -eq 1 ]]; then
  echo "$MCP_CALLBACK_URL"
else
  echo "(local mode; no callback tunnel)"
fi
echo
echo "Keep this terminal open. Press Ctrl+C to stop."

if [[ "$SELFTEST" -eq 1 ]]; then
  echo "[selftest] waiting for server selftest result in .codex/mcp_server.log ..."
  LOG_FILE="/Users/jerry/Desktop/THThesis/.codex/mcp_server.log"
  for i in $(seq 1 15); do
    if [[ -f "$LOG_FILE" ]] && grep -q "\[SELFTEST\] OK" "$LOG_FILE"; then
      line="$(grep "\[SELFTEST\] OK" "$LOG_FILE" | tail -n 1)"
      echo "$line"
      echo "[selftest] OK"
      cleanup
      break
    fi
    sleep 1
  done
  if ! [[ -f "$LOG_FILE" ]] || ! grep -q "\[SELFTEST\] OK" "$LOG_FILE"; then
    echo "[selftest] FAIL: did not observe '[SELFTEST] OK' in $LOG_FILE"
    if [[ -f "$LOG_FILE" ]]; then
      echo "[selftest] last 80 log lines:"
      tail -n 80 "$LOG_FILE" || true
    fi
    exit 1
  fi
fi

# Wait for background jobs so Ctrl+C triggers cleanup cleanly
if [[ -n "${CLOUDFLARED_PID:-}" ]]; then
  wait "$PROXY_PID" "$NGROK_PID" "$CLOUDFLARED_PID"
else
  wait "$PROXY_PID" "$NGROK_PID"
fi
