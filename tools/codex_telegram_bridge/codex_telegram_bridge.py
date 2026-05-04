#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import pathlib
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None


TELEGRAM_MAX_MESSAGE_LEN = 4096


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _safe_relpath(repo_root: pathlib.Path, target: pathlib.Path) -> str:
    try:
        return str(target.resolve().relative_to(repo_root.resolve()))
    except Exception:
        return str(target)


def _chunk_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LEN) -> List[str]:
    if len(text) <= limit:
        return [text]
    out: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        chunk = text[start:end]
        out.append(chunk)
        start = end
    return out


def _truncate_middle(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    keep = max(0, max_len - 10)
    left = keep // 2
    right = keep - left
    return text[:left] + "\n…(truncated)…\n" + text[-right:]


def _parse_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except Exception:
            return None
    return None


@dataclasses.dataclass
class BridgeConfig:
    # Backward-compat: older configs used single `chat_id`. New configs should use `chat_ids`.
    chat_id: Optional[int] = None
    chat_ids: List[int] = dataclasses.field(default_factory=list)
    allowed_user_ids: List[int] = dataclasses.field(default_factory=list)
    poll_seconds: float = 1.0
    telegram_timeout_seconds: int = 2

    # === Codex chat mode (default/only mode) ===
    codex_resume: str = "last"  # "last" | "session"
    codex_session_id: Optional[str] = None
    codex_timeout_seconds: int = 180
    codex_bin: Optional[str] = None
    codex_ack_immediate: bool = True
    codex_max_queue: int = 10
    codex_autopick: bool = True
    codex_model: Optional[str] = None


def _load_config(path: pathlib.Path, repo_root: pathlib.Path) -> BridgeConfig:
    cfg = BridgeConfig()
    if path.exists():
        raw = json.loads(_read_text(path) or "{}")
        if isinstance(raw, dict):
            cfg.chat_id = _parse_int(raw.get("chat_id")) or cfg.chat_id
            chat_ids = raw.get("chat_ids")
            if isinstance(chat_ids, list):
                cfg.chat_ids = [x for x in (_parse_int(v) for v in chat_ids) if x]
            allowed = raw.get("allowed_user_ids")
            if isinstance(allowed, list):
                cfg.allowed_user_ids = [x for x in (_parse_int(v) for v in allowed) if x]
            cfg.poll_seconds = float(raw.get("poll_seconds", cfg.poll_seconds))
            cfg.telegram_timeout_seconds = int(
                raw.get("telegram_timeout_seconds", cfg.telegram_timeout_seconds)
            )
            cfg.codex_resume = str(raw.get("codex_resume", cfg.codex_resume)).strip() or cfg.codex_resume
            codex_session_id = raw.get("codex_session_id")
            if isinstance(codex_session_id, str) and codex_session_id.strip():
                cfg.codex_session_id = codex_session_id.strip()
            cfg.codex_timeout_seconds = int(raw.get("codex_timeout_seconds", cfg.codex_timeout_seconds))
            codex_bin = raw.get("codex_bin")
            if isinstance(codex_bin, str) and codex_bin.strip():
                cfg.codex_bin = codex_bin.strip()
            cfg.codex_ack_immediate = bool(raw.get("codex_ack_immediate", cfg.codex_ack_immediate))
            cfg.codex_max_queue = int(raw.get("codex_max_queue", cfg.codex_max_queue))
            cfg.codex_autopick = bool(raw.get("codex_autopick", cfg.codex_autopick))
            codex_model = raw.get("codex_model")
            if isinstance(codex_model, str) and codex_model.strip():
                cfg.codex_model = codex_model.strip()
    return cfg


def _effective_chat_ids(cfg: BridgeConfig) -> List[int]:
    ids = list(cfg.chat_ids or [])
    if cfg.chat_id and cfg.chat_id not in ids:
        ids.append(cfg.chat_id)
    # Stable order, no dups.
    out: List[int] = []
    seen: set[int] = set()
    for x in ids:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _save_config(path: pathlib.Path, cfg: BridgeConfig) -> None:
    payload = dataclasses.asdict(cfg)
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _state_path_for_config(config_path: pathlib.Path) -> pathlib.Path:
    # Keep state adjacent to config to support multiple repos.
    return config_path.with_name(config_path.stem + ".state.json")


def _load_state(path: pathlib.Path) -> Dict[str, Any]:
    if not path.exists():
        return {
            "bootstrapped": True,
            "codex": {"recent_sessions": [], "next_request_id": 1},
            "files": {},
            "artifacts": {},
            "tg": {"offset": 0},
            "sent": {"dedupe": []},
        }
    try:
        raw = json.loads(_read_text(path) or "{}")
        if isinstance(raw, dict):
            raw.setdefault("bootstrapped", True)
            raw.setdefault("codex", {"recent_sessions": [], "next_request_id": 1})
            raw.setdefault("files", {})
            raw.setdefault("artifacts", {})
            raw.setdefault("tg", {"offset": 0})
            raw.setdefault("sent", {"dedupe": []})
            return raw
    except Exception:
        pass
    return {
        "bootstrapped": True,
        "codex": {"recent_sessions": [], "next_request_id": 1},
        "files": {},
        "artifacts": {},
        "tg": {"offset": 0},
        "sent": {"dedupe": []},
    }


def _save_state(path: pathlib.Path, state: Dict[str, Any]) -> None:
    _write_text(path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")


class TelegramClient:
    def __init__(self, token: str):
        if requests is None:
            raise RuntimeError("Missing dependency: requests (pip install -r requirements.txt)")
        self._token = token.strip()
        if not self._token:
            raise ValueError("Empty Telegram bot token")
        self._base = f"https://api.telegram.org/bot{self._token}"
        self._session = requests.Session()

    def get_updates(self, offset: int, timeout_seconds: int) -> List[Dict[str, Any]]:
        resp = self._session.get(
            f"{self._base}/getUpdates",
            params={"offset": offset, "timeout": timeout_seconds},
            timeout=timeout_seconds + 10,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or not data.get("ok"):
            return []
        result = data.get("result", [])
        if isinstance(result, list):
            return [u for u in result if isinstance(u, dict)]
        return []

    def send_message(self, chat_id: int, text: str) -> None:
        for chunk in _chunk_text(text, limit=3500):
            resp = self._session.post(
                f"{self._base}/sendMessage",
                data={"chat_id": str(chat_id), "text": chunk},
                timeout=20,
            )
            resp.raise_for_status()


def _is_within_repo(repo_root: pathlib.Path, path: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(repo_root.resolve())
        return True
    except Exception:
        return False


def _resolve_repo_path(repo_root: pathlib.Path, user_path: str) -> pathlib.Path:
    p = pathlib.Path(user_path)
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    else:
        p = p.resolve()
    if not _is_within_repo(repo_root, p):
        raise ValueError("Path is outside repo root")
    return p


def _resolve_source_path(repo_root: pathlib.Path, configured_path: str) -> pathlib.Path:
    p = pathlib.Path(configured_path).expanduser()
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    else:
        p = p.resolve()
    if not _is_within_repo(repo_root, p):
        raise ValueError("Source path is outside repo root")
    return p


def _inbox_submit(repo_root: pathlib.Path, inbox_dir: pathlib.Path, intent: str) -> pathlib.Path:
    # Kept for backward compatibility; not used in current "codex chat" focused UX.
    inbox_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    nonce = f"{random.randint(0, 999999):06d}"
    path = inbox_dir / f"telegram_{ts}_{nonce}.txt"
    _write_text(path, intent.strip() + "\n")
    return path


def _bootstrap_state(repo_root: pathlib.Path, cfg: BridgeConfig, state: Dict[str, Any]) -> None:
    state["bootstrapped"] = True


def _extract_message(update: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    msg = update.get("message")
    if isinstance(msg, dict):
        return msg
    msg = update.get("edited_message")
    if isinstance(msg, dict):
        return msg
    return None


def _message_meta(msg: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], str]:
    chat = msg.get("chat")
    from_ = msg.get("from")
    chat_id = _parse_int(chat.get("id")) if isinstance(chat, dict) else None
    user_id = _parse_int(from_.get("id")) if isinstance(from_, dict) else None
    text = msg.get("text")
    if not isinstance(text, str):
        text = ""
    return chat_id, user_id, text.strip()


@dataclasses.dataclass
class SessionPreview:
    session_id: str
    timestamp: str
    cwd: str
    originator: str
    last_user: str
    last_assistant: str


def _summarize_line(text: str, max_len: int = 140) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"

def _topic_hint(text: str, max_len: int = 60) -> str:
    t = (text or "").strip()
    if not t:
        return "(empty)"
    # Prefer first meaningful line (if too short/ends with colon, borrow next line too).
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    picked = ""
    for ln in lines:
        ln2 = re.sub(r"^[-*]\\s+", "", ln)  # bullets
        if ln2:
            picked = ln2
            break
    if not picked:
        picked = lines[0] if lines else t
    if (len(picked) < 10) or picked.endswith(":") or picked.endswith("："):
        if len(lines) >= 2:
            second = re.sub(r"^[-*]\s+", "", lines[1]).strip()
            picked = f"{picked} {second}".strip()
    t = picked
    # Light cleanup.
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\\s+", " ", t).strip()
    return _summarize_line(t, max_len=max_len)


def _extract_harness_request(text: str) -> str:
    """
    If this session text comes from the Codex CLI harness, pull out just the user's request.
    """
    if not text:
        return ""
    m = re.search(r"## My request for Codex:\s*(.*)", text, flags=re.S)
    if not m:
        return text.strip()
    req = m.group(1).strip()
    # Stop at a next header if present.
    m2 = re.search(r"\n##\s", req)
    if m2:
        req = req[: m2.start()].strip()
    return req.strip() or text.strip()


def _tail_bytes(path: pathlib.Path, max_bytes: int) -> bytes:
    try:
        size = path.stat().st_size
    except Exception:
        return b""
    start = max(0, size - max_bytes)
    with path.open("rb") as f:
        f.seek(start)
        data = f.read()
    return data


def _find_session_file(session_id: str) -> Optional[pathlib.Path]:
    if not session_id or not re.fullmatch(r"[0-9a-fA-F-]{36}", session_id):
        return None
    base = pathlib.Path.home() / ".codex"
    roots = [base / "sessions", base / "archived_sessions"]
    for root in roots:
        if not root.exists():
            continue
        try:
            matches = list(root.rglob(f"*{session_id}.jsonl"))
        except Exception:
            matches = []
        for p in matches:
            if p.is_file():
                return p
    return None


def _load_session_tail_messages(session_id: str, max_messages: int = 8) -> List[Tuple[str, str]]:
    path = _find_session_file(session_id)
    if not path:
        return []
    data = _tail_bytes(path, max_bytes=512 * 1024)
    if not data:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if lines and not lines[0].lstrip().startswith("{"):
        lines = lines[1:]
    msgs: List[Tuple[str, str]] = []
    for ln in reversed(lines):
        ln = ln.strip()
        if not ln or not ln.startswith("{"):
            continue
        try:
            evt = json.loads(ln)
        except Exception:
            continue
        if not isinstance(evt, dict) or evt.get("type") != "response_item":
            continue
        payload = evt.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "message":
            continue
        role = str(payload.get("role") or "").strip()
        if role not in {"user", "assistant", "codex"}:
            continue
        msg_text = _extract_message_text(payload)
        msg_text = _extract_harness_request(msg_text)
        msg_text = msg_text.strip()
        if not msg_text:
            continue
        # Skip command-like chatter.
        if role == "user" and msg_text.startswith("/"):
            continue
        msgs.append((role, msg_text))
        if len(msgs) >= max_messages:
            break
    msgs.reverse()
    return msgs


def _extract_message_text(payload: Dict[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            t = item.get("text")
            if isinstance(t, str) and t.strip():
                parts.append(t)
        return "\n".join(parts).strip()
    return ""


def _parse_session_preview(path: pathlib.Path) -> Optional[SessionPreview]:
    """
    Parse Codex session JSONL and return a preview (best-effort, cheap).
    """
    try:
        first = path.open("r", encoding="utf-8", errors="replace").readline().strip()
    except Exception:
        return None
    if not first:
        return None
    try:
        meta = json.loads(first)
    except Exception:
        return None
    if not isinstance(meta, dict) or meta.get("type") != "session_meta":
        return None
    payload = meta.get("payload")
    if not isinstance(payload, dict):
        return None
    session_id = str(payload.get("id") or "").strip()
    timestamp = str(payload.get("timestamp") or payload.get("created_at") or "").strip()
    cwd = str(payload.get("cwd") or "").strip()
    originator = str(payload.get("originator") or "").strip()
    if not (session_id and cwd):
        return None

    last_user = ""
    fallback_user = ""
    last_assistant = ""

    # Scan tail for last user/assistant messages.
    data = _tail_bytes(path, max_bytes=256 * 1024)
    if data:
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        # Drop first line if it's partial.
        if lines and not lines[0].lstrip().startswith("{"):
            lines = lines[1:]
        for ln in reversed(lines):
            ln = ln.strip()
            if not ln or not ln.startswith("{"):
                continue
            try:
                evt = json.loads(ln)
            except Exception:
                continue
            if not isinstance(evt, dict):
                continue
            if evt.get("type") != "response_item":
                continue
            p = evt.get("payload")
            if not isinstance(p, dict) or p.get("type") != "message":
                continue
            role = str(p.get("role") or "").strip()
            msg_text = _extract_message_text(p)
            if role == "user" and msg_text:
                req = _extract_harness_request(msg_text)
                if req and not fallback_user:
                    fallback_user = req
                # Prefer a "real" prompt over harness commands like /sessions.
                if not last_user:
                    stripped = req.strip()
                    if not stripped:
                        continue
                    if stripped.startswith("/"):
                        continue
                    if stripped.lower().startswith("codex_target="):
                        continue
                    if len(stripped) < 4:
                        continue
                    last_user = stripped
            if role in {"assistant", "codex"} and msg_text and not last_assistant:
                last_assistant = _extract_harness_request(msg_text)
            if last_user and last_assistant:
                break

    if not last_user:
        last_user = fallback_user
    last_user = last_user.strip()
    last_assistant = last_assistant.strip()

    return SessionPreview(
        session_id=session_id,
        timestamp=timestamp,
        cwd=cwd,
        originator=originator,
        last_user=last_user,
        last_assistant=last_assistant,
    )


def _list_repo_sessions(
    repo_root: pathlib.Path, limit: int = 12, filtered: bool = True
) -> List[SessionPreview]:
    home = pathlib.Path.home()
    base = home / ".codex"
    candidates: List[pathlib.Path] = []
    for p in (base / "sessions").rglob("*.jsonl"):
        candidates.append(p)
    archived = base / "archived_sessions"
    if archived.exists():
        candidates.extend(list(archived.glob("*.jsonl")))

    # Sort by mtime desc to avoid parsing too many.
    def mtime(p: pathlib.Path) -> float:
        try:
            return p.stat().st_mtime
        except Exception:
            return 0.0

    candidates.sort(key=mtime, reverse=True)

    out: List[SessionPreview] = []
    for p in candidates:
        if len(out) >= limit * 4:
            # stop early; plenty of candidates collected
            break
        prev = _parse_session_preview(p)
        if not prev:
            continue
        try:
            if pathlib.Path(prev.cwd).resolve() != repo_root.resolve():
                continue
        except Exception:
            continue
        out.append(prev)
        if len(out) >= limit:
            break
    # Prefer VSCode-originated sessions.
    vscode = [s for s in out if "vscode" in (s.originator or "").lower()]
    pool = vscode if vscode else out

    if not filtered:
        return pool[:limit]

    # De-prioritize "meta/task title" style sessions that aren't helpful for humans to pick.
    def looks_like_template(s: SessionPreview) -> bool:
        t = (s.last_user or "").strip()
        if not t:
            return True
        low = t.lower()
        return (
            low.startswith("you are a helpful assistant.")
            or low.startswith("generate a concise ui title")
            or low.startswith("generate a short title")
        )

    def looks_like_infra(s: SessionPreview) -> bool:
        t = (s.last_user or "").strip().lower()
        a = (s.last_assistant or "").strip().lower()
        joined = t + "\n" + a
        keywords = [
            "telegram",
            "botfather",
            "bridge",
            "/sessions",
            "codex_target=",
            "missing `codex`",
            "missing codex",
            "ngrok",
            "cloudflared",
            "bridge startup",
        ]
        return any(k in joined for k in keywords)

    def looks_like_patch_or_admin(s: SessionPreview) -> bool:
        t = (s.last_user or "").strip()
        if t.startswith("diff --git"):
            return True
        if t.lower().startswith("generate a concise ui title"):
            return True
        return False

    cleaned = [
        s
        for s in pool
        if not looks_like_template(s)
        and not looks_like_infra(s)
        and not looks_like_patch_or_admin(s)
    ]
    return cleaned if cleaned else [s for s in pool if not looks_like_template(s)] or pool


def _autopick_session(repo_root: pathlib.Path) -> Optional[SessionPreview]:
    previews = _list_repo_sessions(repo_root, limit=1, filtered=True)
    return previews[0] if previews else None


def _session_hint_line(session: SessionPreview) -> str:
    ts = session.timestamp or ""
    hint = _topic_hint(session.last_user, max_len=60)
    return f"{ts} — {hint}"


def _handle_command(
    tg: TelegramClient,
    repo_root: pathlib.Path,
    config_path: pathlib.Path,
    cfg: BridgeConfig,
    state: Dict[str, Any],
    state_lock: threading.Lock,
    work_queue: "queue.Queue[Dict[str, Any]]",
    chat_id: int,
    user_id: Optional[int],
    text: str,
) -> None:
    def reply(msg: str) -> None:
        tg.send_message(chat_id, msg)

    if text in {"/help", "help"}:
        reply(
            "\n".join(
                [
                    "Codex Telegram Bridge",
                    "- /bind: allow this chat (DM or group)",
                    "- /sessions [n]: list local sessions",
                    "- /session <n>: pick session from /sessions",
                    "- /active: show active session",
                    "- /history [n]: show last turns",
                    "- /model [name]: set/show model (e.g. gpt-5.2-codex)",
                    "- /new <prompt>: start new session + switch",
                    "- /status: show bridge status",
                    "",
                    "Plain text: sends to Codex in the active session.",
                ]
            )
        )
        return

    if text.startswith("/bind"):
        # Add current chat (DM or group) to allowlist.
        if chat_id not in cfg.chat_ids:
            cfg.chat_ids.append(chat_id)
        cfg.chat_id = cfg.chat_id or chat_id
        if user_id and user_id not in cfg.allowed_user_ids:
            cfg.allowed_user_ids.append(user_id)
        # Auto-pick a local session on first bind (so "現在講到哪裡" works).
        if cfg.codex_autopick and (cfg.codex_resume != "session" or not cfg.codex_session_id):
            picked = _autopick_session(repo_root)
            if picked:
                cfg.codex_resume = "session"
                cfg.codex_session_id = picked.session_id
        _save_config(config_path, cfg)
        reply("OK. This chat is allowed. Send /sessions then /session <n> if you want to switch.")
        return

    if text.startswith("/status"):
        offset = int((state.get("tg") or {}).get("offset", 0) or 0)
        codex_target = cfg.codex_resume
        if cfg.codex_resume == "session" and cfg.codex_session_id:
            codex_target = f"session:{cfg.codex_session_id}"
        try:
            qsize = work_queue.qsize()
        except Exception:
            qsize = -1
        chats = _effective_chat_ids(cfg)
        reply(
            "\n".join(
                [
                    f"repo={repo_root}",
                    f"allowed_chats={chats}",
                    f"allowed_user_ids={cfg.allowed_user_ids}",
                    f"codex_target={codex_target}",
                    f"codex_model={cfg.codex_model or '(default)'}",
                    f"codex_queue={qsize}",
                    f"tg_offset={offset}",
                ]
            )
        )
        return

    if text.startswith("/active"):
        if cfg.codex_resume != "session" or not cfg.codex_session_id:
            reply("active_session=last (not pinned). Use /sessions then /session <n>.")
            return
        previews = _list_repo_sessions(repo_root, limit=30, filtered=False)
        match = next((p for p in previews if p.session_id == cfg.codex_session_id), None)
        if match:
            reply(f"active_session={cfg.codex_session_id}\n{_session_hint_line(match)}")
        else:
            reply(f"active_session={cfg.codex_session_id}")
        return

    if text.startswith("/history"):
        if cfg.codex_resume != "session" or not cfg.codex_session_id:
            reply("No pinned session. Use /sessions then /session <n> first.")
            return
        parts = text.split()
        n = 6
        if len(parts) >= 2:
            try:
                n = max(2, min(20, int(parts[1])))
            except Exception:
                n = 6
        msgs = _load_session_tail_messages(cfg.codex_session_id, max_messages=n)
        if not msgs:
            reply("No history found (or session file missing).")
            return
        lines = [f"History (session {cfg.codex_session_id}):"]
        for role, msg in msgs:
            tag = "you" if role == "user" else "codex"
            lines.append(f"- {tag}: {_truncate_middle(msg, 500)}")
        reply("\n".join(lines))
        return

    if text.startswith("/model"):
        parts = text.split(maxsplit=1)
        if len(parts) == 1:
            reply(f"codex_model={cfg.codex_model or '(default)'}")
            return
        model = parts[1].strip()
        cfg.codex_model = model or None
        _save_config(config_path, cfg)
        reply(f"codex_model={cfg.codex_model or '(default)'}")
        return

    if text.startswith("/new"):
        prompt = text[len("/new") :].strip()
        if not prompt:
            reply("Usage: /new <prompt>")
            return
        with state_lock:
            request_id = _next_request_id(state)
        if cfg.codex_ack_immediate:
            reply(f"Received. Creating new session…\n(req: {request_id})")
        snapshot = {
            "codex_timeout_seconds": cfg.codex_timeout_seconds,
            "codex_bin": cfg.codex_bin,
            "codex_model": cfg.codex_model,
            "config_path": str(config_path),
        }
        task = {
            "kind": "new",
            "chat_id": chat_id,
            "prompt": prompt,
            "request_id": request_id,
            "cfg": snapshot,
        }
        try:
            work_queue.put_nowait(task)
        except queue.Full:
            reply("Busy: codex queue is full. Try again in a moment.")
        return

    if text == "/sessions" or text.startswith("/sessions "):
        parts = text.split()
        n = 8
        if len(parts) >= 2:
            try:
                n = max(1, min(12, int(parts[1])))
            except Exception:
                n = 8
        previews = _list_repo_sessions(repo_root, limit=n, filtered=True)
        if not previews:
            reply("No sessions found for this repo. (Expected under ~/.codex/sessions)")
            return
        with state_lock:
            codex_state = state.setdefault("codex", {})
            if not isinstance(codex_state, dict):
                codex_state = {}
                state["codex"] = codex_state
            picker: List[Dict[str, Any]] = []
            for p in previews:
                picker.append({"id": p.session_id, "timestamp": p.timestamp, "last_user": p.last_user})
            codex_state["picker"] = picker

        lines = ["Local sessions (pick with: /session <n>):"]
        for i, p in enumerate(previews, start=1):
            lines.append(f"{i}) {_session_hint_line(p)}")
        reply("\n".join(lines))
        return

    if text == "/session" or text.startswith("/session "):
        parts = text.split(maxsplit=1)
        if len(parts) == 1:
            target = cfg.codex_resume
            if cfg.codex_resume == "session" and cfg.codex_session_id:
                target = f"session:{cfg.codex_session_id}"
            reply(f"codex_target={target}")
            return
        arg = parts[1].strip()
        if arg.startswith("<") and arg.endswith(">"):
            arg = arg[1:-1].strip()
        if arg == "last":
            cfg.codex_resume = "last"
            cfg.codex_session_id = None
            _save_config(config_path, cfg)
            reply("codex_target=last")
            return
        if re.fullmatch(r"\d{1,2}", arg):
            idx = int(arg)
            with state_lock:
                codex_state = state.get("codex") if isinstance(state.get("codex"), dict) else {}
                picker = codex_state.get("picker") if isinstance(codex_state, dict) else None
                session_id = None
                preview_ts = ""
                preview_user = ""
                if isinstance(picker, list) and 1 <= idx <= len(picker):
                    entry = picker[idx - 1]
                    if isinstance(entry, dict):
                        session_id = str(entry.get("id") or "").strip()
                        preview_ts = str(entry.get("timestamp") or "").strip()
                        preview_user = str(entry.get("last_user") or "").strip()
            if session_id and re.fullmatch(r"[0-9a-fA-F-]{36}", session_id):
                cfg.codex_resume = "session"
                cfg.codex_session_id = session_id
                _save_config(config_path, cfg)
                reply(f"Switched. {preview_ts} — {_topic_hint(preview_user, max_len=60)}")
                return
            reply("No picker list. Run /sessions first, then /session <n>.")
            return
        if re.fullmatch(r"[0-9a-fA-F-]{36}", arg):
            cfg.codex_resume = "session"
            cfg.codex_session_id = arg
            _save_config(config_path, cfg)
            reply(f"Switched. session={arg}")
            return
        reply("Usage: /session <n> | /session <uuid> | /session last")
        return

    reply("Unknown command. Use /help.")


def _next_request_id(state: Dict[str, Any]) -> str:
    codex_state = state.setdefault("codex", {})
    if not isinstance(codex_state, dict):
        codex_state = {}
        state["codex"] = codex_state
    n = int(codex_state.get("next_request_id", 1) or 1)
    codex_state["next_request_id"] = n + 1
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{n}"


def _record_recent_session(state: Dict[str, Any], session_id: str) -> None:
    if not session_id:
        return
    codex_state = state.setdefault("codex", {})
    if not isinstance(codex_state, dict):
        codex_state = {}
        state["codex"] = codex_state
    sessions = codex_state.setdefault("recent_sessions", [])
    if not isinstance(sessions, list):
        sessions = []
        codex_state["recent_sessions"] = sessions
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    sessions[:] = [s for s in sessions if not (isinstance(s, dict) and s.get("id") == session_id)]
    sessions.insert(0, {"id": session_id, "last_used": now})
    if len(sessions) > 30:
        del sessions[30:]


def _run_codex_resume(
    repo_root: pathlib.Path,
    cfg: BridgeConfig,
    prompt: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (assistant_text, session_id_if_detected).
    """
    prompt = prompt.strip()
    if not prompt:
        return ("(empty prompt)", None)

    codex_bin = _find_codex_bin(cfg)
    if not codex_bin:
        return (
            "找不到 `codex` CLI（PATH 裡沒有）。\n"
            "請用其中一種方式修：\n"
            "1) 重新開一個終端機/VS Code（讓 PATH 帶到 Codex CLI）\n"
            "2) 或設 env：CODEX_BIN=/abs/path/to/codex\n"
            "3) 或在 `.codex/telegram_bridge.json` 設：\"codex_bin\": \"/abs/path/to/codex\"\n",
            None,
        )

    cmd: List[str] = [str(codex_bin), "exec", "--json", "-C", str(repo_root)]
    if cfg.codex_model:
        cmd += ["-m", cfg.codex_model]
    cmd += ["resume"]
    if cfg.codex_resume == "session" and cfg.codex_session_id:
        cmd.append(cfg.codex_session_id)
    else:
        cmd.append("--last")
    cmd.append("-")  # prompt from stdin

    try:
        proc = subprocess.run(
            cmd,
            input=(prompt + "\n").encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(10, int(cfg.codex_timeout_seconds)),
        )
    except subprocess.TimeoutExpired:
        return ("Timed out while waiting for Codex. Try again or increase codex_timeout_seconds.", None)
    except FileNotFoundError:
        return ("Failed to execute codex binary.", None)

    session_id: Optional[str] = None
    assistant_text: Optional[str] = None

    out_text = proc.stdout.decode("utf-8", errors="replace")
    for line in out_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("type") == "thread.started":
            tid = evt.get("thread_id")
            if isinstance(tid, str) and re.fullmatch(r"[0-9a-fA-F-]{36}", tid):
                session_id = tid
        if evt.get("type") == "item.completed":
            item = evt.get("item")
            if not isinstance(item, dict):
                continue
            if item.get("type") not in {"agent_message", "assistant_message"}:
                continue
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                assistant_text = text.strip()

    if proc.returncode != 0:
        err_tail = proc.stderr.decode("utf-8", errors="replace").strip()
        err_tail = _truncate_middle(err_tail, 1200)
        if assistant_text:
            return (_truncate_middle(assistant_text, 3500), session_id)
        return (f"Codex failed (rc={proc.returncode}).\n{err_tail}", session_id)

    if not assistant_text:
        # Should be rare; fall back to raw stdout (truncated).
        raw = out_text.strip()
        if not raw:
            return ("(No output from Codex)", session_id)
        return (_truncate_middle(raw, 3500), session_id)

    return (_truncate_middle(assistant_text, 3500), session_id)


def _run_codex_new(
    repo_root: pathlib.Path,
    cfg: BridgeConfig,
    prompt: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (assistant_text, new_session_id_if_detected).
    """
    prompt = prompt.strip()
    if not prompt:
        return ("(empty prompt)", None)

    codex_bin = _find_codex_bin(cfg)
    if not codex_bin:
        return (
            "找不到 `codex` CLI（PATH 裡沒有）。請先修好 CODEX_BIN/codex_bin。",
            None,
        )

    cmd: List[str] = [str(codex_bin), "exec", "--json", "-C", str(repo_root)]
    if cfg.codex_model:
        cmd += ["-m", cfg.codex_model]
    cmd.append("-")

    try:
        proc = subprocess.run(
            cmd,
            input=(prompt + "\n").encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(10, int(cfg.codex_timeout_seconds)),
        )
    except subprocess.TimeoutExpired:
        return ("Timed out while waiting for Codex. Try again or increase codex_timeout_seconds.", None)
    except FileNotFoundError:
        return ("Failed to execute codex binary.", None)

    session_id: Optional[str] = None
    assistant_text: Optional[str] = None
    out_text = proc.stdout.decode("utf-8", errors="replace")
    for line in out_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("type") == "thread.started":
            tid = evt.get("thread_id")
            if isinstance(tid, str) and re.fullmatch(r"[0-9a-fA-F-]{36}", tid):
                session_id = tid
        if evt.get("type") == "item.completed":
            item = evt.get("item")
            if not isinstance(item, dict):
                continue
            if item.get("type") not in {"agent_message", "assistant_message"}:
                continue
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                assistant_text = text.strip()

    if proc.returncode != 0:
        err_tail = proc.stderr.decode("utf-8", errors="replace").strip()
        err_tail = _truncate_middle(err_tail, 1200)
        if assistant_text:
            return (_truncate_middle(assistant_text, 3500), session_id)
        return (f"Codex failed (rc={proc.returncode}).\n{err_tail}", session_id)

    if not assistant_text:
        raw = out_text.strip()
        if not raw:
            return ("(No output from Codex)", session_id)
        return (_truncate_middle(raw, 3500), session_id)

    return (_truncate_middle(assistant_text, 3500), session_id)


def run_bridge(repo_root: pathlib.Path, config_path: pathlib.Path) -> int:
    token = (os.environ.get("CODEX_TG_BOT_TOKEN") or "").strip()
    if not token:
        print("Missing env var: CODEX_TG_BOT_TOKEN", file=sys.stderr)
        return 2

    cfg = _load_config(config_path, repo_root)
    state_path = _state_path_for_config(config_path)
    state = _load_state(state_path)
    _bootstrap_state(repo_root, cfg, state)
    tg = TelegramClient(token)
    state_lock = threading.Lock()
    work_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=max(1, int(cfg.codex_max_queue)))

    def safe_send(chat_id: int, text: str) -> None:
        # Serialize outbound Telegram calls across threads.
        with send_lock:
            tg.send_message(chat_id, text)

    send_lock = threading.Lock()

    def codex_worker() -> None:
        while True:
            task = work_queue.get()
            try:
                kind = str(task.get("kind") or "resume")
                prompt = str(task.get("prompt") or "")
                chat_id = int(task.get("chat_id") or 0)
                request_id = str(task.get("request_id") or "")
                snapshot = task.get("cfg") or {}
                cfg_local = BridgeConfig()
                cfg_local.mode = "codex"
                cfg_local.codex_resume = str(snapshot.get("codex_resume") or cfg_local.codex_resume)
                cfg_local.codex_session_id = snapshot.get("codex_session_id")
                cfg_local.codex_timeout_seconds = int(
                    snapshot.get("codex_timeout_seconds") or cfg_local.codex_timeout_seconds
                )
                cfg_local.codex_bin = snapshot.get("codex_bin")
                cfg_local.codex_model = snapshot.get("codex_model")

                if kind == "new":
                    assistant_text, session_id = _run_codex_new(repo_root, cfg_local, prompt)
                    if session_id:
                        try:
                            cfg_path = pathlib.Path(str(snapshot.get("config_path") or "")).expanduser()
                            if cfg_path:
                                with state_lock:
                                    cfg2 = _load_config(cfg_path, repo_root)
                                    cfg2.mode = "codex"
                                    cfg2.codex_resume = "session"
                                    cfg2.codex_session_id = session_id
                                    _save_config(cfg_path, cfg2)
                        except Exception:
                            pass
                else:
                    assistant_text, session_id = _run_codex_resume(repo_root, cfg_local, prompt)
                suffix = ""
                if session_id:
                    with state_lock:
                        _record_recent_session(state, session_id)
                    if cfg_local.codex_resume != "session":
                        suffix = f"\n\n(session: {session_id})"
                if request_id:
                    extra = ""
                    if kind == "new" and session_id:
                        extra = f"\n\nSwitched active session to: {session_id}"
                    safe_send(chat_id, f"{assistant_text}{suffix}{extra}\n\n(req: {request_id})")
                else:
                    safe_send(chat_id, f"{assistant_text}{suffix}")
            except Exception as exc:
                try:
                    chat_id = int(task.get("chat_id") or 0)
                    request_id = str(task.get("request_id") or "")
                    safe_send(chat_id, f"Codex worker error: {exc}\n(req: {request_id})")
                except Exception:
                    pass
            finally:
                work_queue.task_done()

    threading.Thread(target=codex_worker, daemon=True).start()

    print(f"[{_now_iso()}] codex_telegram_bridge: repo={repo_root}", flush=True)
    print(f"[{_now_iso()}] config={config_path}", flush=True)
    if cfg.chat_id is None:
        print(f"[{_now_iso()}] chat_id not bound; send /bind to the bot", flush=True)

    while True:
        cfg = _load_config(config_path, repo_root)
        # Allow changing queue size via config (best-effort).
        try:
            if int(cfg.codex_max_queue) != int(work_queue.maxsize):
                # Can't resize an existing Queue; keep current maxsize for this process.
                pass
        except Exception:
            pass

        tg_state = state.setdefault("tg", {})
        offset = int(tg_state.get("offset", 0) or 0)
        try:
            updates = tg.get_updates(offset=offset, timeout_seconds=cfg.telegram_timeout_seconds)
        except Exception as exc:
            print(f"[{_now_iso()}] telegram getUpdates failed: {exc}", file=sys.stderr, flush=True)
            time.sleep(min(5.0, max(1.0, cfg.poll_seconds)))
            continue

        for upd in updates:
            upd_id = _parse_int(upd.get("update_id")) or 0
            if upd_id >= offset:
                offset = upd_id + 1

            msg = _extract_message(upd)
            if not msg:
                continue
            chat_id, user_id, text = _message_meta(msg)
            if not chat_id or not text:
                continue

            # Gate by binding + allowlist.
            allowed_chats = _effective_chat_ids(cfg)
            is_bind = text.strip().startswith("/bind")
            if allowed_chats and (chat_id not in allowed_chats) and (not is_bind):
                continue
            if cfg.allowed_user_ids and user_id and user_id not in cfg.allowed_user_ids:
                continue

            if text.startswith("/"):
                _handle_command(
                    tg,
                    repo_root,
                    config_path,
                    cfg,
                    state,
                    state_lock,
                    work_queue,
                    chat_id,
                    user_id,
                    text,
                )
                continue

            # Plain text -> Codex (active session).
            with state_lock:
                request_id = _next_request_id(state)
            resume = cfg.codex_resume
            session_id = cfg.codex_session_id
            if cfg.codex_autopick and (resume != "session" or not session_id):
                picked = _autopick_session(repo_root)
                if picked:
                    resume = "session"
                    session_id = picked.session_id
            if cfg.codex_ack_immediate:
                hint = ""
                if resume == "session" and session_id:
                    previews = _list_repo_sessions(repo_root, limit=10, filtered=True)
                    match = next((p for p in previews if p.session_id == session_id), None)
                    if match:
                        hint = f"\n(session: {_topic_hint(match.last_user, max_len=40)})"
                safe_send(chat_id, f"Received. Processing…{hint}\n(req: {request_id})")
            snapshot = {
                "codex_resume": resume,
                "codex_session_id": session_id,
                "codex_timeout_seconds": cfg.codex_timeout_seconds,
                "codex_bin": cfg.codex_bin,
                "codex_model": cfg.codex_model,
            }
            task = {
                "kind": "resume",
                "chat_id": chat_id,
                "prompt": text,
                "request_id": request_id,
                "cfg": snapshot,
            }
            try:
                work_queue.put_nowait(task)
            except queue.Full:
                safe_send(chat_id, "Busy: codex queue is full. Try again in a moment.")

        tg_state["offset"] = offset
        state["tg"] = tg_state

        with state_lock:
            _save_state(state_path, state)
        time.sleep(max(0.2, cfg.poll_seconds))


def init_config(repo_root: pathlib.Path, config_path: pathlib.Path) -> int:
    if config_path.exists():
        print(f"Config already exists: {config_path}")
        return 0
    cfg = BridgeConfig()
    found = _find_codex_bin(cfg)
    if found:
        cfg.codex_bin = str(found)
    _save_config(config_path, cfg)
    print(f"Wrote: {config_path}")
    print("")
    print("Next:")
    print("1) Create a Telegram bot via @BotFather and export its token:")
    print("   export CODEX_TG_BOT_TOKEN='123:abc...'")
    print("2) Run the bridge:")
    print(
        f"   python3 tools/codex_telegram_bridge/codex_telegram_bridge.py run --config {config_path}"
    )
    print("3) In Telegram, send /bind")
    return 0


def _default_config_path(repo_root: pathlib.Path) -> pathlib.Path:
    env = os.environ.get("CODEX_TG_CONFIG", "").strip()
    if env:
        return pathlib.Path(env).expanduser()
    return repo_root / ".codex" / "telegram_bridge.json"


def _is_executable(path: pathlib.Path) -> bool:
    try:
        return path.is_file() and os.access(str(path), os.X_OK)
    except Exception:
        return False


def _find_codex_bin(cfg: BridgeConfig) -> Optional[pathlib.Path]:
    # 1) Explicit env/config
    env_bin = (os.environ.get("CODEX_BIN") or "").strip()
    if env_bin:
        p = pathlib.Path(env_bin).expanduser()
        if p.exists() and _is_executable(p):
            return p.resolve()
    if cfg.codex_bin:
        p = pathlib.Path(cfg.codex_bin).expanduser()
        if p.exists() and _is_executable(p):
            return p.resolve()

    # 2) PATH
    which = shutil.which("codex")
    if which:
        p = pathlib.Path(which)
        if p.exists() and _is_executable(p):
            return p.resolve()

    # 3) Cursor then VS Code extension locations
    home = pathlib.Path.home()
    patterns = [
        "Library/Application Support/Cursor/extensions/openai.chatgpt-*/bin/*/codex",
        "Library/Application Support/Cursor/extensions/openai.chatgpt-*/bin/*/codex.exe",
        ".vscode/extensions/openai.chatgpt-*/bin/*/codex",
        ".vscode/extensions/openai.chatgpt-*/bin/*/codex.exe",
        ".vscode-server/extensions/openai.chatgpt-*/bin/*/codex",
        ".vscode-server/extensions/openai.chatgpt-*/bin/*/codex.exe",
    ]
    candidates: List[pathlib.Path] = []
    for pat in patterns:
        candidates.extend(home.glob(pat))
    for p in sorted({c.resolve() for c in candidates}, key=lambda x: str(x)):
        if _is_executable(p):
            return p
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Bridge Codex chat to Telegram (session resume + send prompts).")
    ap.add_argument("--repo", default=".", help="Repo root (default: cwd)")
    ap.add_argument("--config", default="", help="Config path (default: <repo>/.codex/telegram_bridge.json)")
    sub = ap.add_subparsers(dest="cmd", required=False)

    sub.add_parser("run", help="Run bridge loop (default)")
    sub.add_parser("init", help="Create a default config")

    args = ap.parse_args(argv)
    repo_root = pathlib.Path(args.repo).expanduser().resolve()
    config_path = pathlib.Path(args.config).expanduser().resolve() if args.config else _default_config_path(repo_root)

    cmd = args.cmd or "run"
    if cmd == "init":
        return init_config(repo_root, config_path)
    if cmd == "run":
        return run_bridge(repo_root, config_path)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
