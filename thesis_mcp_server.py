#!/usr/bin/env python3
"""
Thesis MCP Server (stdio JSON-RPC 2.0)

Supports dual workspace with absolute paths:
- MCP_THESIS_DIR   -> /Users/.../Thesis
- MCP_THTHESIS_DIR -> /Users/.../THThesis

Tools implemented (matching your A–E list plus Kanban helper):
A) load_workspace_state, append_mcp_log
B) append_daily_notes, propose_research_phase_note
C) propose_state_update
D) academic_search, academic_fetch
E) code_read, code_edit_propose, code_edit_commit, run_task, summarize_results
F) append_thesis_kanban_conversation
"""
# The system must never block user interaction on pending computation. All long-running tasks are executed speculatively and delivered incrementally.

import sys, os, json, datetime, pathlib, subprocess, re, difflib, warnings
import queue
from typing import Any, Dict, Optional, List, Tuple
from urllib.parse import urlparse
import urllib.request

# Suppress warnings that can corrupt JSON-RPC streams if stderr is merged.
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
import requests

import anyio
import mcp.types as types
from mcp.server import NotificationOptions, Server
from mcp.server.stdio import stdio_server
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SERVER_NAME = "thesis-mcp"
SERVER_VERSION = "1.3.0"


def now_date_str():
    return datetime.datetime.now().strftime("%Y-%m-%d")


def _eprint(*args):
    print(*args, file=sys.stderr)


# ----------------- Job Orchestrator -----------------
JOB_STATUSES = [
    "job_created",
    "cli_running",
    "cloud_analysis_partial",
    "cloud_planning_partial",
    "artifacts_ready",
    "decision_payload_complete",
]

JOB_TYPES = {"experiment", "code_change", "mixed"}

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.RLock()
EXECUTOR = ThreadPoolExecutor(max_workers=6)
CLOUD_CALLBACK_PORT = int(os.environ.get("MCP_CALLBACK_PORT", "3334"))
INBOX_POLL_SECONDS = float(os.environ.get("MCP_INBOX_POLL_SECONDS", "1.0"))
CLOUD_TIMEOUT_SECONDS = int(os.environ.get("MCP_CLOUD_TIMEOUT_SECONDS", "1800"))
CLI_TIMEOUT_SECONDS = int(os.environ.get("MCP_CLI_TIMEOUT_SECONDS", "900"))
CLOUD_WATCHDOG_POLL_SECONDS = float(os.environ.get("MCP_CLOUD_WATCHDOG_POLL_SECONDS", "60"))
CLOUD_CALLBACK_TIMEOUT_SECONDS = int(
    os.environ.get("MCP_CLOUD_CALLBACK_TIMEOUT_SECONDS", "900")
)
WATCHDOG_HEARTBEAT_SECONDS = int(
    os.environ.get("MCP_WATCHDOG_HEARTBEAT_SECONDS", "60")
)
CLOUD_RESULT_MODE = os.environ.get("MCP_CLOUD_RESULT_MODE", "callback").strip().lower()
if CLOUD_RESULT_MODE not in ("callback", "local"):
    CLOUD_RESULT_MODE = "callback"
CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS = int(
    os.environ.get("MCP_CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS", "60")
)
CLOUD_LOCAL_DIFF_TIMEOUT_SECONDS = int(
    os.environ.get("MCP_CLOUD_LOCAL_DIFF_TIMEOUT_SECONDS", "60")
)
CLOUD_LOCAL_APPLY_TIMEOUT_SECONDS = int(
    os.environ.get("MCP_CLOUD_LOCAL_APPLY_TIMEOUT_SECONDS", "120")
)

STATUS_QUEUE: "queue.Queue[tuple[str, str, str]]" = queue.Queue()
NOTICE_QUEUE: "queue.Queue[str]" = queue.Queue()
ACTIVE_SESSIONS: "set[ServerSession]" = set()
ACTIVE_SESSIONS_LOCK = threading.Lock()
STATUS_LOG_LOCK = threading.Lock()
LAST_LOG_LABEL: Dict[str, str] = {}
WATCHDOG_LAST_LOG_AT: Dict[str, datetime.datetime] = {}
WATCHDOG_LAST_LOG_LOCK = threading.Lock()

STATUS_LABELS = {
    "cli_running": "In Progress",
    "artifacts_ready": "In Progress",
    "decision_payload_complete": "Completed",
}
STATUS_LOG_WHITELIST = set(STATUS_LABELS.keys())


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _job_dir(job_id: str) -> pathlib.Path:
    return _results_root() / "jobs" / job_id


def _infer_job_type(intent: str) -> str:
    text = (intent or "").lower()
    if any(k in text for k in ["refactor", "edit code", "code change", "fix bug", "patch"]):
        return "code_change"
    if any(k in text for k in ["experiment", "run", "evaluate", "benchmark", "train", "plot"]):
        return "experiment"
    return "mixed"


def _extract_cloud_task_url(text: str) -> Optional[str]:
    if not text:
        return None
    match = re.search(r"https?://chatgpt\.com/codex/tasks/[A-Za-z0-9_-]+", text)
    return match.group(0) if match else None


def _record_cloud_task(job_id: str, subtask: str, task_url: str) -> None:
    task_id = task_url.rstrip("/").split("/")[-1]
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.setdefault("cloud_tasks", {})
        job["cloud_tasks"][subtask] = {
            "task_url": task_url,
            "task_id": task_id,
            "status": "submitted",
            "applied": False,
            "updated_at": _now_iso(),
        }
        if CLOUD_RESULT_MODE == "local":
            if not job.get("cloud_local_started_at"):
                job["cloud_local_started_at"] = _now_iso()
                job["cloud_timeout_notified"] = False
        else:
            if not job.get("cloud_callback_started_at"):
                job["cloud_callback_started_at"] = _now_iso()
                job["cloud_timeout_notified"] = False
        _write_manifest(job)


def _update_cloud_task(job_id: str, subtask: str, updates: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        tasks = job.setdefault("cloud_tasks", {})
        entry = tasks.get(subtask)
        if not isinstance(entry, dict):
            return
        entry.update(updates)
        entry["updated_at"] = _now_iso()
        _write_manifest(job)


def _cloud_task_flag(subtask: str) -> Optional[str]:
    if subtask in ("risk_analysis", "risk_deception_analysis"):
        return "analysis_done"
    if subtask in ("next_step_planning", "planning"):
        return "planning_done"
    return None


def _cloud_task_name(subtask: str) -> str:
    if subtask in ("risk_analysis", "risk_deception_analysis"):
        return "risk_deception_analysis"
    if subtask in ("next_step_planning", "planning"):
        return "next_step_planning"
    return subtask or "codex_cloud"


def _normalize_cloud_subtasks(value: Any) -> List[str]:
    if value is None:
        return ["risk_analysis"]
    if isinstance(value, str):
        raw_items = [v.strip() for v in value.replace(";", ",").split(",")]
    elif isinstance(value, list):
        raw_items = [str(v).strip() for v in value]
    else:
        raise ValueError("cloud_subtasks must be a list or comma-delimited string")

    normalized: List[str] = []
    for item in raw_items:
        if not item:
            continue
        lowered = item.lower()
        if lowered in ("risk_analysis", "risk_deception_analysis", "analysis"):
            normalized.append("risk_analysis")
        elif lowered in ("next_step_planning", "planning"):
            normalized.append("next_step_planning")
        else:
            raise ValueError(f"Unknown cloud subtask: {item}")
    if not normalized:
        return ["risk_analysis"]
    seen: set[str] = set()
    deduped: List[str] = []
    for item in normalized:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def _run_codex_cloud(args: List[str], timeout: int) -> Tuple[int, str, str]:
    _, ththesis = get_roots()
    cmd = ["codex", "cloud"] + args
    proc = subprocess.run(
        cmd,
        cwd=str(ththesis),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _parse_cloud_status(output: str) -> str:
    if not output:
        return ""
    lowered = output.lower()
    if "[ready]" in lowered or " ready" in lowered:
        return "ready"
    if "[pending]" in lowered:
        return "queued"
    if "[running]" in lowered or "[in_progress]" in lowered:
        return "running"
    if "[queued]" in lowered:
        return "queued"
    if "[failed]" in lowered or "[error]" in lowered:
        return "error"
    if "[canceled]" in lowered or "[cancelled]" in lowered:
        return "cancelled"
    return ""


def _poll_cloud_task_local(job_id: str, subtask: str, task_id: str) -> None:
    task_name = _cloud_task_name(subtask)
    rc, stdout, stderr = _run_codex_cloud(
        ["status", task_id], timeout=CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS
    )
    status_log = _job_dir(job_id) / "cloud" / f"{subtask}_status.log"
    write_text(status_log, (stdout + "\n" + stderr).rstrip() + "\n")
    _append_artifact(job_id, "logs", status_log)
    status = _parse_cloud_status(stdout or stderr)
    if rc != 0 and not status:
        _update_execution_task(job_id, task_name, {"returncode": 1})
        _finalize_job_error(job_id, f"Cloud status failed for {subtask} (rc={rc})")
        return
    if status:
        _update_cloud_task(job_id, subtask, {"status": status})
    if status in ("error", "cancelled"):
        _update_execution_task(job_id, task_name, {"returncode": 1})
        _finalize_job_error(job_id, f"Cloud task {subtask} {status}")
        return
    if status != "ready":
        return

    diff_rc, diff_out, diff_err = _run_codex_cloud(
        ["diff", task_id], timeout=CLOUD_LOCAL_DIFF_TIMEOUT_SECONDS
    )
    diff_text = (diff_out + "\n" + diff_err).strip()
    diff_path = _job_dir(job_id) / "cloud" / f"{subtask}_diff.patch"
    write_text(diff_path, (diff_text + "\n").rstrip() + "\n")
    _append_artifact(job_id, "logs", diff_path)
    no_diff = "no diff" in diff_text.lower() or "no diff available" in diff_text.lower()
    if diff_rc != 0 and not no_diff:
        _update_execution_task(job_id, task_name, {"returncode": 1})
        _finalize_job_error(job_id, f"Cloud diff failed for {subtask} (rc={diff_rc})")
        return

    if not no_diff:
        apply_rc, apply_out, apply_err = _run_codex_cloud(
            ["apply", task_id], timeout=CLOUD_LOCAL_APPLY_TIMEOUT_SECONDS
        )
        apply_path = _job_dir(job_id) / "cloud" / f"{subtask}_apply.log"
        write_text(apply_path, (apply_out + "\n" + apply_err).rstrip() + "\n")
        _append_artifact(job_id, "logs", apply_path)
        if apply_rc != 0:
            _update_execution_task(job_id, task_name, {"returncode": 1})
            _finalize_job_error(job_id, f"Cloud apply failed for {subtask} (rc={apply_rc})")
            return

    if no_diff:
        _update_cloud_task(job_id, subtask, {"status": "ready_no_diff", "applied": False})
    else:
        _update_cloud_task(job_id, subtask, {"status": "applied", "applied": True})
    _update_execution_task(job_id, task_name, {"returncode": 0})
    if subtask in ("risk_analysis", "risk_deception_analysis"):
        _set_status(job_id, "cloud_analysis_partial")
        if no_diff:
            observations = f"Cloud task ready with no diff ({task_id})."
            status_msg = "Cloud analysis ready (no diff)"
        else:
            observations = f"Cloud task applied locally ({task_id}). Diff: {diff_path}"
            status_msg = "Cloud analysis applied locally"
        _update_decision_payload(
            job_id,
            observations=observations,
            engineering_status=status_msg,
        )
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["task_flags"].add("analysis_done")
    elif subtask in ("next_step_planning", "planning"):
        _set_status(job_id, "cloud_planning_partial")
        if no_diff:
            rec = f"Cloud task ready with no diff ({task_id})."
            status_msg = "Cloud planning ready (no diff)"
        else:
            rec = f"Cloud task applied locally ({task_id}). Diff: {diff_path}"
            status_msg = "Cloud planning applied locally"
        _update_decision_payload(
            job_id,
            recommended_next_step=rec,
            engineering_status=status_msg,
        )
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["task_flags"].add("planning_done")
    _finalize_job_if_ready(job_id)


def _poll_cloud_tasks_local(job_id: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        tasks = dict(job.get("cloud_tasks", {}))
        flags = set(job.get("task_flags", set()))
    for subtask, entry in tasks.items():
        flag = _cloud_task_flag(subtask)
        if flag and flag in flags:
            continue
        if isinstance(entry, dict) and entry.get("applied"):
            continue
        task_id = entry.get("task_id") if isinstance(entry, dict) else None
        if not task_id:
            continue
        _poll_cloud_task_local(job_id, subtask, str(task_id))


def _write_job_meta(job: Dict[str, Any]) -> None:
    job_path = pathlib.Path(job["job_path"])
    payload = {
        "job_id": job["job_id"],
        "intent": job["intent"],
        "job_type": job["job_type"],
        "status": job["status"],
        "created_at": job["created_at"],
        "finished_at": job["finished_at"],
        "timestamps": job["timestamps"],
        "workspace": job["workspace"],
        "manifest_path": job["manifest_path"],
        "source": job.get("source", "unknown"),
    }
    write_text(job_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _write_manifest(job: Dict[str, Any]) -> None:
    manifest_path = pathlib.Path(job["manifest_path"])
    payload = {
        "job_id": job["job_id"],
        "intent": job["intent"],
        "job_type": job["job_type"],
        "created_at": job["created_at"],
        "finished_at": job["finished_at"],
        "status": job["status"],
        "execution": {"tasks": job["execution_tasks"]},
        "artifacts": job["artifacts"],
        "cloud_tasks": job.get("cloud_tasks", {}),
    }
    write_text(manifest_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _write_job_meta(job)
    _record_monitor_event(job, event="update")


def _update_job(job_id: str, updates: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.update(updates)
        _write_manifest(job)


def _set_status(job_id: str, status: str) -> None:
    now = _now_iso()
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["status"] = status
        job["timestamps"][status] = now
        if status == "cli_running":
            job["cli_timeout_notified"] = False
        _write_manifest(job)
    _enqueue_status(job_id, status)


def _enqueue_status(job_id: str, status: str, force: bool = False) -> None:
    if os.environ.get("MCP_SSE_STATUS_DISABLED", "").strip() == "1":
        return
    if status not in STATUS_LOG_WHITELIST:
        return
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        intent = job.get("intent", "")
    label = _resolve_status_label(job, status)
    if not force:
        with STATUS_LOG_LOCK:
            last = LAST_LOG_LABEL.get(job_id)
            if last == label:
                return
            LAST_LOG_LABEL[job_id] = label
    else:
        with STATUS_LOG_LOCK:
            LAST_LOG_LABEL[job_id] = label
    STATUS_QUEUE.put((job_id, status, intent))


def _completion_error(job: Dict[str, Any]) -> str:
    if not job:
        return ""
    if job.get("terminal_error"):
        payload = job.get("decision_payload") or {}
        status = (payload.get("engineering_status") or "").strip()
        return status or "Unknown error"
    payload = job.get("decision_payload") or {}
    status = (payload.get("engineering_status") or "").strip()
    if not status:
        return ""
    lowered = status.lower()
    for token in ("error", "exception", "timeout", "failed", "blocked"):
        if token in lowered:
            return status
    return ""


def _job_has_error(job: Dict[str, Any]) -> bool:
    return bool(_completion_error(job))


def _resolve_status_label(job: Dict[str, Any], status: str) -> str:
    label = STATUS_LABELS.get(status, status)
    if status == "decision_payload_complete" and _job_has_error(job):
        return "Error"
    return label


def _register_active_session() -> None:
    try:
        ctx = server.request_context
    except LookupError:
        return
    session = ctx.session
    with ACTIVE_SESSIONS_LOCK:
        ACTIVE_SESSIONS.add(session)


async def _broadcast_job_status(job_id: str, status: str, intent: str) -> None:
    suffix = ""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    label = _resolve_status_label(job, status) if job else STATUS_LABELS.get(status, status)
    if label == "Error" and job:
        error = _completion_error(job)
        if error:
            suffix = f" (error: {error})"
    message = f"{label}: {intent}{suffix}"
    await _broadcast_message(message)


async def _status_notifier() -> None:
    while True:
        job_id, status, intent = await anyio.to_thread.run_sync(STATUS_QUEUE.get)
        await _broadcast_job_status(job_id, status, intent)


async def _broadcast_message(message: str) -> None:
    with ACTIVE_SESSIONS_LOCK:
        sessions = list(ACTIVE_SESSIONS)
    if not sessions:
        return
    for session in sessions:
        try:
            await session.send_log_message(
                level="info",
                data=message,
                logger="thesis-mcp.job",
            )
        except Exception:
            with ACTIVE_SESSIONS_LOCK:
                ACTIVE_SESSIONS.discard(session)


def _enqueue_notice(message: str) -> None:
    if os.environ.get("MCP_SSE_STATUS_DISABLED", "").strip() == "1":
        return
    NOTICE_QUEUE.put(message)


def _mark_cloud_started(job_id: str) -> None:
    now = _now_iso()
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if job.get("cloud_started_at"):
            return
        job["cloud_started_at"] = now
        job["cloud_timeout_notified"] = False
        if CLOUD_RESULT_MODE == "local":
            job["cloud_local_started_at"] = now
            job["cloud_callback_started_at"] = None
        else:
            job["cloud_callback_started_at"] = now
            job["cloud_local_started_at"] = None
        _write_manifest(job)


def _mark_cloud_terminal(job_id: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["cloud_timeout_notified"] = True
        job["cloud_callback_started_at"] = None
        job["cloud_local_started_at"] = None
        _write_manifest(job)


async def _notice_notifier() -> None:
    while True:
        message = await anyio.to_thread.run_sync(NOTICE_QUEUE.get)
        await _broadcast_message(message)


async def _cloud_watchdog() -> None:
    while True:
        await anyio.sleep(CLOUD_WATCHDOG_POLL_SECONDS)
        now = datetime.datetime.now()
        with JOBS_LOCK:
            jobs = list(JOBS.values())
        for job in jobs:
            if job.get("status") == "decision_payload_complete":
                continue
            if WATCHDOG_HEARTBEAT_SECONDS > 0:
                job_id = job.get("job_id")
                if job_id:
                    with WATCHDOG_LAST_LOG_LOCK:
                        last = WATCHDOG_LAST_LOG_AT.get(job_id)
                        should_log = (
                            last is None
                            or (now - last).total_seconds()
                            >= WATCHDOG_HEARTBEAT_SECONDS
                        )
                        if should_log:
                            WATCHDOG_LAST_LOG_AT[job_id] = now
                    if should_log:
                        _enqueue_status(job_id, job.get("status", ""), force=True)
            job_id = job.get("job_id", "")
            if CLOUD_RESULT_MODE == "local" and job_id:
                await anyio.to_thread.run_sync(_poll_cloud_tasks_local, job_id)

            # Cloud timeout
            started_at = None
            if CLOUD_RESULT_MODE == "local":
                started_at = job.get("cloud_local_started_at") or job.get("cloud_started_at")
                last_update = None
                cloud_tasks = job.get("cloud_tasks", {})
                if isinstance(cloud_tasks, dict):
                    for entry in cloud_tasks.values():
                        if not isinstance(entry, dict):
                            continue
                        updated_at = entry.get("updated_at")
                        if not updated_at:
                            continue
                        try:
                            ts = datetime.datetime.fromisoformat(updated_at)
                        except ValueError:
                            continue
                        if not last_update or ts > last_update:
                            last_update = ts
            else:
                started_at = job.get("cloud_callback_started_at") or job.get(
                    "cloud_started_at"
                )
            if started_at and not job.get("cloud_timeout_notified"):
                try:
                    started = datetime.datetime.fromisoformat(started_at)
                except ValueError:
                    started = None
                timeout_seconds = (
                    CLOUD_LOCAL_STATUS_TIMEOUT_SECONDS
                    if CLOUD_RESULT_MODE == "local"
                    else (
                        CLOUD_CALLBACK_TIMEOUT_SECONDS
                        if job.get("cloud_callback_started_at")
                        else CLOUD_TIMEOUT_SECONDS
                    )
                )
                if (
                    CLOUD_RESULT_MODE == "local"
                    and last_update
                    and (now - last_update).total_seconds() < timeout_seconds
                ):
                    continue
                if started and (now - started).total_seconds() >= timeout_seconds:
                    with JOBS_LOCK:
                        job = JOBS.get(job_id)
                        if job:
                            job["cloud_timeout_notified"] = True
                    if CLOUD_RESULT_MODE == "local":
                        _finalize_job_error(job_id, "Cloud local status timeout")
                    else:
                        _finalize_job_error(job_id, "Cloud callback timeout")

            # CLI timeout
            if job.get("status") != "cli_running":
                continue
            if job.get("cli_timeout_notified"):
                continue
            started_at = (job.get("timestamps") or {}).get("cli_running")
            if not started_at:
                continue
            try:
                started = datetime.datetime.fromisoformat(started_at)
            except ValueError:
                continue
            if (now - started).total_seconds() < CLI_TIMEOUT_SECONDS:
                continue
            job_id = job.get("job_id", "")
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    continue
                job["cli_timeout_notified"] = True
            _finalize_job_error(job_id, "CLI execution timeout")


def _append_execution_task(job_id: str, task: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["execution_tasks"].append(task)
        _write_manifest(job)


def _update_execution_task(job_id: str, name: str, updates: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for task in job["execution_tasks"]:
            if task.get("name") == name:
                task.update(updates)
                break
        _write_manifest(job)


def _append_artifact(job_id: str, kind: str, path: pathlib.Path) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["artifacts"][kind].append(str(path))
        _write_manifest(job)


def _update_decision_payload(job_id: str, **kwargs: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["decision_payload"].update(kwargs)
        _write_manifest(job)


def _finalize_job_if_ready(job_id: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if job.get("status") == "decision_payload_complete":
            return
        if job.get("terminal_error"):
            return
        required = {"cli_done"}
        for task in job.get("execution_tasks", []):
            if task.get("type") != "codex_cloud":
                continue
            flag = _cloud_task_flag(task.get("name") or "")
            if flag:
                required.add(flag)
        if required.issubset(job["task_flags"]):
            job["status"] = "decision_payload_complete"
            job["finished_at"] = _now_iso()
            job["timestamps"]["decision_payload_complete"] = job["finished_at"]
            job["decision_payload"]["actions_taken"] = "cli + cloud completed"
            job["decision_payload"]["engineering_status"] = "Decision payload complete"
            job["decision_payload"]["chatgpt_judgement"] = "Ready for review"
            job["terminal_error"] = False
            _write_manifest(job)
            _enqueue_status(job_id, "decision_payload_complete")
            _maybe_notify_complete(job)
    # After releasing the lock, optionally auto-commit/push any changes produced by this job.
    try:
        _auto_git_commit_push(job)
    except Exception as exc:
        _eprint(f"auto-git: failed: {exc}")


def _finalize_job_error(job_id: str, reason: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if job.get("status") == "decision_payload_complete":
            return
        job["status"] = "decision_payload_complete"
        job["finished_at"] = _now_iso()
        job["timestamps"]["decision_payload_complete"] = job["finished_at"]
        job["decision_payload"]["engineering_status"] = reason
        job["decision_payload"]["chatgpt_judgement"] = "Error"
        job["terminal_error"] = True
        _write_manifest(job)
        _enqueue_status(job_id, "decision_payload_complete")
        _maybe_notify_complete(job)
    # Even on error, auto-commit/push can be useful to preserve any partial edits (opt-in).
    try:
        _auto_git_commit_push(job)
    except Exception as exc:
        _eprint(f"auto-git: failed: {exc}")


def _run_cli_task(job_id: str, cli_task: str | None, cli_args: List[str]) -> None:
    _set_status(job_id, "cli_running")
    job_dir = _job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = job_dir / "cli_stdout.log"
    stderr_path = job_dir / "cli_stderr.log"

    if cli_task:
        task_entry = {
            "type": "cli",
            "name": cli_task,
            "command": "run_task",
            "args": cli_args,
            "returncode": None,
        }
        _append_execution_task(job_id, task_entry)
        try:
            result = tool_run_task({"task": cli_task, "args": cli_args})
        except Exception as exc:
            write_text(stderr_path, f"{exc}\n")
            _append_artifact(job_id, "logs", stderr_path)
            _update_execution_task(job_id, cli_task, {"returncode": 1})
            _finalize_job_error(job_id, f"CLI exec exception: {exc}")
            return
        write_text(stdout_path, result.get("stdout", ""))
        write_text(stderr_path, result.get("stderr", ""))
        _append_artifact(job_id, "logs", stdout_path)
        _append_artifact(job_id, "logs", stderr_path)
        task_entry["returncode"] = result.get("returncode")
        _update_execution_task(job_id, cli_task, {"returncode": result.get("returncode")})
        if result.get("returncode") not in (0, None):
            _finalize_job_error(
                job_id, f"CLI exec failed: returncode {result.get('returncode')}"
            )
            return
        _update_decision_payload(
            job_id,
            actions_taken={"cli": "completed"},
            engineering_status="CLI completed",
        )
    else:
        task_entry = {
            "type": "cli",
            "name": "noop",
            "command": "noop",
            "args": [],
            "returncode": 0,
        }
        _append_execution_task(job_id, task_entry)
        write_text(stdout_path, "No CLI task provided; noop executed.\n")
        _append_artifact(job_id, "logs", stdout_path)
        _update_decision_payload(
            job_id,
            actions_taken={"cli": "noop"},
            engineering_status="CLI noop",
        )

    _set_status(job_id, "artifacts_ready")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job["task_flags"].add("cli_done")
    _finalize_job_if_ready(job_id)


def _run_cloud_analysis(job_id: str, intent: str) -> None:
    task_entry = {
        "type": "codex_cloud",
        "name": "risk_deception_analysis",
        "command": "codex_cloud",
        "args": [intent],
        "returncode": None,
    }
    _append_execution_task(job_id, task_entry)
    time.sleep(0.5)
    analysis = (
        "Speculative risk analysis (Codex Cloud placeholder): "
        f"consider confounds, false positives, and metric leakage for intent: {intent}"
    )
    _set_status(job_id, "cloud_analysis_partial")
    _update_decision_payload(
        job_id,
        observations=analysis,
        engineering_status="Cloud risk analysis partial",
        chatgpt_judgement="Pending full decision; risk analysis partial available.",
    )
    _update_execution_task(job_id, "risk_deception_analysis", {"returncode": 0})
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job["task_flags"].add("analysis_done")
    _finalize_job_if_ready(job_id)


def _run_cloud_planning(job_id: str, intent: str) -> None:
    task_entry = {
        "type": "codex_cloud",
        "name": "next_step_planning",
        "command": "codex_cloud",
        "args": [intent],
        "returncode": None,
    }
    _append_execution_task(job_id, task_entry)
    time.sleep(0.5)
    planning = (
        "Speculative planning (Codex Cloud placeholder): "
        f"draft next steps conditioned on outcomes for intent: {intent}"
    )
    _set_status(job_id, "cloud_planning_partial")
    _update_decision_payload(
        job_id,
        recommended_next_step=planning,
        engineering_status="Cloud planning partial",
    )
    _update_execution_task(job_id, "next_step_planning", {"returncode": 0})
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job["task_flags"].add("planning_done")
    _finalize_job_if_ready(job_id)


def create_job(
    intent: str,
    job_type: str,
    cli_task: str | None,
    cli_args: List[str],
    source: str = "api",
) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex
    created_at = _now_iso()
    job_dir = _job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = job_dir / "manifest.json"
    job_path = job_dir / "job.json"
    cloud_dir = job_dir / "cloud"
    cloud_dir.mkdir(parents=True, exist_ok=True)

    job = {
        "job_id": job_id,
        "intent": intent,
        "job_type": job_type,
        "source": source,
        "status": "job_created",
        "created_at": created_at,
        "finished_at": "",
        "timestamps": {"job_created": created_at},
        "execution_tasks": [],
        "artifacts": {"metrics": [], "plots": [], "logs": [], "code_diffs": []},
        "cloud_tasks": {},
        "manifest_path": str(manifest_path),
        "job_path": str(job_path),
        "workspace": str(job_dir),
        "decision_payload": {
            "job_id": job_id,
            "actions_taken": {"job": "created", "source": source},
            "artifacts": {},
            "observations": "",
            "engineering_status": "job_created",
            "chatgpt_judgement": "Pending",
            "recommended_next_step": "",
            "next_action": "Call submit_job to start execution, then poll get_job.",
        },
        "terminal_error": False,
        "task_flags": set(),
    }

    with JOBS_LOCK:
        JOBS[job_id] = job
    _write_manifest(job)

    return job


def job_payload(job: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(job["decision_payload"])
    payload["status"] = job["status"]
    payload["artifacts"] = job["artifacts"]
    payload["manifest_path"] = job["manifest_path"]
    payload["workspace"] = job["workspace"]
    payload["cloud_tasks"] = job.get("cloud_tasks", {})
    payload["source"] = job.get("source", "unknown")
    payload["policy"] = (
        "Use run_intent/create_job/submit_job/get_job only. Do not give manual "
        "instructions or paste code to the user; return job outputs and decisions."
    )
    return payload


# ----------------- Paths & IO -----------------
def get_roots() -> Tuple[pathlib.Path, pathlib.Path]:
    thesis_dir = os.environ.get("MCP_THESIS_DIR")
    ththesis_dir = os.environ.get("MCP_THTHESIS_DIR")
    if not thesis_dir or not ththesis_dir:
        raise RuntimeError("Missing env: MCP_THESIS_DIR and/or MCP_THTHESIS_DIR")
    thesis = pathlib.Path(thesis_dir).expanduser().resolve()
    ththesis = pathlib.Path(ththesis_dir).expanduser().resolve()
    return thesis, ththesis


def safe_join(root: pathlib.Path, rel: str) -> pathlib.Path:
    # rel can be "00_State/state.md" style
    p = (root / rel).resolve()
    if root not in p.parents and p != root:
        raise ValueError("Path escapes root")
    return p


def read_text(path: pathlib.Path, max_bytes=600_000) -> str:
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[:max_bytes]
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def write_text(path: pathlib.Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def append_text(path: pathlib.Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


def _results_root() -> pathlib.Path:
    _, ththesis = get_roots()
    return ththesis / "results"


def _monitor_paths() -> Tuple[pathlib.Path, pathlib.Path]:
    root = _results_root()
    return root / "monitor.jsonl", root / "research/state/kanban.md"


def _truncate_text(value: str, limit: int = 240) -> str:
    text = value or ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _task_state_label(task: Dict[str, Any]) -> str:
    rc = task.get("returncode")
    if rc is None:
        return "running"
    if rc == 0:
        return "ok"
    return f"error({rc})"


def _summarize_tasks(job: Dict[str, Any], task_type: str) -> List[str]:
    tasks = job.get("execution_tasks", [])
    if not tasks:
        return []
    seen: set[Tuple[str, str]] = set()
    entries: List[str] = []
    for task in reversed(tasks):
        if task.get("type") != task_type:
            continue
        name = (task.get("name") or "task").strip()
        key = (task_type, name)
        if key in seen:
            continue
        seen.add(key)
        if name == "noop" and len(seen) > 1:
            continue
        label = _task_state_label(task)
        entry = f"{name} [{label}]"
        if task_type == "codex_cloud":
            task_url = task.get("task_url")
            if not task_url:
                subtask = None
                if name == "risk_deception_analysis":
                    subtask = "risk_analysis"
                elif name == "next_step_planning":
                    subtask = "next_step_planning"
                if subtask:
                    cloud_entry = job.get("cloud_tasks", {}).get(subtask) or {}
                    task_url = cloud_entry.get("task_url")
            if task_url:
                entry = f"{entry} {task_url}"
        entries.append(entry)
    entries.reverse()
    return entries


def _job_has_task_type(job: Dict[str, Any], task_type: str) -> bool:
    tasks = job.get("execution_tasks", [])
    return any(t.get("type") == task_type for t in tasks)


def _active_task_names(job: Dict[str, Any], task_type: str) -> List[str]:
    tasks = job.get("execution_tasks", [])
    names: List[str] = []
    for task in tasks:
        if task.get("type") != task_type:
            continue
        if task.get("returncode") is not None:
            continue
        name = (task.get("name") or "task").strip()
        if name and name not in names:
            names.append(name)
    return names


def _write_monitor_md_snapshot() -> None:
    monitor_jsonl, kanban_path = _monitor_paths()
    kanban_path.parent.mkdir(parents=True, exist_ok=True)
    _, ththesis = get_roots()
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    append_only_existing = False
    if not jobs:
        append_only_existing = True
        jobs_root = _results_root() / "jobs"
        if jobs_root.exists():
            for manifest in jobs_root.glob("*/manifest.json"):
                try:
                    payload = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception:
                    continue
                job = {
                    "job_id": payload.get("job_id"),
                    "intent": payload.get("intent"),
                    "job_type": payload.get("job_type"),
                    "status": payload.get("status"),
                    "execution_tasks": payload.get("execution", {}).get("tasks", []),
                    "artifacts": payload.get("artifacts", {}),
                    "decision_payload": payload.get("decision_payload", {}),
                    "terminal_error": payload.get("terminal_error", False),
                }
                jobs.append(job)
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    active_jobs = [j for j in jobs if j.get("status") != "decision_payload_complete"]
    completed_jobs = [j for j in jobs if j.get("status") == "decision_payload_complete"]
    error_jobs = [j for j in completed_jobs if _job_has_error(j)]
    completed_jobs = [j for j in completed_jobs if j not in error_jobs]
    inbox_dir, _, _ = _inbox_dirs()
    pending_inbox = [
        p
        for p in inbox_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".json", ".txt"} and not p.name.startswith(".")
    ]

    # Jerry rule: exactly one tag per task, and only:
    # - #codexcli (local runs)
    # - #codexcloud (cloud runs)
    tag_pattern = re.compile(r"(#mcpserver|#codexcli|#codexcloud)", re.IGNORECASE)

    def _canonical_tag(tag: str) -> str:
        tag = (tag or "").strip()
        if not tag:
            return ""
        tag_lower = tag.lower()
        if tag_lower == "#codexcli":
            return "#codexcli"
        if tag_lower == "#codexcloud":
            return "#codexcloud"
        return tag

    def _select_preferred_tag(tags: List[str]) -> str:
        preferred = ["#codexcloud", "#codexcli"]
        for candidate in preferred:
            if candidate in tags:
                return _canonical_tag(candidate)
        # Default to local for any legacy/unknown tags.
        return "#codexcli"

    def _job_run_tag(job: Dict[str, Any]) -> str:
        if _job_has_task_type(job, "codex_cloud"):
            return "#codexcloud"
        if _job_has_task_type(job, "cli"):
            return "#codexcli"
        # Default to local tag; we no longer emit #mcpserver in Kanban.
        return "#codexcli"

    def _payload_artifacts(job: Dict[str, Any]) -> List[str]:
        artifacts = job.get("decision_payload", {}).get("artifacts")
        if isinstance(artifacts, list):
            return [str(a) for a in artifacts if str(a).strip()]
        if isinstance(artifacts, dict):
            paths: List[str] = []
            for value in artifacts.values():
                if isinstance(value, list):
                    paths.extend([str(v) for v in value if str(v).strip()])
                elif isinstance(value, str) and value.strip():
                    paths.append(value)
            return paths
        return []

    def _normalize_output_path(path_str: str) -> pathlib.Path:
        candidate = pathlib.Path(path_str)
        if candidate.is_absolute():
            return candidate
        return (ththesis / path_str).resolve()

    def _pick_output_from_dir(dir_path: pathlib.Path) -> str | None:
        if not dir_path.exists() or not dir_path.is_dir():
            return None
        patterns = [
            "*summary*.md",
            "*summary*.json",
            "*report*.md",
            "*metrics*.csv",
            "*metrics*.json",
            "*.md",
            "*.json",
            "*.csv",
        ]
        for pattern in patterns:
            matches = sorted(dir_path.glob(pattern))
            if matches:
                return str(matches[0].resolve())
        return str(dir_path.resolve())

    def _format_output_link(path_str: str) -> str | None:
        path_str = _strip_results_markdown(path_str)
        path = pathlib.Path(path_str)
        results_root = _results_root().resolve()
        if not path.is_absolute():
            path = (results_root / path).resolve()
        else:
            try:
                rel_to_ththesis = path.relative_to(ththesis)
            except ValueError:
                rel_to_ththesis = None
            if rel_to_ththesis is not None:
                candidate = (results_root / rel_to_ththesis).resolve()
                if candidate.exists():
                    path = candidate

        def _display_path(path_obj: pathlib.Path) -> str:
            # Jerry rule: Kanban links must use absolute paths.
            return str(path_obj.resolve())

        if path.suffix.lower() == ".json":
            # Avoid JSON in Kanban; link to parent folder instead.
            return f"[results]({_display_path(path.parent)})"
        if path.suffix.lower() == ".md":
            return f"[results]({_display_path(path)})"
        return f"[results]({_display_path(path)})"

    def _infer_outputs_from_intent(intent: str) -> List[str]:
        text = (intent or "").lower()
        outputs: List[str] = []
        if "phase 2-b" in text or "phase2-b" in text or "phase 2b" in text:
            candidate = ththesis / "results/phase2/phase2B_local_extrema/phase2b_local_extrema_summary.json"
            if candidate.exists():
                outputs.append(str(candidate))
        if "phase 2-c" in text or "phase2-c" in text or "phase 2c" in text:
            candidate = ththesis / "results/phase2/phase2C_stability/phase2C_stability_summary.md"
            if candidate.exists():
                outputs.append(str(candidate))
        if "phase 2-a" in text or "phase2-a" in text or "phase 2a" in text:
            candidate = ththesis / "results/phase2/phase2A_axis_stability/phase2A_axis_stability_summary.md"
            if candidate.exists():
                outputs.append(str(candidate))
        return outputs

    def _extract_results_paths_from_intent(intent: str) -> List[str]:
        if not intent:
            return []
        matches = re.findall(r"(results/[A-Za-z0-9_./-]+)", intent)
        cleaned: List[str] = []
        for match in matches:
            value = match.rstrip(").,;:")
            if value and value not in cleaned:
                cleaned.append(value)
        return cleaned

    def _job_output_links(job: Dict[str, Any]) -> List[str]:
        # Prefer explicit artifacts from decision payload.
        outputs = []
        for item in _payload_artifacts(job):
            if item:
                outputs.append(str(_normalize_output_path(item)))
        if outputs:
            return outputs

        # Next, look for output_dir/output_root in CLI args.
        for task in job.get("execution_tasks", []):
            if task.get("type") != "cli":
                continue
            for arg in task.get("args", []):
                if not isinstance(arg, str) or "=" not in arg:
                    continue
                key, value = arg.split("=", 1)
                key = key.strip()
                value = value.strip()
                if key in {"output_dir", "output_root"} and value:
                    candidate = _normalize_output_path(value)
                    picked = _pick_output_from_dir(candidate)
                    if picked:
                        return [picked]

        job_id = str(job.get("job_id") or "").strip()
        if job_id:
            job_root = _results_root() / job_id
            for candidate in (job_root / "cloud", job_root / "cli", job_root):
                picked = _pick_output_from_dir(candidate)
                if picked:
                    return [picked]

        outputs = _infer_outputs_from_intent(job.get("intent", ""))
        intent_paths = _extract_results_paths_from_intent(job.get("intent", ""))
        if intent_paths:
            for path_str in intent_paths:
                candidate = _normalize_output_path(path_str)
                if candidate.exists():
                    outputs.append(str(candidate))
        if outputs:
            seen: set[str] = set()
            deduped: List[str] = []
            for item in outputs:
                if item in seen:
                    continue
                seen.add(item)
                deduped.append(item)
            return deduped
        return outputs

    def format_active_item(job: Dict[str, Any]) -> str:
        intent = _truncate_text(job.get("intent", ""))
        tag = _job_run_tag(job)
        line = f"- [ ] **{intent or 'job'}**"
        if tag:
            line += f" {tag}"
        return line

    def format_completed_item(job: Dict[str, Any]) -> str:
        intent = _truncate_text(job.get("intent", ""))
        tag = _job_run_tag(job)
        line = f"- [x] **{intent or 'job'}**"
        if tag:
            line += f" {tag}"
        links = _job_output_links(job)
        if links:
            formatted = [l for l in (_format_output_link(p) for p in links) if l]
            if formatted:
                line += f" results: {', '.join(formatted)}"
        return line

    def format_error_item(job: Dict[str, Any]) -> str:
        intent = _truncate_text(job.get("intent", ""))
        tag = _job_run_tag(job)
        line = f"- [ ] **{intent or 'job'}**"
        if tag:
            line += f" {tag}"
        links = _job_output_links(job)
        if links:
            formatted = [l for l in (_format_output_link(p) for p in links) if l]
            if formatted:
                line += f" results: {', '.join(formatted)}"
        return line

    sections: Dict[str, List[str]] = {"MCP Server": [], "Codex Cli": [], "Codex Cloud": []}
    for job in active_jobs:
        sections["MCP Server"].append(format_active_item(job))
        parent = _truncate_text(job.get("intent", "")) or "job"
        for name in _active_task_names(job, "cli"):
            sections["Codex Cli"].append(f"- [ ] **{name}** → {parent}")
        for name in _active_task_names(job, "codex_cloud"):
            sections["Codex Cloud"].append(f"- [ ] **{name}** → {parent}")

    def _extract_titles(lines_in: List[str]) -> set[str]:
        titles: set[str] = set()
        for line in lines_in:
            if not line.lstrip().startswith("- ["):
                continue
            m = re.search(r"\*\*(.+?)\*\*", line)
            if m:
                title = m.group(1).strip()
                if title:
                    titles.add(title)
        return titles

    def _ensure_heading(lines_in: List[str], heading: str) -> int:
        for i, line in enumerate(lines_in):
            if line.strip() == heading:
                return i
        if lines_in and lines_in[-1].strip():
            lines_in.append("")
        lines_in.extend([heading, ""])
        return len(lines_in) - 2

    def _extract_line_title(line: str) -> str:
        m = re.search(r"\*\*(.+?)\*\*", line)
        return m.group(1).strip() if m else ""

    def _split_results_section(line: str) -> Tuple[str, str] | None:
        token = " results: "
        if token not in line:
            return None
        idx = line.rfind(token)
        head = line[:idx]
        tail = line[idx + len(token):]
        if not tail.strip():
            return None
        if "[results](" not in tail and "/" not in tail and ".md" not in tail:
            return None
        return head, tail

    def _extract_run_tag(line: str) -> str:
        tags = [tag.lower() for tag in tag_pattern.findall(line)]
        return _select_preferred_tag(tags)

    def _normalize_run_tag(line: str, override_tag: str = "") -> str:
        parts = _split_results_section(line)
        if parts:
            head, tail = parts
        else:
            head, tail = line, ""
        tags = [tag.lower() for tag in tag_pattern.findall(head)]
        chosen = _canonical_tag(override_tag) if override_tag else _select_preferred_tag(tags)
        head_clean = tag_pattern.sub("", head)
        head_clean = re.sub(r"\s{2,}", " ", head_clean).strip()
        if chosen:
            head_clean = f"{head_clean} {chosen}".rstrip()
        if tail:
            return head_clean + " results: " + tail
        return head_clean

    def _extract_links_from_line(line: str) -> List[str]:
        parts = _split_results_section(line)
        if not parts:
            return []
        _, tail = parts
        return [seg.strip() for seg in tail.split(",") if seg.strip()]

    def _strip_results_markdown(item: str) -> str:
        if item.startswith("[results](") and item.endswith(")"):
            return item[len("[results](") : -1].strip()
        return item.strip()

    def _normalize_results_line(line: str) -> str:
        parts = _split_results_section(line)
        if not parts:
            return line
        head, tail = parts
        raw_items = [seg.strip() for seg in tail.split(",") if seg.strip()]
        normalized = []
        for raw in raw_items:
            path_str = _strip_results_markdown(raw)
            formatted = _format_output_link(path_str)
            if formatted and formatted not in normalized:
                normalized.append(formatted)
        if not normalized:
            return head
        return head + " results: " + ", ".join(normalized)

    def _append_links(line: str, links: List[str]) -> str:
        if not links:
            return line
        existing_raw = _extract_links_from_line(line)
        existing = []
        for item in existing_raw:
            formatted = _format_output_link(_strip_results_markdown(item))
            if formatted and formatted not in existing:
                existing.append(formatted)
        new_links = []
        for item in links:
            formatted = _format_output_link(item)
            if formatted and formatted not in existing and formatted not in new_links:
                new_links.append(formatted)
        merged = existing + new_links
        if not merged:
            return line
        parts = _split_results_section(line)
        if parts:
            base, _ = parts
            return base + " results: " + ", ".join(merged)
        return line + " results: " + ", ".join(merged)

    def _insert_new_items(lines_in: List[str], heading: str, items: List[str], existing_titles: set[str]) -> None:
        if not items:
            return
        idx = _ensure_heading(lines_in, heading)
        insert_pos = idx + 1
        new_items = []
        for item in items:
            title = _extract_line_title(item)
            if title and title in existing_titles:
                # Update existing line with missing links/tags without overwriting user edits.
                for i, line in enumerate(lines_in):
                    if _extract_line_title(line) == title:
                        new_links = _extract_links_from_line(item)
                        updated = _append_links(line, new_links)
                        updated = _normalize_run_tag(updated, _extract_run_tag(item))
                        lines_in[i] = updated
                        break
                continue
            new_items.append(_normalize_run_tag(item, _extract_run_tag(item)))
            if title:
                existing_titles.add(title)
        if new_items and not append_only_existing:
            lines_in[insert_pos:insert_pos] = new_items

    if kanban_path.exists():
        existing = read_text(kanban_path)
        lines = existing.splitlines()
    else:
        lines = ["---", "kanban-plugin: list", "---", ""]

    existing_titles = _extract_titles(lines)

    _insert_new_items(lines, "## MCP Server", sections["MCP Server"], existing_titles)
    _insert_new_items(lines, "## Codex Cli", sections["Codex Cli"], existing_titles)
    _insert_new_items(lines, "## Codex Cloud", sections["Codex Cloud"], existing_titles)
    _insert_new_items(lines, "## Error", [format_error_item(j) for j in error_jobs[:12]], existing_titles)
    _insert_new_items(
        lines, "## Completed", [format_completed_item(j) for j in completed_jobs[:12]], existing_titles
    )

    # Normalize any existing results formatting (remove JSON links, enforce [results](...)).
    for idx, line in enumerate(lines):
        if " results: " in line:
            lines[idx] = _normalize_results_line(line)

    # Normalize run tags to a single canonical tag per line.
    for idx, line in enumerate(lines):
        if tag_pattern.search(line):
            lines[idx] = _normalize_run_tag(line)

    if "%% kanban:settings" not in "\n".join(lines):
        lines.extend(
            [
                "",
                "%% kanban:settings",
                "",
                "```",
                '{"kanban-plugin":"board","list-collapse":[false,false,false,false,false]}',
                "```",
                "",
                "%%",
                "",
            ]
        )

    write_text(kanban_path, "\n".join(lines).rstrip() + "\n")


def _record_monitor_event(job: Dict[str, Any], event: str, detail: str | None = None) -> None:
    try:
        monitor_jsonl, _ = _monitor_paths()
        monitor_jsonl.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ts": _now_iso(),
            "event": event,
            "job_id": job.get("job_id"),
            "status": job.get("status"),
            "job_type": job.get("job_type"),
            "intent": job.get("intent"),
            "detail": detail or "",
        }
        append_text(monitor_jsonl, json.dumps(payload, ensure_ascii=False) + "\n")
        _write_monitor_md_snapshot()
    except Exception as exc:
        _eprint(f"Monitor update failed: {exc}")


def _notify_enabled() -> bool:
    return os.environ.get("MCP_NOTIFY_ON_COMPLETE", "1").strip() == "1"


def _maybe_notify_complete(job: Dict[str, Any]) -> None:
    if job.get("notified_complete"):
        return
    if job.get("status") != "decision_payload_complete":
        return
    job["notified_complete"] = True
    if not _notify_enabled():
        return
    if sys.platform != "darwin":
        return
    title = "THThesis job complete"
    message = _truncate_text(job.get("intent", ""), limit=120)
    try:
        script = (
            f"display notification {json.dumps(message)} with title {json.dumps(title)}"
        )
        subprocess.run(["osascript", "-e", script], check=False)
    except Exception as exc:
        _eprint(f"Completion notification failed: {exc}")


def _auto_git_enabled() -> bool:
    return os.environ.get("MCP_AUTO_GIT_PUSH", "0").strip() == "1"


def _auto_git_commit_push(job: Dict[str, Any]) -> None:
    """
    Auto stage + commit + push after a job completes.

    Notes:
    - opt-in only via MCP_AUTO_GIT_PUSH=1
    - we stage a thesis-focused allowlist (avoid committing huge results/jobs)
    - if push fails (auth/network), we log to stderr but do not fail the job
    """
    if not _auto_git_enabled():
        return
    try:
        _, ththesis = get_roots()
    except Exception:
        return

    repo_root = pathlib.Path(ththesis).resolve()
    if not (repo_root / ".git").exists():
        return

    def _run(cmd: List[str], timeout: int = 60) -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )

    inside = _run(["git", "rev-parse", "--is-inside-work-tree"])
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return

    add = _run(
        [
            "git",
            "add",
            "-A",
            "--",
            "Thesis",
            "scripts",
            "src",
            "configs",
            "README.md",
            "start-thesis-mcp.sh",
            "thesis_mcp_server.py",
            "research/state/kanban.md",
            "results/*.md",
            "results/*/*.md",
            ":(exclude)results/jobs",
            ":(exclude)results/jobs/**",
            ":(exclude)results/**/per_dataset",
            ":(exclude)results/**/per_dataset/**",
        ]
    )
    if add.returncode != 0:
        _eprint(f"auto-git: add failed: {add.stderr.strip()}")
        return

    status = _run(["git", "status", "--porcelain"])
    if status.returncode != 0 or not status.stdout.strip():
        return

    job_id = str(job.get("job_id") or "").strip()
    intent = _truncate_text(str(job.get("intent") or "").strip(), limit=80)
    outcome = "error" if job.get("terminal_error") else "ok"
    msg = f"auto: {outcome} {job_id} {intent}".strip()

    commit = _run(["git", "commit", "-m", msg], timeout=120)
    if commit.returncode != 0:
        _eprint(f"auto-git: commit skipped/failed: {commit.stderr.strip()}")
        return

    push = _run(["git", "push"], timeout=300)
    if push.returncode != 0:
        _eprint(f"auto-git: push failed: {push.stderr.strip()}")


def _inbox_dirs() -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root = _results_root()
    inbox_dir = root / "inbox"
    processed_dir = inbox_dir / "processed"
    error_dir = inbox_dir / "error"
    for p in (inbox_dir, processed_dir, error_dir):
        p.mkdir(parents=True, exist_ok=True)
    return inbox_dir, processed_dir, error_dir


def _load_inbox_request(path: pathlib.Path) -> Dict[str, Any]:
    if path.suffix.lower() == ".txt":
        return {"intent": read_text(path).strip()}
    return json.loads(read_text(path))


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _process_inbox_file(path: pathlib.Path) -> None:
    inbox_dir, processed_dir, error_dir = _inbox_dirs()
    try:
        payload = _load_inbox_request(path)
        intent = (payload.get("intent") or "").strip()
        if not intent:
            raise ValueError("Missing intent")
        job_type = (payload.get("job_type") or "auto").strip()
        if job_type == "auto":
            job_type = _infer_job_type(intent)
        if job_type not in JOB_TYPES:
            raise ValueError(f"job_type must be one of: {sorted(JOB_TYPES)} or 'auto'")
        cli_task = (payload.get("cli_task") or "").strip() or None
        cli_args = payload.get("cli_args") or []
        if not isinstance(cli_args, list):
            raise ValueError("cli_args must be array of strings")
        # Supervisor-originated tasks: default local-first (start_cloud=false)
        default_start_cloud = payload.get("source") != "supervisor"
        start_cloud = _parse_bool(payload.get("start_cloud", default_start_cloud), default=default_start_cloud)
        cloud_subtasks = payload.get("cloud_subtasks")

        job = create_job(intent, job_type, None, [], source="inbox")
        submit_args = {
            "job_id": job["job_id"],
            "cli_task": cli_task,
            "cli_args": cli_args,
            "start_cloud": start_cloud,
            "cloud_subtasks": cloud_subtasks,
        }
        handle_tools_call("submit_job", submit_args)
        ack = {
            "job_id": job["job_id"],
            "intent": intent,
            "job_type": job_type,
            "start_cloud": start_cloud,
            "created_at": job["created_at"],
            "status": job["status"],
            "workspace": job["workspace"],
            "manifest_path": job["manifest_path"],
        }
        ack_path = processed_dir / f"{path.stem}__{job['job_id']}.json"
        write_text(ack_path, json.dumps(ack, ensure_ascii=False, indent=2) + "\n")
        path.unlink(missing_ok=True)
        _record_monitor_event(job, event="inbox_submitted", detail=path.name)
    except Exception as exc:
        err_path = error_dir / f"{path.stem}_error.txt"
        write_text(err_path, f"{exc}\n")
        try:
            path.rename(error_dir / path.name)
        except Exception:
            pass
        _eprint(f"Inbox processing failed for {path.name}: {exc}")


def _run_inbox_loop() -> None:
    while True:
        try:
            inbox_dir, _, _ = _inbox_dirs()
            for path in sorted(inbox_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.name.startswith("."):
                    continue
                if path.suffix.lower() not in {".json", ".txt"}:
                    continue
                _process_inbox_file(path)
        except Exception as exc:
            _eprint(f"Inbox watcher error: {exc}")
        time.sleep(INBOX_POLL_SECONDS)


def start_inbox_watcher() -> None:
    if os.environ.get("MCP_INBOX_DISABLED", "").strip() == "1":
        return
    thread = threading.Thread(target=_run_inbox_loop, daemon=True)
    thread.start()


# ----------------- A) State & Memory -----------------
def tool_load_workspace_state(_: Dict[str, Any]) -> Dict[str, Any]:
    thesis, ththesis = get_roots()
    state_dir = thesis / "research/state"
    files = {
        "state": state_dir / "state.md",
        "decisions": state_dir / "decisions.md",
        "backlog": state_dir / "backlog.md",
        "constraints": state_dir / "constraints.md",
        "directory_structure": thesis / "Directory-Structure.md",
    }
    out = {k: (read_text(p) if p.exists() else "") for k, p in files.items()}
    return {
        "thesis_dir": str(thesis),
        "ththesis_dir": str(ththesis),
        "files": out,
        "summary_hint": "Return current research status / paused point / next steps based on backlog + state.",
    }


def tool_load_shorthand_rules(_: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    path = thesis / "shorthand.md"
    return {
        "path": str(path),
        "content": read_text(path) if path.exists() else "",
        "note": "These are the chat shorthand rules. Follow them for this session.",
    }


def tool_append_mcp_log(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    date = args.get("date") or now_date_str()
    content = args.get("content", "").rstrip() + "\n"
    path = thesis / "archive/mcp-logs" / f"{date}.md"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    append_text(path, f"\n## {stamp}\n{content}\n")
    return {"written_to": str(path)}


# ----------------- B) Thinking & Research record -----------------
def tool_append_daily_notes(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    content = args.get("content", "").rstrip() + "\n"
    path = thesis / "research/notes/daily-notes.md"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    append_text(path, f"\n## {stamp}\n{content}\n")
    return {"written_to": str(path)}


DEFAULT_THESIS_KANBAN_PATH = "/Users/jerry/Desktop/THThesis/research/state/kanban.md"


def tool_append_thesis_kanban_conversation(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    rel_path = (args.get("path") or DEFAULT_THESIS_KANBAN_PATH).strip()
    lane = (args.get("lane") or "").strip()
    title = (args.get("title") or "").strip()
    checked = bool(args.get("checked", False))
    link = (args.get("link") or "").strip()
    notes = (args.get("notes") or "").strip()
    date = (args.get("date") or "").strip()
    run_tag = (args.get("run_tag") or "").strip().lower()

    if not lane or not title:
        raise ValueError("Missing required fields: lane and title")

    # Enforce a single run tag (#codexcli or #codexcloud) and strip legacy tags.
    tag_pattern = re.compile(r"(#mcpserver|#codexcli|#codexcloud)", re.IGNORECASE)
    title_clean = tag_pattern.sub("", title).strip()
    notes_clean = tag_pattern.sub("", notes).strip()

    if run_tag not in {"#codexcli", "#codexcloud"}:
        raise ValueError("Missing required field: run_tag (#codexcli or #codexcloud)")
    selected_tag = run_tag

    entry = f"- [{'x' if checked else ' '}] **{title_clean}**"
    if selected_tag:
        entry += f" {selected_tag}"

    # Jerry preference: keep Kanban as single-line items (no <br> blocks).
    # If a link/path is provided, attach it as a results link.
    if link:
        link_str = link.strip()
        if link_str.startswith("[results](") and link_str.endswith(")"):
            entry += f" results: {link_str}"
        elif "/" in link_str:
            entry += f" results: [results]({link_str})"
        else:
            # non-path link: keep as-is, but still under "results:" for consistency
            entry += f" results: {link_str}"

    candidate = pathlib.Path(rel_path)
    path = (
        candidate.expanduser().resolve()
        if candidate.is_absolute()
        else safe_join(thesis, rel_path)
    )
    md = read_text(path) if path.exists() else ""
    lines = md.splitlines()

    lane_heading = f"## {lane}"

    def _find_heading_index(
        heading: str, start: int = 0, end: Optional[int] = None
    ) -> Optional[int]:
        end = len(lines) if end is None else end
        for i in range(start, end):
            if lines[i].strip() == heading:
                return i
        return None

    lane_idx = _find_heading_index(lane_heading)
    if lane_idx is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([lane_heading, ""])
        lane_idx = _find_heading_index(lane_heading)

    lane_end = len(lines)
    for i in range(lane_idx + 1, len(lines)):
        if lines[i].startswith("## ") and lines[i].strip() != lane_heading:
            lane_end = i
            break

    insert_pos = lane_end
    while insert_pos > lane_idx + 1 and lines[insert_pos - 1].strip() == "":
        insert_pos -= 1
    lines.insert(insert_pos, entry)

    write_text(path, "\n".join(lines).rstrip() + "\n")
    return {"written_to": str(path), "lane": lane, "entry": entry}


def tool_propose_research_phase_note(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Proposes a formal note (does NOT write by default).
    Optionally can write if approval == "APPROVE_RESEARCH_PHASE_NOTE".
    """
    thesis, _ = get_roots()
    title = (args.get("title") or "").strip()
    motivation = (args.get("motivation") or "").strip()
    what_done = (args.get("what_was_done") or "").strip()
    why = (args.get("why_this_approach") or "").strip()
    alternatives = (args.get("alternatives_considered") or "").strip()
    outcome = (args.get("outcome") or "").strip()

    if not title:
        title = f"research-note-{now_date_str()}"

    # filename safe
    slug = re.sub(r"[^a-zA-Z0-9-_]+", "-", title).strip("-").lower()
    filename = f"{now_date_str()}_{slug}.md"
    rel_path = f"research/phases/{filename}"
    full_path = thesis / rel_path

    content = (
        f"# {title}\n\n"
        f"## Motivation\n{motivation or '- (TBD)'}\n\n"
        f"## What was done\n{what_done or '- (TBD)'}\n\n"
        f"## Why this approach\n{why or '- (TBD)'}\n\n"
        f"## Alternatives considered\n{alternatives or '- (TBD)'}\n\n"
        f"## Outcome\n{outcome or '- (TBD)'}\n"
    )

    approval = args.get("approval")
    if approval == "APPROVE_RESEARCH_PHASE_NOTE":
        write_text(full_path, content)
        return {"proposed_path": str(full_path), "written": True}
    return {"proposed_path": str(full_path), "written": False, "content": content}


# ----------------- C) Consensus & Progress control -----------------
def tool_propose_state_update(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return proposed patches (unified diffs) for state/decisions/backlog.
    Does NOT write.
    """
    thesis, _ = get_roots()
    state_dir = thesis / "research/state"

    proposals = args.get("proposals")
    # proposals: [{"file":"state.md","append":"...","rationale":"...","confidence":0.9}, ...]
    # Optional: {"section_title":"Next State (Tentative)","replace_content":"..."} for targeted replace.
    if not isinstance(proposals, list):
        raise ValueError("proposals must be a list")

    def _replace_section(md: str, section_title: str, replace_content: str) -> str:
        lines = md.splitlines()
        heading = f"## {section_title}".strip()
        start = None
        for i, line in enumerate(lines):
            if line.strip() == heading:
                start = i
                break
        if start is None:
            block = [heading, "", replace_content.rstrip()]
            return (
                (md.rstrip() + "\n\n" + "\n".join(block) + "\n")
                if md.strip()
                else ("\n".join(block) + "\n")
            )

        end = len(lines)
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("## "):
                end = j
                break
        new_block = [heading, "", replace_content.rstrip()]
        new_lines = lines[:start] + new_block + lines[end:]
        return "\n".join(new_lines).rstrip() + "\n"

    out = []
    for item in proposals:
        target = item.get("file")
        append = (item.get("append") or "").rstrip()
        section_title = (item.get("section_title") or "").strip()
        replace_content = (item.get("replace_content") or "").rstrip()
        rationale = item.get("rationale")
        confidence = item.get("confidence")
        if target not in ("state.md", "decisions.md", "backlog.md"):
            raise ValueError("file must be one of: state.md, decisions.md, backlog.md")

        path = state_dir / target
        old = read_text(path) if path.exists() else ""
        if section_title and replace_content:
            new = _replace_section(old, section_title, replace_content)
        elif append:
            new = old.rstrip() + "\n\n" + append + "\n"
        else:
            new = old

        diff = "\n".join(
            difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=target,
                tofile=target,
                lineterm="",
            )
        )

        out.append(
            {
                "file": str(path),
                "rationale": rationale,
                "confidence": confidence,
                "diff": diff,
            }
        )

    return {
        "patches": out,
        "note": "Use these diffs for manual approval & application.",
    }


def tool_apply_state_update(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply state/decisions/backlog updates only when approval == "定案".
    """
    approval = args.get("approval")
    if approval != "定案":
        raise ValueError("Missing or invalid approval. Set approval='定案' to apply.")
    proposals = args.get("proposals")
    if not isinstance(proposals, list):
        raise ValueError("proposals must be a list")

    thesis, _ = get_roots()
    state_dir = thesis / "research/state"
    applied = []

    def _replace_section(md: str, section_title: str, replace_content: str) -> str:
        lines = md.splitlines()
        heading = f"## {section_title}".strip()
        start = None
        for i, line in enumerate(lines):
            if line.strip() == heading:
                start = i
                break
        if start is None:
            block = [heading, "", replace_content.rstrip()]
            return (
                (md.rstrip() + "\n\n" + "\n".join(block) + "\n")
                if md.strip()
                else ("\n".join(block) + "\n")
            )

        end = len(lines)
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("## "):
                end = j
                break
        new_block = [heading, "", replace_content.rstrip()]
        new_lines = lines[:start] + new_block + lines[end:]
        return "\n".join(new_lines).rstrip() + "\n"

    for item in proposals:
        target = item.get("file")
        append = (item.get("append") or "").rstrip()
        section_title = (item.get("section_title") or "").strip()
        replace_content = (item.get("replace_content") or "").rstrip()
        if target not in ("state.md", "decisions.md", "backlog.md"):
            raise ValueError("file must be one of: state.md, decisions.md, backlog.md")
        path = state_dir / target
        old = read_text(path) if path.exists() else ""
        if section_title and replace_content:
            new = _replace_section(old, section_title, replace_content)
        elif append:
            new = old.rstrip() + "\n\n" + append + "\n"
        else:
            new = old
        write_text(path, new)
        applied.append(str(path))

    return {"applied": applied}


# ----------------- Codex Cloud Callback Server -----------------
def _selftest_create_job_and_callback() -> None:
    try:
        token = (os.environ.get("MCP_TOKEN") or "").strip()
        job = create_job("mcp_callback_selftest", "experiment", None, [], source="selftest")
        job_id = job["job_id"]

        try:
            handle_tools_call(
                "submit_job",
                {
                    "job_id": job_id,
                    "cli_task": None,
                    "cli_args": [],
                    "start_cloud": False,
                },
            )
        except Exception as exc:
            _eprint(f"[SELFTEST] submit_job failed: {exc}")
            return

        url = f"http://127.0.0.1:{CLOUD_CALLBACK_PORT}/codex/callback"
        payload = {
            "job_id": job_id,
            "subtask": "risk_analysis",
            "status": "success",
            "content": {
                "summary": "selftest",
                "details": "selftest callback",
                "artifacts": [],
            },
        }
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-MCP-TOKEN"] = token

        resp = None
        for _ in range(10):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=3)
            except Exception:
                resp = None
            if resp is not None and resp.status_code == 200:
                break
            time.sleep(0.5)

        if resp is None or resp.status_code != 200:
            status = resp.status_code if resp is not None else "no_response"
            body = resp.text if resp is not None else ""
            _eprint(f"[SELFTEST] callback POST failed status={status} body={body}")
            return

        status = None
        flags = []
        observations = ""
        for _ in range(20):
            with JOBS_LOCK:
                j = JOBS.get(job_id)
                status = j.get("status") if j else None
                flags = sorted(list(j.get("task_flags", []))) if j else []
                observations = (
                    (j or {})
                    .get("decision_payload", {})
                    .get("observations", "")
                )
            if status and "selftest callback" in str(observations):
                break
            time.sleep(0.25)

        allowed = {
            "cloud_analysis_partial",
            "cloud_planning_partial",
            "artifacts_ready",
            "decision_payload_complete",
        }
        if (
            not status
            or status not in allowed
            or "selftest callback" not in str(observations)
        ):
            _eprint(
                f"[SELFTEST] callback processed but job not updated job_id={job_id} status={status}"
            )
            return

        _eprint(f"[SELFTEST] OK job_id={job_id} status={status} flags={flags}")
    except Exception as exc:
        _eprint(f"[SELFTEST] ERROR {exc}")


def _selftest_kanban_and_notify() -> None:
    try:
        job_active = create_job(
            "kanban_selftest_active", "mixed", None, [], source="selftest"
        )
        _append_execution_task(
            job_active["job_id"],
            {
                "type": "cli",
                "name": "noop",
                "command": "noop",
                "args": [],
                "returncode": None,
            },
        )
        _append_execution_task(
            job_active["job_id"],
            {
                "type": "codex_cloud",
                "name": "risk_deception_analysis",
                "command": "codex_cloud",
                "args": [job_active["intent"]],
                "returncode": None,
            },
        )
        _set_status(job_active["job_id"], "cli_running")
        with JOBS_LOCK:
            job = JOBS.get(job_active["job_id"])
            if job:
                for task in job.get("execution_tasks", []):
                    task["returncode"] = 0
                job["task_flags"].update({"cli_done", "analysis_done", "planning_done"})
                job["decision_payload"]["chatgpt_judgement"] = "kanban selftest complete"
                _write_manifest(job)
        _finalize_job_if_ready(job_active["job_id"])

        _write_monitor_md_snapshot()
        _eprint("[KANBAN-TEST] OK")
    except Exception as exc:
        _eprint(f"[KANBAN-TEST] ERROR {exc}")


class CodexCallbackHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Avoid noisy stderr output in stdio server mode.
        return

    def _send(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/codex/callback":
            self._send(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return

        token_header = self.headers.get("X-MCP-TOKEN")
        token_body = payload.get("token")
        expected = os.environ.get("MCP_TOKEN")
        if expected and (token_header != expected and token_body != expected):
            self._send(HTTPStatus.UNAUTHORIZED, {"error": "invalid_token"})
            return

        job_id = (payload.get("job_id") or "").strip()
        subtask = (payload.get("subtask") or "").strip() or "cloud_callback"
        status = (payload.get("status") or "").strip().lower()
        content = payload.get("content")
        if not job_id:
            self._send(HTTPStatus.BAD_REQUEST, {"error": "missing_job_id"})
            return

        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            self._send(HTTPStatus.NOT_FOUND, {"error": "unknown_job_id"})
            return

        job_dir = pathlib.Path(job["workspace"])
        cloud_dir = job_dir / "cloud"
        cloud_dir.mkdir(parents=True, exist_ok=True)
        out_path = cloud_dir / f"{subtask}.json"
        write_text(out_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        _append_artifact(job_id, "logs", out_path)

        if isinstance(content, str) and content.strip():
            md_path = cloud_dir / f"{subtask}.md"
            write_text(md_path, content.rstrip() + "\n")
            _append_artifact(job_id, "logs", md_path)

        if status and status not in ("success", "ok", "completed"):
            if subtask in ("risk_analysis", "risk_deception_analysis"):
                _update_execution_task(job_id, "risk_deception_analysis", {"returncode": 1})
            elif subtask in ("next_step_planning", "planning"):
                _update_execution_task(job_id, "next_step_planning", {"returncode": 1})
            reason = f"Cloud callback error ({subtask}): {status}"
            if isinstance(content, str) and content.strip():
                reason = f"{reason} - {content.strip()}"
            _finalize_job_error(job_id, reason)
            self._send(HTTPStatus.OK, {"ok": True, "job_id": job_id, "subtask": subtask})
            return

        if subtask in ("risk_analysis", "risk_deception_analysis"):
            _set_status(job_id, "cloud_analysis_partial")
            _update_decision_payload(
                job_id,
                observations=str(content)
                if content is not None
                else "Cloud analysis callback received.",
                engineering_status="Cloud analysis callback received",
            )
            _update_execution_task(job_id, "risk_deception_analysis", {"returncode": 0})
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job:
                    job["task_flags"].add("analysis_done")
        elif subtask in ("next_step_planning", "planning"):
            _set_status(job_id, "cloud_planning_partial")
            _update_decision_payload(
                job_id,
                recommended_next_step=str(content)
                if content is not None
                else "Cloud planning callback received.",
                engineering_status="Cloud planning callback received",
            )
            _update_execution_task(job_id, "next_step_planning", {"returncode": 0})
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job:
                    job["task_flags"].add("planning_done")
        else:
            _update_decision_payload(
                job_id,
                engineering_status=f"Cloud callback received: {subtask}",
            )

        _finalize_job_if_ready(job_id)
        self._send(HTTPStatus.OK, {"ok": True, "job_id": job_id, "subtask": subtask})


def start_callback_server() -> None:
    try:
        server_address = ("127.0.0.1", CLOUD_CALLBACK_PORT)
        httpd = ThreadingHTTPServer(server_address, CodexCallbackHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
    except OSError as exc:
        _eprint(f"Callback server failed to start on {CLOUD_CALLBACK_PORT}: {exc}")


def _normalize_callback_url(url: str) -> str:
    url = (url or "").strip()
    if "://" not in url:
        url = f"https://{url}"
    if url.endswith("/"):
        url = url[:-1]
    if not url.endswith("/codex/callback"):
        url = f"{url}/codex/callback"
    return url


def _cloud_callback_url() -> str:
    env_url = os.environ.get("MCP_CALLBACK_URL", "").strip()
    if env_url:
        return _normalize_callback_url(env_url)
    return "https://dove-causal-reliably.ngrok-free.app/codex/callback"


def _trigger_codex_cloud(job_id: str, intent: str, subtask: str) -> None:
    env_id = os.environ.get("MCP_CODEX_ENV_ID", "").strip()
    callback_url = _cloud_callback_url()
    token = os.environ.get("MCP_TOKEN", "")
    cloud_dir = _job_dir(job_id) / "cloud"
    outbox_dir = cloud_dir / "outbox"
    cloud_dir.mkdir(parents=True, exist_ok=True)
    outbox_dir.mkdir(parents=True, exist_ok=True)
    _mark_cloud_started(job_id)

    _, ththesis = get_roots()
    prompt = (
        "ROLE: Codex Cloud subtask\n"
        f"JOB_ID: {job_id}\n"
        f"SUBTASK: {subtask}\n"
        f"INTENT: {intent}\n\n"
        "TASK:\n"
        "Complete the subtask.\n\n"
    )
    if CLOUD_RESULT_MODE == "local":
        prompt += (
            "RESULT DELIVERY:\n"
            "Do not send a callback. Results will be retrieved locally via codex cloud.\n"
        )
    else:
        prompt += (
            "CALLBACK:\n"
            f"- URL: {callback_url}\n"
            f"- Header: X-MCP-TOKEN: {token}\n"
            '- Body JSON: {"job_id":"...","subtask":"...","status":"success","content":{"summary":"...","details":"...","artifacts":["..."]}}\n'
        )

    out_path = outbox_dir / f"{subtask}_request.json"
    write_text(
        out_path,
        json.dumps(
            {
                "job_id": job_id,
                "intent": intent,
                "subtask": subtask,
                "callback_url": callback_url,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    _append_artifact(job_id, "logs", out_path)

    task_name = (
        "risk_deception_analysis"
        if subtask == "risk_analysis"
        else "next_step_planning"
    )
    planned_args = ["--env", env_id if env_id else "<MCP_CODEX_ENV_ID>", prompt]
    _update_execution_task(
        job_id,
        task_name,
        {"command": "codex cloud exec", "args": planned_args},
    )

    if not env_id:
        err_path = outbox_dir / f"{subtask}_error.txt"
        err_msg = "Missing MCP_CODEX_ENV_ID for codex cloud exec."
        write_text(err_path, err_msg + "\n")
        _append_artifact(job_id, "logs", err_path)
        _update_execution_task(job_id, task_name, {"returncode": 1})
        _mark_cloud_terminal(job_id)
        _finalize_job_error(job_id, f"Cloud exec blocked: {err_msg}")
        return

    cmd = ["codex", "cloud", "exec", "--env", env_id, prompt]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ththesis),
            capture_output=True,
            text=True,
            timeout=3600,
        )
        stdout_path = cloud_dir / f"{subtask}_stdout.log"
        stderr_path = cloud_dir / f"{subtask}_stderr.log"
        write_text(stdout_path, proc.stdout or "")
        write_text(stderr_path, proc.stderr or "")
        _append_artifact(job_id, "logs", stdout_path)
        _append_artifact(job_id, "logs", stderr_path)
        task_url = _extract_cloud_task_url(proc.stdout or "")
        if task_url:
            url_path = cloud_dir / f"{subtask}_task_url.txt"
            write_text(url_path, task_url + "\n")
            _append_artifact(job_id, "logs", url_path)
            _record_cloud_task(job_id, subtask, task_url)
            _update_execution_task(job_id, task_name, {"task_url": task_url})
        elif CLOUD_RESULT_MODE == "local":
            err_msg = "Missing Codex Cloud task URL; cannot poll locally."
            err_path = cloud_dir / f"{subtask}_task_url_error.txt"
            write_text(err_path, err_msg + "\n")
            _append_artifact(job_id, "logs", err_path)
            _update_execution_task(job_id, task_name, {"returncode": 1})
            _mark_cloud_terminal(job_id)
            _finalize_job_error(job_id, f"Cloud exec failed: {err_msg}")
            return
        effective_rc = proc.returncode
        if proc.returncode != 0 and task_url:
            warn_path = cloud_dir / f"{subtask}_exec_warning.txt"
            write_text(
                warn_path,
                f"codex cloud exec returned {proc.returncode} but task URL exists; continuing.\n",
            )
            _append_artifact(job_id, "logs", warn_path)
            effective_rc = 0
        _update_execution_task(job_id, task_name, {"returncode": effective_rc})
        if effective_rc != 0:
            err_msg = f"codex cloud exec failed (returncode {proc.returncode})"
            _mark_cloud_terminal(job_id)
            _finalize_job_error(job_id, f"Cloud exec failed: {err_msg}")
    except Exception as exc:
        err_path = cloud_dir / f"{subtask}_exec_error.txt"
        err_msg = str(exc)
        write_text(err_path, f"{err_msg}\n")
        _append_artifact(job_id, "logs", err_path)
        _update_execution_task(job_id, task_name, {"returncode": 1})
        _mark_cloud_terminal(job_id)
        _finalize_job_error(job_id, f"Cloud exec exception: {err_msg}")


def tool_get_state_next_state(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the 'Next State (Tentative)' section from research/state/state.md.
    """
    thesis, _ = get_roots()
    state_path = thesis / "research/state" / "state.md"
    state_md = read_text(state_path) if state_path.exists() else ""
    heading = "## Next State (Tentative)"
    lines = state_md.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == heading:
            start = i
            break
    if start is None:
        return {"found": False, "content": "", "note": "Section not found."}
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    content = "\n".join(lines[start + 1 : end]).strip()
    return {"found": True, "content": content}


# ----------- Codex Cloud Prompt Tools (C) -----------
def tool_generate_codex_cloud_state_check_prompt(
    args: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate a Codex Cloud prompt for senior-researcher state sanity check.
    Reads research/state/state.md.
    """
    thesis, _ = get_roots()
    state_path = thesis / "research/state" / "state.md"
    state_md = read_text(state_path) if state_path.exists() else ""
    research_background = args.get("research_background", "")
    what_we_think = args.get("what_we_think", "")
    assumptions = args.get("assumptions", "")
    extra_context = args.get("extra_context", "")
    # mode is reserved, not used
    # Compose the template
    prompt = (
        "ROLE:\n"
        "You are a senior researcher with extensive experience in this field.\n"
        "Your role is NOT to review a paper, but to evaluate whether a research idea or direction is worth further investment.\n\n"
        "GOAL:\n"
        "Assess whether the current research state is worth pursuing further, based on novelty, feasibility, and existing knowledge.\n\n"
        "CONTEXT:\n"
        "Current research state (from state.md):\n"
        "<<<STATE_MD>>>\n\n"
        "Research background:\n"
        "<<<RESEARCH_BACKGROUND>>>\n\n"
        "What we think so far:\n"
        "<<<WHAT_WE_THINK>>>\n\n"
        "ASSUMPTIONS:\n"
        "<<<ASSUMPTIONS>>>\n\n"
        "Extra context:\n"
        "<<<EXTRA_CONTEXT>>>\n\n"
        "TASKS:\n"
        "1. Evaluate whether this research direction is worth pursuing further.\n"
        "2. Check if similar conclusions or solutions are already well-established in existing research.\n"
        "3. Identify what is genuinely unknown or underexplored, if any.\n"
        "4. Assess the expected research payoff versus time/effort cost.\n"
        "5. Decide whether this should move forward into concrete experiments.\n\n"
        "DECISION LOGIC:\n"
        "- If NOT worth pursuing:\n"
        "  - Clearly explain why (e.g., already solved, low novelty, weak impact).\n"
        "- If WORTH pursuing:\n"
        "  - Specify what concrete next steps are needed.\n"
        "  - Propose 1–3 backlog items (experiments, analyses, validations).\n\n"
        "OUTPUT FORMAT:\n"
        "- Verdict: PROCEED / STOP\n"
        "- Rationale (concise but concrete)\n"
        "- Known prior conclusions (if any)\n"
        "- What remains unknown or uncertain\n"
        "- Recommended next steps\n"
        "- Proposed backlog items (clear, actionable)\n\n"
        "CONSTRAINTS:\n"
        "- Be pragmatic and conservative.\n"
        "- Assume limited time and compute.\n"
        "- Optimize for research impact, not curiosity alone.\n"
    )
    prompt = prompt.replace("<<<STATE_MD>>>", state_md)
    prompt = prompt.replace("<<<RESEARCH_BACKGROUND>>>", research_background)
    prompt = prompt.replace("<<<WHAT_WE_THINK>>>", what_we_think)
    prompt = prompt.replace("<<<ASSUMPTIONS>>>", assumptions)
    prompt = prompt.replace("<<<EXTRA_CONTEXT>>>", extra_context)
    return {
        "prompt": prompt,
        "inputs_echo": {
            "research_background": research_background,
            "what_we_think": what_we_think,
            "assumptions": assumptions,
            "extra_context": extra_context,
            "mode": args.get("mode", "senior_researcher"),
        },
    }


def tool_generate_codex_cloud_backlog_exec_prompt(
    args: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate a Codex Cloud prompt to execute a backlog experiment.
    Reads research/state/backlog.md only for path reference (does not return content).
    """
    thesis, _ = get_roots()
    backlog_path = thesis / "research/state" / "backlog.md"
    backlog_item = args.get("backlog_item", "")
    if not backlog_item:
        raise ValueError("Missing required argument: backlog_item")
    overall_goal = args.get("overall_goal", "")
    purpose = args.get("purpose", "")
    repo = args.get("repo", "")
    papers = args.get("papers", "")
    metrics = args.get("metrics", "")
    extra_constraints = args.get("extra_constraints", "")
    prompt = (
        "ROLE:\n"
        "You are a research assistant executing backlog items generated from prior research decisions.\n\n"
        "GOAL:\n"
        "Implement and run the specified experiment, then report results clearly for research decision-making.\n\n"
        "BACKLOG ITEM:\n"
        "<<<BACKLOG_ITEM>>>\n\n"
        "RESEARCH CONTEXT:\n"
        "Overall research goal:\n"
        "<<<OVERALL_GOAL>>>\n\n"
        "Purpose of this backlog item:\n"
        "<<<PURPOSE>>>\n\n"
        "REFERENCE MATERIALS:\n"
        "- Repository (URL or snapshot):\n"
        "<<<REPO>>>\n"
        "- Papers or methods:\n"
        "<<<PAPERS>>>\n\n"
        "EXPERIMENT TASK:\n"
        "What to implement:\n"
        "<<<WHAT_TO_IMPLEMENT>>>\n\n"
        "METRICS:\n"
        "<<<METRICS>>>\n\n"
        "DELIVERABLES:\n"
        "1. Implementation summary (what was done).\n"
        "2. How to run the experiment.\n"
        "3. Results (tables / numbers).\n"
        "4. Interpretation of results.\n"
        "5. Limitations and caveats.\n\n"
        "OUTPUT FORMAT:\n"
        "- Summary\n"
        "- Results\n"
        "- Interpretation\n"
        "- Caveats\n\n"
        "CONSTRAINTS:\n"
        "- Minimal implementation.\n"
        "- Clarity over optimization.\n"
        "- Document assumptions explicitly.\n"
        "<<<EXTRA_CONSTRAINTS>>>\n"
    )
    prompt = prompt.replace("<<<BACKLOG_ITEM>>>", backlog_item)
    prompt = prompt.replace("<<<WHAT_TO_IMPLEMENT>>>", backlog_item)
    prompt = prompt.replace("<<<OVERALL_GOAL>>>", overall_goal)
    prompt = prompt.replace("<<<PURPOSE>>>", purpose)
    prompt = prompt.replace("<<<REPO>>>", repo)
    prompt = prompt.replace("<<<PAPERS>>>", papers)
    prompt = prompt.replace("<<<METRICS>>>", metrics)
    prompt = prompt.replace("<<<EXTRA_CONSTRAINTS>>>", extra_constraints)
    return {
        "prompt": prompt,
        "backlog_excerpt": backlog_item,
        "note": "Paste this prompt into Codex Cloud to execute the backlog experiment.",
        "backlog_path": str(backlog_path),
    }


# ----------------- D) Academic-only -----------------
ALLOWED_HOSTS = [
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "link.springer.com",
    "sciencedirect.com",
    "www.sciencedirect.com",
    "onlinelibrary.wiley.com",
    "arxiv.org",
    "www.nature.com",
    "www.science.org",
]


def _host_allowed(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_HOSTS)


def tool_academic_search(args):
    query = (args.get("query") or "").strip()
    max_results = int(args.get("max_results", 5))
    if not query:
        return {"results": []}

    results = []

    # --- 1) arXiv: use arXiv API directly (always allowed) ---
    try:
        arxiv_r = requests.get(
            "http://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
            },
            timeout=10,
        )
        if arxiv_r.status_code == 200:
            txt = arxiv_r.text
            entries = txt.split("<entry>")
            for e in entries[1:]:
                # title
                t0 = e.find("<title>")
                t1 = e.find("</title>")
                title = (
                    e[t0 + 7 : t1].strip().replace("\n", " ")
                    if t0 != -1 and t1 != -1
                    else ""
                )

                # link (id)
                i0 = e.find("<id>")
                i1 = e.find("</id>")
                url = e[i0 + 4 : i1].strip() if i0 != -1 and i1 != -1 else ""

                # year from published
                p0 = e.find("<published>")
                p1 = e.find("</published>")
                year = None
                if p0 != -1 and p1 != -1:
                    try:
                        year = int(e[p0 + 11 : p0 + 15])
                    except Exception:
                        year = None

                if title and url:
                    tl = title.lower()

                    # hard relevance filter to avoid "IMU = International Mathematical Union"
                    must_have_foot = "foot" in tl
                    must_have_event = any(
                        k in tl for k in ["contact", "strike", "stance"]
                    )
                    must_have_imu = ("imu" in tl) or ("inertial" in tl)

                    if not (must_have_foot and must_have_event and must_have_imu):
                        continue

                    results.append(
                        {
                            "title": title,
                            "venue": "arXiv",
                            "year": year,
                            "publisher": "arXiv",
                            "url": url,
                            "source_type": "preprint",
                        }
                    )
                if len(results) >= max_results:
                    return {"results": results}
    except Exception:
        pass

    # --- 2) Crossref: filter by publisher (not by URL domain) ---
    allowed_publishers = [
        "IEEE",
        "Association for Computing Machinery",
        "Springer",
        "Elsevier",
        "Wiley",
        "Nature",
        "American Association for the Advancement of Science",
        "AAAS",
        "Springer Nature",
    ]

    def publisher_allowed(publisher: str) -> bool:
        if not publisher:
            return False
        pl = publisher.lower()
        return any(ap.lower() in pl for ap in allowed_publishers)

    try:
        r = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results * 6},
            timeout=10,
        )
        items = r.json().get("message", {}).get("items", [])

        for it in items:
            title = (it.get("title") or [""])[0]
            venue = (it.get("container-title") or [""])[0]
            year = it.get("issued", {}).get("date-parts", [[None]])[0][0]
            publisher = it.get("publisher", "") or ""
            doi = it.get("DOI")
            url = None

            if doi:
                url = f"https://doi.org/{doi}"
            else:
                url = it.get("URL")

            if not title or not url:
                continue

            if not publisher_allowed(publisher):
                continue

            results.append(
                {
                    "title": title,
                    "venue": venue,
                    "year": year,
                    "publisher": publisher,
                    "url": url,
                    "source_type": "journal_or_conference",
                }
            )

            if len(results) >= max_results:
                break

    except Exception as e:
        return {"results": [], "note": f"Crossref error: {str(e)}"}

    return {"results": results}


def tool_academic_fetch(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fetch page text from allowed academic domains only.
    Many publishers block scraping; if blocked, you still get:
    - allowed=true
    - status/error message
    """
    url = (args.get("url") or "").strip()
    if not url:
        raise ValueError("Missing url")
    if not _host_allowed(url) and "arxiv.org" not in url:
        raise ValueError("URL not allowed by whitelist")

    # Fetch with a polite UA
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (MCP academic_fetch; research use)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(300_000)
        text = raw.decode("utf-8", errors="replace")
        return {"url": url, "allowed": True, "content_snippet": text[:8000]}
    except Exception as e:
        return {
            "url": url,
            "allowed": True,
            "error": str(e),
            "note": "Publisher may block automated fetch. You can paste the abstract/method text directly for analysis.",
        }


# ----------------- E) Code & Experiments -----------------
def tool_code_read(args: Dict[str, Any]) -> Dict[str, Any]:
    _, ththesis = get_roots()
    rel = args.get("path")
    if not rel:
        raise ValueError("Missing path")
    allowed_roots = ["src", "scripts", "configs", "README.md", "requirements.txt"]
    ok = any(rel == a or rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError(
            "Path not allowed. Allowed roots: code/src/, code/scripts/, code/configs/, README.md, requirements.txt"
        )
    p = safe_join(ththesis, rel)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {rel}")
    return {"path": rel, "content": read_text(p)}


def tool_code_edit_propose(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produce a diff between current content and proposed new_content.
    Does NOT write.
    """
    _, ththesis = get_roots()
    rel = args.get("path")
    new_content = args.get("new_content")
    if not rel or new_content is None:
        raise ValueError("Requires path and new_content")

    allowed_roots = ["src", "scripts", "configs"]
    ok = any(rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError("Edits only allowed under code/src/, code/scripts/, code/configs/")

    p = safe_join(ththesis, rel)
    old = read_text(p) if p.exists() else ""
    diff = "\n".join(
        difflib.unified_diff(
            old.splitlines(),
            str(new_content).splitlines(),
            fromfile=rel,
            tofile=rel,
            lineterm="",
        )
    )
    return {
        "path": rel,
        "diff": diff,
        "note": "Use code_edit_commit with approval to apply.",
    }


def tool_code_edit_commit(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Write new_content to a file under THThesis (restricted), but only if approval matches.
    """
    _, ththesis = get_roots()
    approval = args.get("approval")
    if approval != "APPROVE_CODE_EDIT":
        raise ValueError(
            "Missing or invalid approval. Set approval='APPROVE_CODE_EDIT' to commit."
        )
    rel = args.get("path")
    new_content = args.get("new_content")
    if not rel or new_content is None:
        raise ValueError("Requires path and new_content")

    allowed_roots = ["src", "scripts", "configs"]
    ok = any(rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError("Edits only allowed under code/src/, code/scripts/, code/configs/")

    p = safe_join(ththesis, rel)
    write_text(p, str(new_content))
    return {"written_to": str(p)}


def tool_run_task(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run whitelisted tasks mapped to THThesis/scripts/*.py
    """
    _, ththesis = get_roots()
    task = args.get("task")
    if not task:
        raise ValueError("Missing task")
    task_map = {
        "train_baseline": "run_pipeline.py",
        "run_pipeline": "run_pipeline.py",
        "evaluate": "evaluate.py",
        "plot_results": "plot_all.py",
        "plot_all": "plot_all.py",
    }
    if task not in task_map:
        raise ValueError(f"Task not allowed. Allowed: {list(task_map.keys())}")

    script = ththesis / "scripts" / task_map[task]
    if not script.exists():
        raise FileNotFoundError(f"Script not found: {script}")

    extra_args = args.get("args") or []
    if not isinstance(extra_args, list):
        raise ValueError("'args' must be array of strings")

    venv_py = ththesis / "venv" / "bin" / "python"
    python_bin = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [python_bin, str(script)] + [str(a) for a in extra_args]
    proc = subprocess.run(
        cmd,
        cwd=str(ththesis),
        capture_output=True,
        text=True,
        timeout=int(args.get("timeout", 900)),
    )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-12000:],
        "stderr": proc.stderr[-12000:],
    }


def tool_summarize_results(args: Dict[str, Any]) -> Dict[str, Any]:
    _, ththesis = get_roots()
    rel = args.get("path", "results")
    p = safe_join(ththesis, rel)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {rel}")

    files = []
    if p.is_dir():
        for child in sorted(p.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[
            :40
        ]:
            if child.is_file():
                files.append(
                    {
                        "name": child.name,
                        "size": child.stat().st_size,
                        "mtime": datetime.datetime.fromtimestamp(
                            child.stat().st_mtime
                        ).isoformat(timespec="seconds"),
                    }
                )
    else:
        files.append({"name": p.name, "size": p.stat().st_size})
    return {"path": rel, "files": files}


def _supervisor_profile_path() -> pathlib.Path:
    _, ththesis = get_roots()
    return ththesis / "configs" / "supervisor_profile.json"


def _supervisor_state_path() -> pathlib.Path:
    _, ththesis = get_roots()
    try:
        data = json.loads((_supervisor_profile_path()).read_text(encoding="utf-8"))
    except Exception:
        return ththesis / "results" / "supervisor" / "supervisor_state.json"
    rel = data.get("state_file") or "archive/old-results/supervisor/supervisor_state.json"
    return safe_join(ththesis, rel)


def _supervisor_output_dir() -> pathlib.Path:
    _, ththesis = get_roots()
    try:
        data = json.loads((_supervisor_profile_path()).read_text(encoding="utf-8"))
    except Exception:
        return ththesis / "results" / "supervisor"
    rel = data.get("output_dir") or "archive/old-results/supervisor"
    return safe_join(ththesis, rel)


def tool_get_supervisor_state(_: Dict[str, Any]) -> Dict[str, Any]:
    """Return supervisor_state.json contents (round, sent_task_hashes, started_at)."""
    path = _supervisor_state_path()
    if not path.exists():
        return {"round": 0, "sent_task_hashes": [], "started_at": "", "path": str(path)}
    try:
        data = json.loads(read_text(path))
        data["path"] = str(path)
        return data
    except Exception as exc:
        return {"error": str(exc), "path": str(path)}


def tool_list_supervisor_reports(_: Dict[str, Any]) -> Dict[str, Any]:
    """List round_*_report.md and round_*_critic.json under supervisor output_dir."""
    out_dir = _supervisor_output_dir()
    if not out_dir.exists():
        return {"output_dir": str(out_dir), "reports": [], "critics": []}
    reports = sorted(out_dir.glob("round_*_report.md"), key=lambda p: p.stat().st_mtime)
    critics = sorted(out_dir.glob("round_*_critic.json"), key=lambda p: p.stat().st_mtime)
    return {
        "output_dir": str(out_dir),
        "reports": [str(p) for p in reports],
        "critics": [str(p) for p in critics],
    }


# ----------------- MCP tools registry -----------------
TOOLS = [
    types.Tool(
        name="run_intent",
        description=(
            "PRIMARY ENTRYPOINT: execute a high-level research intent. This tool "
            "creates a job, schedules CLI/Cloud work, and returns a job_id for polling. "
            "Do not provide manual instructions or paste code; always use this tool."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "job_type": {"type": "string"},
                "cli_task": {"type": "string"},
                "cli_args": {"type": "array", "items": {"type": "string"}},
                "start_cloud": {"type": "boolean"},
                "cloud_subtasks": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["intent"],
        },
    ),
    types.Tool(
        name="create_job",
        description="Fallback only. Create a research job (no execution yet) and return its workspace + callback URL",
        inputSchema={
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "job_type": {"type": "string"},
            },
            "required": ["intent"],
        },
    ),
    types.Tool(
        name="submit_job",
        description="Fallback only. Submit a job to run CLI + Codex Cloud subtasks asynchronously",
        inputSchema={
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "cli_task": {"type": "string"},
                "cli_args": {"type": "array", "items": {"type": "string"}},
                "start_cloud": {"type": "boolean"},
                "cloud_subtasks": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["job_id"],
        },
    ),
    types.Tool(
        name="get_job",
        description="Get current job payload and status without blocking (use after run_intent)",
        inputSchema={
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    ),
    types.Tool(
        name="job_create",
        description="Alias for create_job (backward compatibility)",
        inputSchema={
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "job_type": {"type": "string"},
            },
            "required": ["intent"],
        },
    ),
    types.Tool(
        name="job_get",
        description="Alias for get_job (backward compatibility)",
        inputSchema={
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    ),
    types.Tool(
        name="job_list",
        description="List known jobs and their statuses",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="load_workspace_state",
        description="INTERNAL ONLY: Read research/state/* and archive/Directory-Structure.md",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="load_shorthand_rules",
        description="INTERNAL ONLY: Read research/state/shorthand.md",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="append_mcp_log",
        description="INTERNAL ONLY: Append to archive/mcp-logs/YYYY-MM-DD.md",
        inputSchema={
            "type": "object",
            "properties": {"date": {"type": "string"}, "content": {"type": "string"}},
            "required": ["content"],
        },
    ),
    types.Tool(
        name="append_daily_notes",
        description="INTERNAL ONLY: Append raw draft thoughts to research/notes/daily-notes.md",
        inputSchema={
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    ),
    types.Tool(
        name="append_thesis_kanban_conversation",
        description="INTERNAL ONLY: Append an AI conversation entry to research/state/kanban.md under a lane heading (absolute path allowed)",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "lane": {"type": "string"},
                "title": {"type": "string"},
                "checked": {"type": "boolean"},
                "link": {"type": "string"},
                "notes": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["lane", "title"],
        },
    ),
    types.Tool(
        name="propose_research_phase_note",
        description="INTERNAL ONLY: Propose (or approved-write) a formal note under research/phases/",
        inputSchema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "motivation": {"type": "string"},
                "what_was_done": {"type": "string"},
                "why_this_approach": {"type": "string"},
                "alternatives_considered": {"type": "string"},
                "outcome": {"type": "string"},
                "approval": {"type": "string"},
            },
        },
    ),
    types.Tool(
        name="propose_state_update",
        description="INTERNAL ONLY: Propose patches (diffs) for state/decisions/backlog",
        inputSchema={
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string"},
                            "append": {"type": "string"},
                            "section_title": {"type": "string"},
                            "replace_content": {"type": "string"},
                            "rationale": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                        "required": ["file"],
                    },
                    "description": "List of proposal objects for state/decisions/backlog updates",
                }
            },
            "required": ["proposals"],
        },
    ),
    types.Tool(
        name="apply_state_update",
        description="INTERNAL ONLY: Apply state/decisions/backlog updates (requires approval == '定案')",
        inputSchema={
            "type": "object",
            "properties": {
                "approval": {"type": "string"},
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string"},
                            "append": {"type": "string"},
                            "section_title": {"type": "string"},
                            "replace_content": {"type": "string"},
                        },
                        "required": ["file"],
                    },
                },
            },
            "required": ["approval", "proposals"],
        },
    ),
    types.Tool(
        name="get_state_next_state",
        description="INTERNAL ONLY: Return the 'Next State (Tentative)' section from research/state/state.md",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="generate_codex_cloud_state_check_prompt",
        description="INTERNAL ONLY: Generate a ready-to-paste Codex Cloud prompt for senior-researcher state sanity check (uses research/state/state.md)",
        inputSchema={
            "type": "object",
            "properties": {
                "research_background": {"type": "string"},
                "what_we_think": {"type": "string"},
                "assumptions": {"type": "string"},
                "extra_context": {"type": "string"},
            },
        },
    ),
    types.Tool(
        name="generate_codex_cloud_backlog_exec_prompt",
        description="INTERNAL ONLY: Generate a ready-to-paste Codex Cloud prompt to execute a backlog experiment",
        inputSchema={
            "type": "object",
            "properties": {
                "backlog_item": {"type": "string"},
                "overall_goal": {"type": "string"},
                "purpose": {"type": "string"},
                "repo": {"type": "string"},
                "papers": {"type": "string"},
                "metrics": {"type": "string"},
                "extra_constraints": {"type": "string"},
            },
            "required": ["backlog_item"],
        },
    ),
    types.Tool(
        name="academic_search",
        description="INTERNAL ONLY: Search academic sources (IEEE/ACM/Springer/Elsevier/Wiley/arXiv/Nature/Science) via Crossref+arXiv, strict filtering",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="academic_fetch",
        description="INTERNAL ONLY: Fetch content from whitelisted academic domains only",
        inputSchema={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    ),
    types.Tool(
        name="code_read",
        description="INTERNAL ONLY: Read THThesis files (src/scripts/configs)",
        inputSchema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    ),
    types.Tool(
        name="code_edit_propose",
        description="INTERNAL ONLY: Produce unified diff for a proposed edit (no write)",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "new_content": {"type": "string"},
            },
            "required": ["path", "new_content"],
        },
    ),
    types.Tool(
        name="code_edit_commit",
        description="INTERNAL ONLY: Commit an edit (requires approval='APPROVE_CODE_EDIT')",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "new_content": {"type": "string"},
                "approval": {"type": "string"},
            },
            "required": ["path", "new_content", "approval"],
        },
    ),
    types.Tool(
        name="run_task",
        description="INTERNAL ONLY: Run whitelisted THThesis/scripts tasks",
        inputSchema={
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "args": {"type": "array", "items": {"type": "string"}},
                "timeout": {"type": "integer"},
            },
            "required": ["task"],
        },
    ),
    types.Tool(
        name="summarize_results",
        description="INTERNAL ONLY: List recent artifacts in THThesis/results",
        inputSchema={"type": "object", "properties": {"path": {"type": "string"}}},
    ),
    types.Tool(
        name="get_supervisor_state",
        description=(
            "Read THThesis Research Supervisor state (round, sent_task_hashes, started_at). "
            "Use when Codex needs to see current supervisor progress or avoid duplicate tasks."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="list_supervisor_reports",
        description=(
            "List round report paths (round_*_report.md) and critic JSON paths from the supervisor output_dir. "
            "Use when Codex needs to read past round reports or critic decisions."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
]


def handle_tools_call(name: str, args: Dict[str, Any]) -> Any:
    if name == "run_intent":
        intent = (args.get("intent") or "").strip()
        if not intent:
            raise ValueError("Missing intent")
        job_type = (args.get("job_type") or "auto").strip()
        if job_type == "auto":
            job_type = _infer_job_type(intent)
        if job_type not in JOB_TYPES:
            raise ValueError(f"job_type must be one of: {sorted(JOB_TYPES)} or 'auto'")
        job = create_job(intent, job_type, None, [], source="run_intent")
        submit_args = {
            "job_id": job["job_id"],
            "cli_task": (args.get("cli_task") or "").strip() or None,
            "cli_args": args.get("cli_args") or [],
            "start_cloud": bool(args.get("start_cloud", True)),
            "cloud_subtasks": args.get("cloud_subtasks"),
        }
        handle_tools_call("submit_job", submit_args)
        payload = job_payload(job)
        payload["note"] = "Job started. Use get_job to poll for incremental updates."
        return payload
    if name in ("create_job", "job_create"):
        intent = (args.get("intent") or "").strip()
        if not intent:
            raise ValueError("Missing intent")
        job_type = (args.get("job_type") or "experiment").strip()
        if job_type not in JOB_TYPES:
            raise ValueError(f"job_type must be one of: {sorted(JOB_TYPES)}")
        job = create_job(intent, job_type, None, [], source="api")
        return {
            "job_id": job["job_id"],
            "workspace": job["workspace"],
            "manifest_path": job["manifest_path"],
            "callback_url": _cloud_callback_url(),
            "current_state": job["status"],
            "policy": "Use run_intent when possible. Do not provide manual steps or paste code.",
        }
    if name == "submit_job":
        job_id = (args.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("Missing job_id")
        cli_task = (args.get("cli_task") or "").strip() or None
        cli_args = args.get("cli_args") or []
        if not isinstance(cli_args, list):
            raise ValueError("cli_args must be array of strings")
        start_cloud = bool(args.get("start_cloud", True))
        cloud_subtasks = _normalize_cloud_subtasks(args.get("cloud_subtasks"))
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            raise ValueError("Unknown job_id")
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["cloud_subtasks"] = cloud_subtasks
                _write_manifest(job)
        EXECUTOR.submit(_run_cli_task, job_id, cli_task, [str(a) for a in cli_args])
        if start_cloud:
            for subtask in cloud_subtasks:
                _append_execution_task(
                    job_id,
                    {
                        "type": "codex_cloud",
                        "name": _cloud_task_name(subtask),
                        "command": "codex_cloud",
                        "args": [job["intent"]],
                        "returncode": None,
                    },
                )
                EXECUTOR.submit(_trigger_codex_cloud, job_id, job["intent"], subtask)
        else:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job:
                    flags = {
                        _cloud_task_flag(subtask)
                        for subtask in cloud_subtasks
                        if _cloud_task_flag(subtask)
                    }
                    job["task_flags"].update(flags)
                    _write_manifest(job)
        return {"job_id": job_id, "state": "running"}
    if name in ("get_job", "job_get"):
        job_id = (args.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("Missing job_id")
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            raise ValueError("Unknown job_id")
        return job_payload(job)
    if name == "job_list":
        with JOBS_LOCK:
            return {
                "jobs": [
                    {
                        "job_id": job["job_id"],
                        "intent": job["intent"],
                        "status": job["status"],
                        "created_at": job["created_at"],
                        "workspace": job["workspace"],
                    }
                    for job in JOBS.values()
                ]
            }
    if name == "load_workspace_state":
        return tool_load_workspace_state(args)
    if name == "load_shorthand_rules":
        return tool_load_shorthand_rules(args)
    if name == "append_mcp_log":
        return tool_append_mcp_log(args)
    if name == "append_daily_notes":
        return tool_append_daily_notes(args)
    if name == "append_thesis_kanban_conversation":
        return tool_append_thesis_kanban_conversation(args)
    if name == "propose_research_phase_note":
        return tool_propose_research_phase_note(args)
    if name == "propose_state_update":
        return tool_propose_state_update(args)
    if name == "apply_state_update":
        return tool_apply_state_update(args)
    if name == "get_state_next_state":
        return tool_get_state_next_state(args)
    if name == "generate_codex_cloud_state_check_prompt":
        return tool_generate_codex_cloud_state_check_prompt(args)
    if name == "generate_codex_cloud_backlog_exec_prompt":
        return tool_generate_codex_cloud_backlog_exec_prompt(args)
    if name == "academic_search":
        return tool_academic_search(args)
    if name == "academic_fetch":
        return tool_academic_fetch(args)
    if name == "code_read":
        return tool_code_read(args)
    if name == "code_edit_propose":
        return tool_code_edit_propose(args)
    if name == "code_edit_commit":
        return tool_code_edit_commit(args)
    if name == "run_task":
        return tool_run_task(args)
    if name == "summarize_results":
        return tool_summarize_results(args)
    if name == "get_supervisor_state":
        return tool_get_supervisor_state(args)
    if name == "list_supervisor_reports":
        return tool_list_supervisor_reports(args)
    raise ValueError(f"Unknown tool: {name}")


server = Server(SERVER_NAME, version=SERVER_VERSION)


@server.list_tools()
async def list_tools() -> List[types.Tool]:
    _register_active_session()
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any] | None):
    _register_active_session()
    args = arguments or {}
    return handle_tools_call(name, args)


async def run_server():
    # MCP SDK stdio transport replaces the custom JSON-RPC loop and advertises
    # the official protocol version supported by the SDK.
    start_callback_server()
    start_inbox_watcher()
    if os.environ.get("MCP_SELFTEST_ON_START", "").strip() == "1":
        _selftest_create_job_and_callback()
    if os.environ.get("MCP_KANBAN_TEST_ON_START", "").strip() == "1":
        _selftest_kanban_and_notify()
    async with stdio_server() as (read_stream, write_stream):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_status_notifier)
            tg.start_soon(_notice_notifier)
            tg.start_soon(_cloud_watchdog)
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            )


def main():
    # Redirect stderr to a log file to avoid polluting stdio MCP streams.
    try:
        base = os.environ.get("MCP_THTHESIS_DIR") or os.getcwd()
        log_path = pathlib.Path(base) / ".codex" / "mcp_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr = open(log_path, "a", encoding="utf-8")
    except Exception:
        pass
    anyio.run(run_server)


if __name__ == "__main__":
    main()
