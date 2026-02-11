#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]


TASK_URL_RE = re.compile(r"https://chatgpt\.com/codex/tasks/(task_[a-z0-9_]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Task:
    title: str
    task_id: str
    source_file: str


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _run(cmd: List[str], *, cwd: Path, timeout_s: int = 180) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode, proc.stdout.strip()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _find_tasks_in_md(path: Path) -> List[Task]:
    text = _read_text(path)
    tasks: List[Task] = []
    for line in text.splitlines():
        m = TASK_URL_RE.search(line)
        if not m:
            continue
        task_id = m.group(1)
        title = line.strip()
        # Best effort: extract "[title](" markdown label if present.
        m2 = re.match(r"- \[([^\]]+)\]\(", title)
        if m2:
            title = m2.group(1).strip()
        tasks.append(Task(title=title, task_id=task_id, source_file=str(path)))
    # De-dup by task_id while preserving order.
    seen = set()
    out: List[Task] = []
    for t in tasks:
        if t.task_id in seen:
            continue
        seen.add(t.task_id)
        out.append(t)
    return out


def _collect_tasks(batch_globs: Iterable[str]) -> List[Task]:
    out: List[Task] = []
    for g in batch_globs:
        for p in sorted(REPO_ROOT.glob(g)):
            out.extend(_find_tasks_in_md(p))
    # De-dup across batches.
    seen = set()
    uniq: List[Task] = []
    for t in out:
        if t.task_id in seen:
            continue
        seen.add(t.task_id)
        uniq.append(t)
    return uniq


def _ensure_sandbox(sandbox_dir: Path) -> None:
    if sandbox_dir.exists():
        return
    sandbox_dir.parent.mkdir(parents=True, exist_ok=True)
    code, out = _run(["git", "clone", ".", str(sandbox_dir)], cwd=REPO_ROOT, timeout_s=600)
    if code != 0:
        raise RuntimeError(f"git clone failed:\n{out}")


def _sandbox_reset(sandbox_dir: Path) -> None:
    # Ensure a clean state to apply a task diff.
    _run(["git", "reset", "--hard", "HEAD"], cwd=sandbox_dir, timeout_s=120)
    _run(["git", "clean", "-fdx"], cwd=sandbox_dir, timeout_s=120)


def _task_status(task_id: str) -> str:
    code, out = _run(["codex", "cloud", "status", task_id], cwd=REPO_ROOT, timeout_s=120)
    if code != 0 and not out:
        return "UNKNOWN"
    first = out.splitlines()[0].strip() if out else "UNKNOWN"
    return first


def _task_has_diff(task_id: str) -> Optional[bool]:
    # `codex cloud status` prints "no diff" when there is nothing to apply.
    _, out = _run(["codex", "cloud", "status", task_id], cwd=REPO_ROOT, timeout_s=120)
    if not out:
        return None
    lower = out.lower()
    if "no diff" in lower:
        return False
    if "diff" in lower:
        return True
    return None


def _apply_to_sandbox(task_id: str, *, sandbox_dir: Path, patches_dir: Path) -> Path:
    _ensure_sandbox(sandbox_dir)
    _sandbox_reset(sandbox_dir)

    code, out = _run(["codex", "cloud", "apply", task_id], cwd=sandbox_dir, timeout_s=600)
    if code != 0:
        raise RuntimeError(f"codex cloud apply failed for {task_id}:\n{out}")

    patches_dir.mkdir(parents=True, exist_ok=True)
    patch_path = patches_dir / f"{task_id}.patch"
    _, diff = _run(["git", "diff", "--binary"], cwd=sandbox_dir, timeout_s=120)
    patch_path.write_text(diff + "\n", encoding="utf-8")
    return patch_path


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {"applied": {}, "last_poll": None}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"applied": {}, "last_poll": None}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{_now()}] {line}\n")


def _append_log_fallback(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{_now()}] {line}\n")


def _log(log_path: Path, line: str) -> None:
    try:
        _append_log(log_path, line)
    except Exception:
        _append_log_fallback(log_path, line)


def _write_progress(progress_md: Path, tasks: List[Task], statuses: Dict[str, str], *, state: dict) -> None:
    lines: List[str] = []
    lines.append("# Cloud Watchdog Progress")
    lines.append("")
    lines.append(f"- updated_at: `{_now()}`")
    lines.append(f"- tracked_tasks: {len(tasks)}")
    lines.append("")
    lines.append("## Tasks")
    for t in tasks:
        st = statuses.get(t.task_id, "UNKNOWN")
        applied = "yes" if t.task_id in state.get("applied", {}) else "no"
        lines.append(f"- {t.task_id} — {st} (applied_to_sandbox={applied})")
        lines.append(f"  - title: {t.title}")
        lines.append(f"  - source: `{t.source_file}`")
        if applied == "yes":
            lines.append(f"  - patch: `{state['applied'][t.task_id]['patch']}`")
            lines.append(f"  - applied_at: `{state['applied'][t.task_id]['applied_at']}`")
    lines.append("")
    progress_md.parent.mkdir(parents=True, exist_ok=True)
    progress_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Overnight watchdog for Codex Cloud tasks.")
    ap.add_argument(
        "--batches",
        nargs="*",
        default=["results/cloud_batch_*.md"],
        help="Glob(s) for batch markdown files that contain task URLs.",
    )
    ap.add_argument("--poll-secs", type=int, default=600, help="Polling interval in seconds.")
    ap.add_argument("--once", action="store_true", help="Run a single polling iteration then exit.")
    ap.add_argument("--sandbox-dir", default="results/cloud_sandbox_repo", help="Sandbox clone dir.")
    ap.add_argument("--patches-dir", default="results/cloud_patches", help="Where to store task patches.")
    ap.add_argument("--state", default="results/cloud_watchdog/state.json", help="State file path.")
    ap.add_argument("--log", default="results/cloud_watchdog/watchdog.log", help="Log file path.")
    ap.add_argument("--progress", default="results/cloud_watchdog/progress.md", help="Progress report path.")
    args = ap.parse_args()

    sandbox_dir = (REPO_ROOT / args.sandbox_dir).resolve()
    patches_dir = (REPO_ROOT / args.patches_dir).resolve()
    state_path = (REPO_ROOT / args.state).resolve()
    log_path = (REPO_ROOT / args.log).resolve()
    progress_md = (REPO_ROOT / args.progress).resolve()

    state = _load_state(state_path)

    while True:
        tasks = _collect_tasks(args.batches)
        statuses: Dict[str, str] = {}

        _log(log_path, f"poll start (tasks={len(tasks)})")
        for t in tasks:
            st = _task_status(t.task_id)
            statuses[t.task_id] = st
            _log(log_path, f"{t.task_id} status: {st}")

            if t.task_id in state.get("applied", {}):
                continue

            if not st.startswith("[READY]"):
                continue

            has_diff = _task_has_diff(t.task_id)
            if has_diff is False:
                _log(log_path, f"{t.task_id} READY but no diff; skip apply")
                continue

            try:
                patch = _apply_to_sandbox(t.task_id, sandbox_dir=sandbox_dir, patches_dir=patches_dir)
                state.setdefault("applied", {})[t.task_id] = {
                    "title": t.title,
                    "patch": str(patch),
                    "applied_at": _now(),
                }
                _save_state(state_path, state)
                _log(log_path, f"{t.task_id} applied to sandbox; patch={patch}")
            except Exception as exc:
                _log(log_path, f"{t.task_id} apply failed: {exc}")

        state["last_poll"] = _now()
        _save_state(state_path, state)
        _write_progress(progress_md, tasks, statuses, state=state)
        _log(log_path, "poll end")

        if args.once:
            return 0
        time.sleep(max(5, int(args.poll_secs)))


if __name__ == "__main__":
    raise SystemExit(main())
