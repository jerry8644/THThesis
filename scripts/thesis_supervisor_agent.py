#!/usr/bin/env python3
"""
THThesis Supervisor Agent (local, rule-based)

Goal:
- Watch job outputs and project conventions.
- When something is missing / inconsistent, enqueue follow-up work into results/inbox/
  so the MCP server can pick it up (hands-off overnight).

This agent is intentionally NOT an LLM:
- It applies deterministic checks to avoid runaway "chat loops".
- It never overwrites user manual edits; follow-ups are phrased as minimal patch tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
JOBS_ROOT = RESULTS_ROOT / "jobs"
INBOX_ROOT = RESULTS_ROOT / "inbox"
STATE_PATH_DEFAULT = RESULTS_ROOT / "tmp" / "supervisor_state.json"


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _safe_slug(s: str, limit: int = 60) -> str:
    s = (s or "").strip().lower()
    keep = []
    for ch in s:
        if ch.isalnum():
            keep.append(ch)
        elif ch in {" ", "-", "_"}:
            keep.append("_")
    out = "".join(keep).strip("_")
    out = "_".join([p for p in out.split("_") if p])
    return out[:limit] if out else "task"


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _iter_jobs() -> Iterable[Tuple[str, Path]]:
    if not JOBS_ROOT.exists():
        return
    for job_dir in sorted(JOBS_ROOT.iterdir()):
        if not job_dir.is_dir():
            continue
        job_id = job_dir.name
        job_path = job_dir / "job.json"
        if job_path.exists():
            yield job_id, job_path


def _load_job(job_path: Path) -> Dict[str, Any]:
    try:
        job = _read_json(job_path)
        if isinstance(job, dict):
            return job
    except Exception:
        pass
    return {}


def _job_status(job: Dict[str, Any]) -> str:
    return str(job.get("status") or "").strip().lower()


def _job_intent(job: Dict[str, Any]) -> str:
    return str(job.get("intent") or "").strip()


def _job_source(job: Dict[str, Any]) -> str:
    return str(job.get("source") or "").strip().lower()


def _job_is_cloud(job: Dict[str, Any]) -> bool:
    # Best-effort heuristic.
    if job.get("cloud_tasks"):
        return True
    for t in job.get("execution_tasks", []):
        if isinstance(t, dict) and t.get("type") == "cloud":
            return True
    return False


def _kanban_path() -> Path:
    return RESULTS_ROOT / "Thesis Kanban.md"


def _kanban_has_job(job_id: str, intent: str) -> bool:
    p = _kanban_path()
    if not p.exists():
        return False
    s = p.read_text(encoding="utf-8", errors="replace")
    if job_id and job_id in s:
        return True
    # fallback: check by intent prefix (avoid matching too broadly)
    short = intent.strip()
    if len(short) > 0:
        short = short[:60]
        return short in s
    return False


def _extract_artifacts(job: Dict[str, Any]) -> List[str]:
    # Prefer explicit decision payload artifacts.
    artifacts: List[str] = []
    dp = job.get("decision_payload")
    if isinstance(dp, dict):
        a = dp.get("artifacts")
        if isinstance(a, list):
            for item in a:
                if isinstance(item, str) and item.strip():
                    artifacts.append(item.strip())

    # Fallback: manifest references.
    mp = job.get("manifest_path")
    if not artifacts and isinstance(mp, str) and mp.strip():
        mpath = Path(mp)
        if not mpath.is_absolute():
            mpath = (REPO_ROOT / mpath).resolve()
        if mpath.exists():
            try:
                manifest = _read_json(mpath)
            except Exception:
                manifest = None
            if isinstance(manifest, dict):
                for k in ("artifacts", "outputs", "output_paths"):
                    v = manifest.get(k)
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str) and item.strip():
                                artifacts.append(item.strip())
    # Dedup while preserving order.
    out: List[str] = []
    for a in artifacts:
        if a not in out:
            out.append(a)
    return out


def _normalize_artifact_paths(artifacts: List[str]) -> List[Path]:
    out: List[Path] = []
    for a in artifacts:
        p = Path(a)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        out.append(p)
    return out


def _artifacts_exist(artifacts: List[Path]) -> bool:
    return any(p.exists() for p in artifacts)


def _artifacts_need_summary(artifacts: List[Path]) -> List[Path]:
    # If artifact is a directory, we prefer a summary.md for thesis traceability.
    need: List[Path] = []
    for p in artifacts:
        if p.is_dir():
            summary = p / "summary.md"
            if not summary.exists():
                need.append(p)
    return need


def _path_is_under_results_old_root(p: Path) -> bool:
    # Detect old-style outputs that should be under results/phase2 or results/phase3 now.
    try:
        rel = p.resolve().relative_to(RESULTS_ROOT.resolve())
    except Exception:
        return False
    if len(rel.parts) == 0:
        return False
    top = rel.parts[0]
    return top.startswith("phase2") or top.startswith("phase3") or top.startswith("routeA_")


def _needs_relocate_hint(paths: List[Path]) -> bool:
    # If artifacts are under legacy top-level names, prompt a relocate/relink task.
    return any(_path_is_under_results_old_root(p) for p in paths)


@dataclass(frozen=True)
class FollowUp:
    key: str
    payload: Dict[str, Any]


def _make_followups(job_id: str, job: Dict[str, Any]) -> List[FollowUp]:
    status = _job_status(job)
    intent = _job_intent(job)
    artifacts = _normalize_artifact_paths(_extract_artifacts(job))

    followups: List[FollowUp] = []

    # 1) Ensure Kanban has an entry with results links.
    if status in {"completed", "error"} and not _kanban_has_job(job_id, intent):
        is_cloud = _job_is_cloud(job)
        tag = "#codexcloud" if is_cloud else "#codexcli"
        followups.append(
            FollowUp(
                key=f"kanban_link:{job_id}",
                payload={
                    "intent": (
                        "Update results/Thesis Kanban.md (minimal patch, preserve manual edits): "
                        f"ensure there is an entry for job_id={job_id} with exactly one execution tag ({tag}) "
                        "and a mandatory results: field using [results](/absolute/path) links pointing to the real outputs. "
                        "If the task ended in error, keep it in Error lane (do not mark completed)."
                    ),
                    "job_type": "organize",
                    "start_cloud": False,
                },
            )
        )

    # 2) If artifacts exist but directory lacks summary.md, enqueue a summarizer task.
    if status in {"completed"} and _artifacts_exist(artifacts):
        need_summary_dirs = _artifacts_need_summary(artifacts)
        if need_summary_dirs:
            # Link to dirs for convenience.
            dirs_txt = ", ".join(str(p) for p in need_summary_dirs[:6])
            followups.append(
                FollowUp(
                    key=f"summary_missing:{job_id}",
                    payload={
                        "intent": (
                            "Create a concise summary.md in each results artifact directory that lacks one "
                            "(do not change existing outputs), and update results/Thesis Kanban.md to link to "
                            "the new summary.md (absolute path). Missing summary dirs: "
                            f"{dirs_txt}"
                        ),
                        "job_type": "analyze",
                        "start_cloud": False,
                    },
                )
            )

    # 3) If artifacts point to legacy output roots, enqueue a relink/note fix.
    if status in {"completed", "error"} and _needs_relocate_hint(artifacts):
        followups.append(
            FollowUp(
                key=f"legacy_paths:{job_id}",
                payload={
                    "intent": (
                        "Detected legacy results output paths (phase2*/phase3* at results/ root). "
                        "If any scripts or configs still write to old paths, update them to the new convention:\n"
                        "- Phase2 outputs under results/phase2/\n"
                        "- Phase3 outputs under results/phase3/\n"
                        "- RouteA under results/phase3/routeA/\n"
                        "Then normalize any thesis notes links (Thesis/20_Research_Phase) to point to the new paths."
                    ),
                    "job_type": "organize",
                    "start_cloud": False,
                },
            )
        )

    return followups


def _load_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"handled": {}}
    try:
        state = _read_json(path)
        if isinstance(state, dict):
            state.setdefault("handled", {})
            return state
    except Exception:
        pass
    return {"handled": {}}


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    _write_json(path, state)


def _enqueue_inbox(payload: Dict[str, Any]) -> Path:
    INBOX_ROOT.mkdir(parents=True, exist_ok=True)
    intent = str(payload.get("intent") or "")
    stem = f"supervisor_{_safe_slug(intent)}_{_now_tag()}_{_hash(intent)}"
    out = INBOX_ROOT / f"{stem}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rule-based supervisor that enqueues follow-ups into results/inbox/.")
    p.add_argument("--poll-sec", type=float, default=30.0)
    p.add_argument("--state", type=Path, default=STATE_PATH_DEFAULT)
    p.add_argument("--max-followups-per-job", type=int, default=3)
    p.add_argument("--once", action="store_true", help="Run a single scan cycle and exit.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    state_path: Path = args.state
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = _load_state(state_path)
    handled: Dict[str, Any] = state.get("handled", {})

    poll_sec = float(args.poll_sec)
    max_followups = int(args.max_followups_per_job)

    while True:
        enqueued = 0
        for job_id, job_path in _iter_jobs():
            job = _load_job(job_path)
            status = _job_status(job)
            if status not in {"completed", "error"}:
                continue

            job_key = str(job_id)
            job_state = handled.get(job_key, {"followups": {}, "count": 0})
            followups = _make_followups(job_id, job)

            for fu in followups:
                if job_state.get("count", 0) >= max_followups:
                    break
                if fu.key in job_state.get("followups", {}):
                    continue
                out = _enqueue_inbox(fu.payload)
                job_state.setdefault("followups", {})[fu.key] = {
                    "enqueued_at": _now_tag(),
                    "inbox_path": str(out),
                }
                job_state["count"] = int(job_state.get("count", 0)) + 1
                enqueued += 1

            handled[job_key] = job_state

        state["handled"] = handled
        _save_state(state_path, state)

        print(f"[supervisor] enqueued={enqueued} state={state_path}")

        if args.once:
            return 0
        time.sleep(poll_sec)


if __name__ == "__main__":
    raise SystemExit(main())

