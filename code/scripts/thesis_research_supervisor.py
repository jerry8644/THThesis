#!/usr/bin/env python3
"""
THThesis Research Supervisor — local-first, N-hour auto-iteration.

Runs critic/action rounds: reads evidence → asks Codex (via inbox) for critic JSON
→ enqueues up to 3 action tasks (start_cloud=false) → cooldown → repeat.
Stops on time limit, max_rounds, or needs_user_decision.

Usage:
  thesis_research_supervisor.py --hours 6
  thesis_research_supervisor.py --smoke   # 1 critic, 1 dummy task, wait processed, report
  thesis_research_supervisor.py --dry-run --max-rounds 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
JOBS_ROOT = RESULTS_ROOT / "jobs"
INBOX_ROOT = RESULTS_ROOT / "inbox"
PROCESSED_ROOT = INBOX_ROOT / "processed"
ERROR_ROOT = INBOX_ROOT / "error"

# ---------- Critic JSON Schema (required shape) ----------
CRITIC_SCHEMA_STEPS = [
    "DefineGoal", "Baseline", "MethodDesign", "Validation",
    "StressTest", "AblationAndControls", "RelatedWorkAlignment", "Writeback",
]


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text, encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _task_hash(step: str, intent: str) -> str:
    return hashlib.sha256(f"{step}\n{intent}".encode()).hexdigest()[:16]


# ---------- Profile & state ----------
def load_profile(profile_path: Path) -> Dict[str, Any]:
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    return _read_json(profile_path)


def get_output_dir(profile: Dict[str, Any], repo_root: Path) -> Path:
    out = profile.get("output_dir") or "archive/old-results/supervisor"
    p = (repo_root / out).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {"round": 0, "sent_task_hashes": [], "started_at": _now_iso()}
    data = _read_json(state_path)
    data.setdefault("round", 0)
    data.setdefault("sent_task_hashes", [])
    data.setdefault("started_at", data.get("started_at", _now_iso()))
    return data


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(state_path, state)


# ---------- Evidence ----------
def gather_evidence(profile: Dict[str, Any], repo_root: Path, max_files: int = 500) -> List[Path]:
    globs = profile.get("evidence_globs") or ["results/**/summary.md"]
    seen: Set[Path] = set()
    for pattern in globs:
        if len(seen) >= max_files:
            break
        if "**" in pattern:
            for p in repo_root.glob(pattern):
                if p.is_file() and p not in seen:
                    seen.add(p.resolve())
                    if len(seen) >= max_files:
                        break
        else:
            for p in repo_root.glob(pattern):
                if p.is_file() and p not in seen:
                    seen.add(p.resolve())
                    if len(seen) >= max_files:
                        break
    return sorted(seen)[:max_files]


# ---------- Critic validation ----------
def validate_critic(critic: Dict[str, Any], steps: List[str]) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    steps_set = set(steps)
    if "current_step" not in critic or critic["current_step"] not in steps_set:
        errs.append("current_step must be one of: " + ", ".join(steps))
    for risk in critic.get("top_risks") or []:
        if not isinstance(risk, dict):
            errs.append("top_risks[] must be objects with risk, why, evidence_paths")
            break
        if "risk" not in risk or "why" not in risk:
            errs.append("top_risks[] items need risk, why, evidence_paths")
    blockers = critic.get("blockers") or []
    if not isinstance(blockers, list):
        errs.append("blockers must be array")
    routes = critic.get("unlock_routes") or []
    if not isinstance(routes, list) or len(routes) < 2:
        errs.append("unlock_routes must have at least 2 mutually exclusive options")
    next_tasks = critic.get("next_tasks") or []
    if not isinstance(next_tasks, list):
        errs.append("next_tasks must be array")
    else:
        for i, t in enumerate(next_tasks):
            if not isinstance(t, dict):
                errs.append(f"next_tasks[{i}] must be object")
                continue
            if t.get("step") not in steps_set:
                errs.append(f"next_tasks[{i}].step must be in step_graph")
            if not (t.get("intent") or "").strip():
                errs.append(f"next_tasks[{i}].intent required")
            eo = t.get("expected_outputs") or []
            if not eo or "summary.md" not in [str(x).split("/")[-1] for x in (eo if isinstance(eo, list) else [])]:
                errs.append(f"next_tasks[{i}].expected_outputs must include at least one summary.md")
            if t.get("needs_user_decision") and not isinstance(t.get("questions_for_user"), list):
                errs.append(f"next_tasks[{i}]: questions_for_user required when needs_user_decision=true")
    return len(errs) == 0, errs


# ---------- Inbox: write request, wait processed, get job_id ----------
def write_inbox_request(
    stem: str,
    payload: Dict[str, Any],
    local_defaults: Dict[str, Any],
) -> Path:
    INBOX_ROOT.mkdir(parents=True, exist_ok=True)
    p = payload.copy()
    p["source"] = "supervisor"  # MCP server will default start_cloud=false for supervisor
    p.setdefault("start_cloud", local_defaults.get("start_cloud", False))
    p.setdefault("job_type", local_defaults.get("job_type", "experiment"))
    path = INBOX_ROOT / f"{stem}.json"
    _write_json(path, p)
    return path


def wait_inbox_processed(stem: str, timeout_sec: float, poll_sec: float) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not (INBOX_ROOT / f"{stem}.json").exists():
            return True
        time.sleep(poll_sec)
    return False


def get_job_id_from_processed(stem: str) -> Optional[str]:
    if not PROCESSED_ROOT.exists():
        return None
    for f in PROCESSED_ROOT.iterdir():
        if f.is_file() and f.stem.startswith(stem + "__"):
            # stem is before __, job_id is after
            suffix = f.stem[len(stem) + 2:]
            if suffix:
                return suffix
    return None


# ---------- Job completion ----------
def load_job(job_id: str) -> Optional[Dict[str, Any]]:
    path = JOBS_ROOT / job_id / "job.json"
    if not path.exists():
        return None
    try:
        return _read_json(path)
    except Exception:
        return None


def job_status(job: Dict[str, Any]) -> str:
    return (job.get("status") or "").strip().lower()


def poll_job_until_complete(job_id: str, timeout_sec: float, poll_sec: float) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        job = load_job(job_id)
        if not job:
            time.sleep(poll_sec)
            continue
        st = job_status(job)
        if st == "decision_payload_complete":
            return True
        if st in ("error", "terminal_error"):
            return False
        time.sleep(poll_sec)
    return False


def read_critic_from_job(job_id: str, repo_root: Path) -> Optional[Dict[str, Any]]:
    job_dir = JOBS_ROOT / job_id
    candidate = job_dir / "critic_output.json"
    if candidate.exists():
        try:
            return _read_json(candidate)
        except Exception:
            pass
    job = load_job(job_id)
    if not job:
        return None
    dp = job.get("decision_payload") or {}
    artifacts = dp.get("artifacts") or job.get("artifacts") or {}
    if isinstance(artifacts, dict):
        for v in artifacts.values():
            if isinstance(v, list):
                for p in v:
                    path = repo_root / str(p) if not str(p).startswith("/") else Path(p)
                    if path.name == "critic_output.json" and path.exists():
                        try:
                            return _read_json(path)
                        except Exception:
                            pass
    obs = (dp.get("observations") or "").strip()
    if obs and obs.startswith("{"):
        try:
            return json.loads(obs)
        except Exception:
            pass
    return None


# ---------- Critic intent (for Codex to produce critic_output.json) ----------
def build_critic_intent(
    evidence_paths: List[Path],
    step_graph: Dict[str, Any],
    repo_root: Path,
) -> str:
    steps = step_graph.get("steps") or CRITIC_SCHEMA_STEPS
    paths_str = "\n".join(str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else str(p) for p in evidence_paths[:50])
    return (
        "You are the research critic for the thesis repo. Read the following evidence files (paths relative to repo root) and produce a single JSON file named critic_output.json in your current job workspace (the directory you are running in). "
        "The JSON must have exactly these keys: current_step (one of: " + ", ".join(steps) + "), "
        "top_risks (array of objects with risk, why, evidence_paths), blockers (array of strings), "
        "unlock_routes (array of at least 2 mutually exclusive alternative paths), "
        "next_tasks (array of at most 3 objects; each must have: step, intent, expected_outputs (array including at least one path ending in summary.md), "
        "why_this_strengthens_paper, needs_user_decision (boolean), questions_for_user (array, required only when needs_user_decision is true)). "
        "Evidence paths to consider:\n" + paths_str
    )


# ---------- Smoke: minimal critic + dummy task ----------
def smoke_critic_json() -> Dict[str, Any]:
    return {
        "current_step": "Validation",
        "top_risks": [{"risk": "Smoke test", "why": "E2E check", "evidence_paths": []}],
        "blockers": [],
        "unlock_routes": ["Route A: continue", "Route B: pause"],
        "next_tasks": [
            {
                "step": "Validation",
                "intent": "Smoke test task: write a one-line summary to the job workspace as summary.md.",
                "expected_outputs": ["summary.md"],
                "why_this_strengthens_paper": "Smoke",
                "needs_user_decision": False,
                "questions_for_user": [],
            }
        ],
    }


# ---------- Action round: enqueue tasks from critic ----------
def enqueue_action_tasks(
    profile: Dict[str, Any],
    critic: Dict[str, Any],
    state: Dict[str, Any],
    output_dir: Path,
    dry_run: bool,
    steps: List[str],
) -> List[Dict[str, Any]]:
    policy = profile.get("policy") or {}
    max_per_round = policy.get("max_tasks_per_round", 3)
    local_defaults = profile.get("local_task_defaults") or {}
    local_defaults.setdefault("start_cloud", False)
    sent_hashes: List[str] = state.get("sent_task_hashes") or []
    next_tasks = critic.get("next_tasks") or []
    steps_set = set(steps)
    enqueued: List[Dict[str, Any]] = []
    for t in next_tasks[:max_per_round]:
        if not isinstance(t, dict):
            continue
        if t.get("needs_user_decision"):
            continue
        step = t.get("step")
        intent = (t.get("intent") or "").strip()
        if step not in steps_set or not intent:
            continue
        eo = t.get("expected_outputs") or []
        if not eo:
            continue
        has_summary = any("summary.md" in str(x) for x in (eo if isinstance(eo, list) else eo))
        if not has_summary:
            continue
        h = _task_hash(step, intent)
        if h in sent_hashes:
            continue
        if dry_run:
            enqueued.append({"step": step, "intent": intent, "task_hash": h, "dry_run": True})
            continue
        stem = f"supervisor_round{state.get('round', 0)}_action_{_now_tag()}_{h}"
        payload = {
            "intent": intent,
            "start_cloud": local_defaults.get("start_cloud", False),
            "job_type": local_defaults.get("job_type", "experiment"),
        }
        write_inbox_request(stem, payload, local_defaults)
        sent_hashes.append(h)
        enqueued.append({"step": step, "intent": intent, "task_hash": h, "stem": stem})
    state["sent_task_hashes"] = sent_hashes
    return enqueued


# ---------- Report writing ----------
def write_round_report(
    output_dir: Path,
    k: int,
    report_prefix: str,
    report_suffix: str,
    critic: Dict[str, Any],
    enqueued: List[Dict[str, Any]],
    needs_user_decision: bool,
    evidence_count: int,
) -> Path:
    path = output_dir / f"{report_prefix}{k}{report_suffix}"
    lines = [
        f"# Round {k} Report",
        f"Generated: {_now_iso()}",
        "",
        "## Current step",
        critic.get("current_step", ""),
        "",
        "## Top risks",
    ]
    for r in critic.get("top_risks") or []:
        if isinstance(r, dict):
            lines.append(f"- **{r.get('risk', '')}**: {r.get('why', '')}")
    lines.extend(["", "## Blockers", ""])
    for b in critic.get("blockers") or []:
        lines.append(f"- {b}")
    lines.extend(["", "## Unlock routes", ""])
    for u in critic.get("unlock_routes") or []:
        lines.append(f"- {u}")
    lines.extend(["", "## Tasks enqueued this round", ""])
    for e in enqueued:
        lines.append(f"- [{e.get('task_hash', '')}] {e.get('intent', '')[:200]}")
    if needs_user_decision:
        lines.extend(["", "## Needs user decision", "Stopped; answer questions in critic JSON and re-run."])
    lines.append("")
    lines.append(f"(Evidence files considered: {evidence_count})")
    _write_text(path, "\n".join(lines))
    return path


# ---------- Main loop ----------
def run_smoke(profile_path: Path, poll_sec: float, timeout_processed_sec: float) -> int:
    repo_root = REPO_ROOT
    profile = load_profile(profile_path)
    output_dir = get_output_dir(profile, repo_root)
    state_path = repo_root / (profile.get("state_file") or "archive/old-results/supervisor/supervisor_state.json")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path)
    report_prefix = profile.get("reports_prefix") or "round_"
    report_suffix = profile.get("report_suffix") or "_report.md"
    critic_suffix = profile.get("critic_suffix") or "_critic.json"
    steps = (profile.get("step_graph") or {}).get("steps") or CRITIC_SCHEMA_STEPS

    k = state.get("round", 0)
    critic = smoke_critic_json()
    ok, errs = validate_critic(critic, steps)
    if not ok:
        print(f"[smoke] invalid critic: {errs}")
        return 1

    critic_path = output_dir / f"{report_prefix}{k}{critic_suffix}"
    _write_json(critic_path, critic)
    print(f"[smoke] wrote {critic_path}")

    local_defaults = profile.get("local_task_defaults") or {}
    local_defaults.setdefault("start_cloud", False)
    dummy_intent = "Smoke: write a single line to summary.md in your job workspace. No other changes."
    stem = f"supervisor_smoke_dummy_{_now_tag()}"
    write_inbox_request(stem, {"intent": dummy_intent, **local_defaults}, local_defaults)
    print(f"[smoke] wrote inbox request {stem}.json; waiting for processed (timeout={timeout_processed_sec}s)...")

    if not wait_inbox_processed(stem, timeout_processed_sec, poll_sec):
        print("[smoke] timeout waiting for inbox to be processed (is MCP server with inbox watcher running?)")
        enqueued = []
    else:
        enqueued = [{"intent": dummy_intent, "stem": stem, "task_hash": "smoke"}]
    needs_user = any(t.get("needs_user_decision") for t in critic.get("next_tasks") or [])
    write_round_report(output_dir, k, report_prefix, report_suffix, critic, enqueued, needs_user, 0)
    report_path = output_dir / f"{report_prefix}{k}{report_suffix}"
    print(f"[smoke] report written: {report_path}")
    return 0


def run_supervisor(
    profile_path: Path,
    hours: float,
    poll_sec: float,
    max_rounds: Optional[int],
    dry_run: bool,
) -> int:
    repo_root = REPO_ROOT
    profile = load_profile(profile_path)
    output_dir = get_output_dir(profile, repo_root)
    state_path = repo_root / (profile.get("state_file") or "archive/old-results/supervisor/supervisor_state.json")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path)
    policy = profile.get("policy") or {}
    steps = (profile.get("step_graph") or {}).get("steps") or CRITIC_SCHEMA_STEPS
    report_prefix = profile.get("reports_prefix") or "round_"
    report_suffix = profile.get("report_suffix") or "_report.md"
    critic_suffix = profile.get("critic_suffix") or "_critic.json"
    cooldown = policy.get("cooldown_seconds", 1200)
    max_per_round = policy.get("max_tasks_per_round", 3)
    allow_cloud = policy.get("allow_cloud", False)
    deadline = time.monotonic() + hours * 3600
    round_cap = max_rounds or 999

    evidence_paths = gather_evidence(profile, repo_root)
    print(f"[supervisor] evidence files: {len(evidence_paths)}")

    while state.get("round", 0) < round_cap and time.monotonic() < deadline:
        k = state.get("round", 0)
        state["round"] = k + 1
        save_state(state_path, state)

        critic_intent = build_critic_intent(evidence_paths, profile.get("step_graph") or {}, repo_root)
        stem = f"supervisor_round{k}_critic_{_now_tag()}"
        payload = {
            "intent": critic_intent,
            "start_cloud": allow_cloud,
            "job_type": "experiment",
        }
        if dry_run:
            print(f"[dry-run] would send critic request stem={stem}")
            critic = smoke_critic_json()
        else:
            write_inbox_request(stem, payload, profile.get("local_task_defaults") or {})
            if not wait_inbox_processed(stem, timeout_sec=600, poll_sec=poll_sec):
                print(f"[supervisor] round {k}: timeout waiting for critic job to be picked up")
                critic = smoke_critic_json()
            else:
                job_id = get_job_id_from_processed(stem)
                if not job_id:
                    print(f"[supervisor] round {k}: could not find job_id in processed")
                    critic = smoke_critic_json()
                else:
                    if not poll_job_until_complete(job_id, timeout_sec=3600, poll_sec=poll_sec):
                        print(f"[supervisor] round {k}: job {job_id} did not complete in time")
                        critic = smoke_critic_json()
                    else:
                        critic = read_critic_from_job(job_id, repo_root) or smoke_critic_json()

        ok, errs = validate_critic(critic, steps)
        if not ok:
            critic = smoke_critic_json()

        critic_path = output_dir / f"{report_prefix}{k}{critic_suffix}"
        _write_json(critic_path, critic)

        needs_user = any((t or {}).get("needs_user_decision") for t in critic.get("next_tasks") or [])
        if needs_user and policy.get("stop_on_user_decision", True):
            enqueued = []
            write_round_report(output_dir, k, report_prefix, report_suffix, critic, enqueued, True, len(evidence_paths))
            print(f"[supervisor] round {k}: needs_user_decision=true, stopping")
            return 0

        enqueued = enqueue_action_tasks(profile, critic, state, output_dir, dry_run, steps)
        save_state(state_path, state)
        write_round_report(output_dir, k, report_prefix, report_suffix, critic, enqueued, False, len(evidence_paths))
        print(f"[supervisor] round {k} done; enqueued {len(enqueued)} tasks")

        if time.monotonic() + cooldown > deadline:
            break
        if not dry_run:
            time.sleep(cooldown)
        else:
            print("[dry-run] skipping cooldown")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="THThesis Research Supervisor — N-hour auto-iteration via inbox/Codex.")
    ap.add_argument("--profile", type=Path, default=REPO_ROOT / "configs" / "supervisor_profile.json")
    ap.add_argument("--hours", type=float, default=6.0, help="Max run time in hours")
    ap.add_argument("--poll-sec", type=float, default=30.0, help="Poll interval for inbox/job status")
    ap.add_argument("--max-rounds", type=int, default=None, help="Cap number of rounds")
    ap.add_argument("--dry-run", action="store_true", help="Only produce reports, do not enqueue inbox")
    ap.add_argument("--smoke", action="store_true", help="1 critic, 1 dummy task, wait processed, report only")
    args = ap.parse_args()

    if args.smoke:
        return run_smoke(args.profile, args.poll_sec, timeout_processed_sec=120)
    return run_supervisor(args.profile, args.hours, args.poll_sec, args.max_rounds, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
