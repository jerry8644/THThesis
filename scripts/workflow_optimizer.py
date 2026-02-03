#!/usr/bin/env python3
"""
Workflow Optimizer — 持續監督並優化 repo 內所有 workflow（含 agent 使用方式），直到你叫他停為止。

- 監督對象：workflow.md、agent_usage.md、Cursor 規則、.vscode tasks、Research Supervisor、
  MCP jobs/inbox、run_pipeline、copilot-instructions 等（見 configs/workflow_registry.json）。
- 停止方式：建立 stop 檔即可停止（預設 configs/workflow_optimizer_stop）。
  刪除該檔後可再次啟動優化迴圈。

Usage:
  workflow_optimizer.py --smoke     # 一輪乾跑，檢查 stop 與 registry，不寫入
  workflow_optimizer.py --once     # 執行一輪，寫入 proposals
  workflow_optimizer.py --daemon   # 依 interval 持續跑，每次迴圈前檢查 stop 檔
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def load_profile(profile_path: Path) -> Dict[str, Any]:
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_registry(registry_path: Path) -> Dict[str, Any]:
    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_stop_requested(profile: Dict[str, Any], repo_root: Path) -> bool:
    stop_file = profile.get("stop_file") or "configs/workflow_optimizer_stop"
    path = (repo_root / stop_file).resolve()
    return path.exists()


def collect_signals_for_workflow(
    wf: Dict[str, Any], repo_root: Path, profile: Dict[str, Any]
) -> Dict[str, Any]:
    """Collect read-only signals for one workflow (existence, recent activity, errors)."""
    signals = wf.get("signals") or {}
    out: Dict[str, Any] = {
        "workflow_id": wf.get("id"),
        "name": wf.get("name"),
        "type": wf.get("type"),
        "paths_exist": {},
        "recent_events": 0,
        "issues": [],
    }
    for key, rel_path in signals.items():
        if key in ("doc_path", "config_path", "dir", "tasks_path", "state_file", "output_dir"):
            p = repo_root / (rel_path if isinstance(rel_path, str) else rel_path)
            out["paths_exist"][key] = p.exists()
            if key == "state_file" and p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    out["state_preview"] = {k: v for k, v in list(data.items())[:5]}
                except Exception:
                    out["state_preview"] = None
        elif key == "monitor_jsonl":
            p = repo_root / rel_path
            out["paths_exist"]["monitor_jsonl"] = p.exists()
            if p.exists():
                try:
                    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    out["recent_events"] = len(lines[-100:])  # last 100 lines
                    # count error-like events in last 50
                    recent = lines[-50:]
                    err_like = sum(1 for ln in recent if "error" in ln.lower() or "fail" in ln.lower())
                    if err_like > 5:
                        out["issues"].append(f"monitor 近期 {err_like} 筆疑似錯誤/失敗事件")
                except Exception:
                    pass
    config_path = wf.get("config_path")
    if config_path:
        p = repo_root / config_path
        out["paths_exist"]["config"] = p.exists()
        if not p.exists() and wf.get("type") in ("doc", "cursor"):
            out["issues"].append(f"設定/文件不存在: {config_path}")
    return out


def propose_improvements(
    workflow_signals: List[Dict[str, Any]], repo_root: Path, profile: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Generate improvement proposals from collected signals. Kept simple and deterministic."""
    proposals: List[Dict[str, Any]] = []
    max_per = profile.get("max_proposals_per_round", 10)

    for sig in workflow_signals:
        if len(proposals) >= max_per:
            break
        wf_id = sig.get("workflow_id") or ""
        name = sig.get("name") or wf_id
        issues = sig.get("issues") or []
        paths_exist = sig.get("paths_exist") or {}

        if not paths_exist.get("config", True) and sig.get("type") == "doc":
            proposals.append({
                "workflow_id": wf_id,
                "title": f"補齊缺失文件: {name}",
                "suggestion": f"請建立或還原 {sig.get('config_path', '')}，或從 registry 移除該項。",
                "priority": "high",
            })
        if "monitor 近期" in str(issues):
            proposals.append({
                "workflow_id": wf_id,
                "title": f"檢查 MCP/Job 錯誤率: {name}",
                "suggestion": "檢視 results/monitor.jsonl 近期事件，必要時調整 task 設計或重試策略。",
                "priority": "medium",
            })
        if wf_id == "agent_usage" and not (repo_root / "Thesis/00_State/agent_usage.md").exists():
            proposals.append({
                "workflow_id": wf_id,
                "title": "建立 Agent 使用方式文件",
                "suggestion": "在 Thesis/00_State/agent_usage.md 記錄 Cursor/Codex/MCP 的觸發時機與慣例，方便優化與 onboarding。",
                "priority": "medium",
            })

    # One generic proposal per round when we have multiple workflows (consolidation check)
    if len(workflow_signals) >= 3 and len(proposals) < max_per:
        proposals.append({
            "workflow_id": "_meta",
            "title": "定期檢視 workflow 一致性",
            "suggestion": "確認 workflow.md、agent_usage.md、copilot-instructions 與實際使用方式一致。",
            "priority": "low",
        })
    return proposals[:max_per]


def run_one_round(
    profile_path: Path,
    repo_root: Path,
    dry_run: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    profile = load_profile(profile_path)
    registry_path = repo_root / (profile.get("registry_path") or "configs/workflow_registry.json")
    registry = load_registry(registry_path)
    workflows = registry.get("workflows") or []
    signals_list: List[Dict[str, Any]] = []
    for wf in workflows:
        signals_list.append(collect_signals_for_workflow(wf, repo_root, profile))
    proposals = propose_improvements(signals_list, repo_root, profile)
    state = {
        "last_run": _now_iso(),
        "round_dry_run": dry_run,
        "workflows_checked": len(workflows),
        "proposals_count": len(proposals),
    }
    return state, proposals


def write_proposals_and_state(
    profile: Dict[str, Any],
    repo_root: Path,
    state: Dict[str, Any],
    proposals: List[Dict[str, Any]],
) -> Optional[Path]:
    proposals_dir = repo_root / (profile.get("proposals_dir") or "results/workflow_optimizer/proposals")
    state_file = repo_root / (profile.get("state_file") or "results/workflow_optimizer/optimizer_state.json")
    proposals_dir.mkdir(parents=True, exist_ok=True)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not proposals:
        return None
    tag = _now_tag()
    md_path = proposals_dir / f"proposal_{tag}.md"
    lines = [
        "# Workflow 優化建議",
        "",
        f"產生時間: {state.get('last_run', '')}",
        f"本輪檢查 workflow 數: {state.get('workflows_checked', 0)}",
        "",
        "## 建議項目",
        "",
    ]
    for i, p in enumerate(proposals, 1):
        lines.append(f"### {i}. [{p.get('priority', 'medium')}] {p.get('title', '')}")
        lines.append("")
        lines.append(p.get("suggestion", ""))
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_smoke(profile_path: Path, repo_root: Path) -> int:
    """Smoke test: stop flag + one round dry run."""
    profile = load_profile(profile_path)
    stop_file = profile.get("stop_file") or "configs/workflow_optimizer_stop"
    stop_path = repo_root / stop_file
    print(f"[smoke] stop file: {stop_path} (exists={stop_path.exists()})")
    if stop_path.exists():
        print("[smoke] STOP 檔存在，優化器應在 daemon 模式下會直接退出。")
    state, proposals = run_one_round(profile_path, repo_root, dry_run=True)
    print(f"[smoke] round state: {state}")
    print(f"[smoke] proposals (dry-run): {len(proposals)}")
    for p in proposals[:5]:
        print(f"  - [{p.get('priority')}] {p.get('title')}")
    print("[smoke] OK")
    return 0


def run_once(profile_path: Path, repo_root: Path) -> int:
    """Run one round and write proposals + state."""
    profile = load_profile(profile_path)
    if is_stop_requested(profile, repo_root):
        print("[optimizer] Stop 檔存在，本輪不執行。刪除 stop 檔後再試。")
        return 0
    state, proposals = run_one_round(profile_path, repo_root, dry_run=False)
    written = write_proposals_and_state(profile, repo_root, state, proposals)
    print(f"[optimizer] round done. proposals={len(proposals)} state={state.get('state_file', '')}")
    if written:
        print(f"[optimizer] proposal written: {written}")
    return 0


def run_daemon(profile_path: Path, repo_root: Path, interval_sec: float) -> int:
    """Loop: each iteration check stop → run one round → sleep."""
    profile = load_profile(profile_path)
    interval = interval_sec or profile.get("interval_sec", 3600)
    print(f"[optimizer] daemon started, interval={interval}s. 建立 stop 檔即可停止: {repo_root / (profile.get('stop_file') or 'configs/workflow_optimizer_stop')}")
    while True:
        if is_stop_requested(profile, repo_root):
            print("[optimizer] Stop 檔偵測到，結束 daemon。")
            return 0
        run_once(profile_path, repo_root)
        if is_stop_requested(profile, repo_root):
            return 0
        time.sleep(interval)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Workflow Optimizer — 持續監督並優化 repo 內所有 workflow，直到叫停為止。"
    )
    ap.add_argument(
        "--profile",
        type=Path,
        default=REPO_ROOT / "configs" / "workflow_optimizer_profile.json",
        help="Optimizer profile JSON",
    )
    ap.add_argument("--smoke", action="store_true", help="一輪乾跑，驗證 stop 與 registry")
    ap.add_argument("--once", action="store_true", help="執行一輪並寫入 proposals")
    ap.add_argument("--daemon", action="store_true", help="依 interval 持續跑，遇 stop 檔即停")
    ap.add_argument("--interval", type=float, default=None, help="Daemon 迴圈間隔（秒），預設用 profile")
    args = ap.parse_args()

    if args.smoke:
        return run_smoke(args.profile, REPO_ROOT)
    if args.once:
        return run_once(args.profile, REPO_ROOT)
    if args.daemon:
        return run_daemon(args.profile, REPO_ROOT, args.interval or 0)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
