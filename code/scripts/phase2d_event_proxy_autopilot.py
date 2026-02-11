#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if not VENV_PY.exists():
    raise RuntimeError("Cannot find venv python under .venv/ or venv/")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _run(cmd: List[str], cwd: Path, log_path: Path, timeout_sec: Optional[float] = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, timeout=timeout_sec, check=False)
    return int(proc.returncode)


def _gate_pass(
    real: Dict[str, Any],
    shuf_anchor: Dict[str, Any],
    shuf_target: Dict[str, Any],
    corr_threshold: float,
    ctrl_corr_max: float,
    rms_ratio_min: float,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    corr_real = _safe_float(real.get("corr_mean"))
    ipi_ok = bool(real.get("ipi_monotonic_ok"))
    corr_a = abs(_safe_float(shuf_anchor.get("corr_mean")))
    corr_t = abs(_safe_float(shuf_target.get("corr_mean")))
    rms_real = _safe_float(real.get("template_rms_mean"))
    rms_ctrl = float(
        (_safe_float(shuf_anchor.get("template_rms_mean")) + _safe_float(shuf_target.get("template_rms_mean"))) / 2.0
    )
    rms_ratio = (rms_real / rms_ctrl) if (rms_ctrl and rms_ctrl > 0 and rms_real == rms_real) else float("nan")

    if not (corr_real == corr_real and corr_real >= corr_threshold):
        reasons.append(f"corr_mean(real) < {corr_threshold:.2f} or NaN")
    if not ipi_ok:
        reasons.append("IPI monotonicity failed (slow>normal>fast)")
    if not (corr_a == corr_a and corr_a <= ctrl_corr_max):
        reasons.append(f"|corr(shuffled_anchor)| > {ctrl_corr_max:.2f} or NaN")
    if not (corr_t == corr_t and corr_t <= ctrl_corr_max):
        reasons.append(f"|corr(shuffled_target)| > {ctrl_corr_max:.2f} or NaN")
    if not (rms_ratio == rms_ratio and rms_ratio >= rms_ratio_min):
        reasons.append(f"RMS ratio (real/ctrl) < {rms_ratio_min:.1f} or NaN")
    return (len(reasons) == 0), reasons


@dataclass(frozen=True)
class Gate:
    corr_threshold: float = 0.50
    ctrl_corr_max: float = 0.20
    rms_ratio_min: float = 3.0


def _summarize_baseline(best_results: List[Dict[str, Any]], gate: Gate) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"passed": [], "failed": []}
    for item in best_results:
        real = item.get("real") or {}
        sa = item.get("shuffled_anchor") or {}
        st = item.get("shuffled_target") or {}
        ok, reasons = _gate_pass(real, sa, st, gate.corr_threshold, gate.ctrl_corr_max, gate.rms_ratio_min)
        entry = {
            "method": item.get("method"),
            "anchor": item.get("anchor"),
            "score": item.get("score"),
            "best_params": item.get("best_params"),
            "ok": ok,
            "reasons": reasons,
            "corr_real": _safe_float(real.get("corr_mean")),
            "ipi_ok": bool(real.get("ipi_monotonic_ok", False)),
            "corr_shuf_anchor": _safe_float(sa.get("corr_mean")),
            "corr_shuf_target": _safe_float(st.get("corr_mean")),
            "rms_real": _safe_float(real.get("template_rms_mean")),
        }
        if ok:
            summary["passed"].append(entry)
        else:
            summary["failed"].append(entry)
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D autopilot: run baseline, analyze, refine failing methods, repeat.")
    p.add_argument("--output-root", default="results/phase2/phase2D_autopilot")
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--anchors", nargs="+", default=["axis:x", "magnitude"])
    p.add_argument("--baseline-min-sep", type=float, default=0.40)
    p.add_argument("--baseline-window", type=float, default=0.50)
    p.add_argument("--loop-min", type=float, default=10.0)
    p.add_argument("--max-hours", type=float, default=10.0)
    p.add_argument("--gate-corr", type=float, default=0.50)
    p.add_argument("--gate-ctrl-corr", type=float, default=0.20)
    p.add_argument("--gate-rms-ratio", type=float, default=3.0)
    p.add_argument("--refine-only-failed", action="store_true", default=True)
    p.add_argument("--refine-max-runs", type=int, default=0, help="If >0, cap refinement invocations per loop.")
    p.add_argument("--refine-jobs", type=int, default=0, help="Parallel jobs for refinement runner (0=auto).")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--min-sep-grid",
        nargs="+",
        type=float,
        default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
    )
    p.add_argument("--window-grid", nargs="+", type=float, default=[0.40, 0.50, 0.60])
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = REPO_ROOT / str(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "state.json"
    log_path = out_root / "autopilot.log"

    gate = Gate(
        corr_threshold=float(args.gate_corr),
        ctrl_corr_max=float(args.gate_ctrl_corr),
        rms_ratio_min=float(args.gate_rms_ratio),
    )

    started = time.time()
    state: Dict[str, Any] = {"runs": []}
    if state_path.exists():
        try:
            state = _read_json(state_path)
        except Exception:
            state = {"runs": []}

    while True:
        elapsed_h = (time.time() - started) / 3600.0
        if elapsed_h >= float(args.max_hours):
            break

        # 1) Baseline run
        base_tag = _now_tag()
        baseline_dir = out_root / f"baseline_{base_tag}"
        baseline_dir.mkdir(parents=True, exist_ok=True)

        baseline_cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_benchmark.py"),
            "--methods",
            "all",
            "--anchors",
            *list(args.anchors),
            "--target",
            str(args.target),
            "--min-sep-sec",
            f"{float(args.baseline_min_sep):.2f}",
            "--window-sec",
            f"{float(args.baseline_window):.2f}",
            "--seed",
            "0",
            "--output-dir",
            str(baseline_dir),
        ]
        rc = _run(baseline_cmd, cwd=REPO_ROOT, log_path=baseline_dir / "run.log")
        if rc != 0:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"[baseline] failed rc={rc} dir={baseline_dir}\n")
            time.sleep(float(args.loop_min) * 60.0)
            continue

        # 2) Postprocess (Gate report)
        post_cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_postprocess.py"),
            "--run-dir",
            str(baseline_dir),
        ]
        _run(post_cmd, cwd=REPO_ROOT, log_path=baseline_dir / "postprocess.log")

        best_path = baseline_dir / "best_results.json"
        best_results = _read_json(best_path) if best_path.exists() else []
        baseline_summary = _summarize_baseline(best_results, gate)
        _write_json(baseline_dir / "gate_summary.json", baseline_summary)

        # 3) If failures exist, launch refinement batch for the failed methods.
        refine_dir = out_root / f"refine_{base_tag}"
        refine_dir.mkdir(parents=True, exist_ok=True)

        refine_cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_refine_runner.py"),
            "--base-run-dir",
            str(baseline_dir),
            "--output-dir",
            str(refine_dir),
            "--anchors",
            *list(args.anchors),
            "--target",
            str(args.target),
            "--min-sep-grid",
            *[f"{float(v):.2f}" for v in args.min_sep_grid],
            "--window-grid",
            *[f"{float(v):.2f}" for v in args.window_grid],
            "--seeds",
            *[str(int(s)) for s in args.seeds],
            "--jobs",
            str(int(args.refine_jobs)),
        ]
        if bool(args.refine_only_failed):
            refine_cmd.append("--only-failed")
        if int(args.refine_max_runs) > 0:
            refine_cmd.extend(["--max-runs", str(int(args.refine_max_runs))])

        if baseline_summary.get("failed"):
            rc_refine = _run(refine_cmd, cwd=REPO_ROOT, log_path=refine_dir / "run.log", timeout_sec=None)
            if rc_refine != 0:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(f"[refine] failed rc={rc_refine} dir={refine_dir}\n")
        else:
            rc_refine = 0

        # record state
        state["runs"].append(
            {
                "tag": base_tag,
                "baseline_dir": str(baseline_dir),
                "refine_dir": str(refine_dir),
                "baseline_passed": len(baseline_summary.get("passed", [])),
                "baseline_failed": len(baseline_summary.get("failed", [])),
                "baseline_rc": rc,
                "refine_rc": rc_refine,
            }
        )
        _write_json(state_path, state)

        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                f"[loop] tag={base_tag} baseline_failed={len(baseline_summary.get('failed', []))} baseline_dir={baseline_dir} refine_dir={refine_dir}\n"
            )

        time.sleep(float(args.loop_min) * 60.0)


if __name__ == "__main__":
    main()
