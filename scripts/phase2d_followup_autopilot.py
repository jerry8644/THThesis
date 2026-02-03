#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if not VENV_PY.exists():
    raise RuntimeError("Cannot find venv python under .venv/ or venv/")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _parse_refine_summary(path: Path) -> List[Dict[str, Any]]:
    # Parse markdown table rows (simple, robust enough for our generated format).
    lines = _read_text(path).splitlines()
    rows: List[Dict[str, Any]] = []
    for ln in lines:
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.strip().strip("|").split("|")]
        if len(parts) < 8:
            continue
        if parts[0] in {"method", "---"}:
            continue
        # method | anchor | best(min_sep,window) | corr_real_mean | ipi_ok_all | ctrl_anchor_abs_max | ctrl_target_abs_max | rms_ratio_min
        try:
            rows.append(
                {
                    "method": parts[0],
                    "anchor": parts[1],
                    "best": parts[2],
                    "corr_real_mean": float(parts[3]),
                    "ipi_ok_all": parts[4].lower() == "true",
                    "ctrl_anchor_abs_max": float(parts[5]),
                    "ctrl_target_abs_max": float(parts[6]),
                    "rms_ratio_min": float(parts[7]),
                }
            )
        except Exception:
            continue
    return rows


def _needs_followup(row: Dict[str, Any]) -> bool:
    # Conservative gate: must satisfy all to be "done".
    if row["corr_real_mean"] < 0.50:
        return True
    if not row["ipi_ok_all"]:
        return True
    if row["ctrl_anchor_abs_max"] > 0.20 or row["ctrl_target_abs_max"] > 0.20:
        return True
    if row["rms_ratio_min"] < 3.0:
        return True
    return False


def _run(cmd: List[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, check=False)
    return int(proc.returncode)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D follow-up autopilot: run additional experiments if still insufficient.")
    p.add_argument("--watch-refine-dir", required=True, help="Directory that will produce refine_summary.md")
    p.add_argument("--poll-sec", type=float, default=60.0)
    p.add_argument("--output-root", default="results/phase2/phase2D_followups")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    watch_dir = REPO_ROOT / str(args.watch_refine_dir)
    refine_summary = watch_dir / "refine_summary.md"
    out_root = REPO_ROOT / str(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # wait until refine finishes
    while not refine_summary.exists():
        time.sleep(float(args.poll_sec))

    rows = _parse_refine_summary(refine_summary)
    todo = [r for r in rows if _needs_followup(r)]
    (out_root / f"todo_{_now_tag()}.json").write_text(json.dumps(todo, ensure_ascii=True, indent=2), encoding="utf-8")

    # Follow-up policy:
    # - If phase-family (hilbert/derivative/poincare) still fails, run deeper sweep with phase0/cycle and smaller min_sep.
    phase_family = {r["method"] for r in todo if r.get("method") in {"hilbert_phase", "derivative_phase", "poincare_crossing"}}
    if phase_family:
        tag = _now_tag()
        out_dir = out_root / f"phase_family_sweep_{tag}"
        cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_phase_family_sweep.py"),
            "--output-dir",
            str(out_dir),
        ]
        _run(cmd, cwd=REPO_ROOT, log_path=out_dir / "run.log")


if __name__ == "__main__":
    main()
