#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parents[2], here.parents[1]]:
        if (cand / "data").exists():
            return cand
    return here.parents[1]


REPO_ROOT = _resolve_repo_root()
CODE_ROOT = REPO_ROOT / "code"
for p in [REPO_ROOT, CODE_ROOT]:
    sp = str(p)
    if p.exists() and sp not in sys.path:
        sys.path.insert(0, sp)

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd: List[str], workdir: Path) -> None:
    env = os.environ.copy()
    env["THESIS_VENV_REEXEC"] = "1"
    subprocess.run(cmd, cwd=str(workdir), env=env, check=True)


def _method_record(source: str, output_dir: Path, method: str, bundle: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": source,
        "output_dir": str(output_dir),
        "method": method,
        "double_support_median_abs_rel_error_pct": bundle["double_support"]["median_abs_rel_error_pct"],
        "double_support_icc_2_1": bundle["double_support"]["icc_2_1"],
        "single_support_median_abs_rel_error_pct": bundle["single_support"]["median_abs_rel_error_pct"],
        "single_support_icc_2_1": bundle["single_support"]["icc_2_1"],
        "mean_stance_median_abs_rel_error_pct": bundle["mean_stance"]["median_abs_rel_error_pct"],
        "mean_stance_icc_2_1": bundle["mean_stance"]["icc_2_1"],
        "mean_swing_median_abs_rel_error_pct": bundle["mean_swing"]["median_abs_rel_error_pct"],
        "mean_swing_icc_2_1": bundle["mean_swing"]["icc_2_1"],
    }


def _baseline_record(v1_baseline_bundle: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "double_support_median_abs_rel_error_pct": v1_baseline_bundle["double_support"]["median_abs_rel_error_pct"],
        "double_support_icc_2_1": v1_baseline_bundle["double_support"]["icc_2_1"],
        "single_support_median_abs_rel_error_pct": v1_baseline_bundle["single_support"]["median_abs_rel_error_pct"],
        "single_support_icc_2_1": v1_baseline_bundle["single_support"]["icc_2_1"],
    }


def _success(record: Dict[str, Any], v1_baseline: Dict[str, Any]) -> bool:
    ds_beats_v1 = (
        float(record["double_support_median_abs_rel_error_pct"]) < float(v1_baseline["double_support_median_abs_rel_error_pct"])
        and float(record["double_support_icc_2_1"]) > float(v1_baseline["double_support_icc_2_1"])
    )
    ss_non_regress = not (
        float(record["single_support_median_abs_rel_error_pct"]) > float(v1_baseline["single_support_median_abs_rel_error_pct"])
        and float(record["single_support_icc_2_1"]) < float(v1_baseline["single_support_icc_2_1"])
    )
    stance_ok = (
        float(record["mean_stance_median_abs_rel_error_pct"]) <= 15.0
        and float(record["mean_stance_icc_2_1"]) >= 0.75
    )
    swing_ok = (
        float(record["mean_swing_median_abs_rel_error_pct"]) <= 15.0
        and float(record["mean_swing_icc_2_1"]) >= 0.75
    )
    return bool(ds_beats_v1 and ss_non_regress and stance_ok and swing_ok)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Candidate 1 support/phase search program.")
    p.add_argument("--refined-run", default=str(REPO_ROOT / "results/phase3/phase3_candidate1_refined_public_apply_20260408_global_mainline"))
    p.add_argument("--ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / "support_search" / f"support_search_runner_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    v0_dir = out_dir / "stage_v0"
    _run(
        [
            str(VENV_PY),
            "code/scripts/support_search_v0_diagnostics.py",
            "--refined-run",
            str(args.refined_run),
            "--ground-truth-dir",
            str(args.ground_truth_dir),
            "--calibration-fraction",
            str(float(args.calibration_fraction)),
            "--output-dir",
            str(v0_dir),
        ],
        REPO_ROOT,
    )
    v0 = json.loads((v0_dir / "aggregate_results.json").read_text(encoding="utf-8"))
    v1_baseline = _baseline_record(v0["test_eval"]["v1_baseline"])
    corrected_v2 = _method_record("v0_diagnostics", v0_dir, "corrected_v2", v0["test_eval"]["corrected_v2"])
    results.append(corrected_v2)

    stop = _success(corrected_v2, v1_baseline)

    if not stop:
        v1_dir = out_dir / "stage_v1"
        _run(
            [
                str(VENV_PY),
                "code/scripts/support_search_v1_ds_state.py",
                "--refined-run",
                str(args.refined_run),
                "--ground-truth-dir",
                str(args.ground_truth_dir),
                "--calibration-fraction",
                str(float(args.calibration_fraction)),
                "--output-dir",
                str(v1_dir),
            ],
            REPO_ROOT,
        )
        v1 = json.loads((v1_dir / "aggregate_results.json").read_text(encoding="utf-8"))
        for method in ["linear_basic", "linear_rich_smoothed"]:
            rec = _method_record("v1_ds_state", v1_dir, method, v1["test_eval"][method])
            results.append(rec)
            if _success(rec, v1_baseline):
                stop = True
                break

    if not stop:
        v2_dir = out_dir / "stage_v2"
        _run(
            [
                str(VENV_PY),
                "code/scripts/support_search_v2_gait_state.py",
                "--refined-run",
                str(args.refined_run),
                "--ground-truth-dir",
                str(args.ground_truth_dir),
                "--calibration-fraction",
                str(float(args.calibration_fraction)),
                "--output-dir",
                str(v2_dir),
            ],
            REPO_ROOT,
        )
        v2 = json.loads((v2_dir / "aggregate_results.json").read_text(encoding="utf-8"))
        for method in ["linear_viterbi", "linear_viterbi_phase_prior"]:
            rec = _method_record("v2_gait_state", v2_dir, method, v2["test_eval"][method])
            results.append(rec)
            if _success(rec, v1_baseline):
                stop = True
                break

    leaderboard = pd.DataFrame(results).sort_values(
        [
            "double_support_median_abs_rel_error_pct",
            "double_support_icc_2_1",
            "single_support_median_abs_rel_error_pct",
            "single_support_icc_2_1",
            "mean_stance_median_abs_rel_error_pct",
            "mean_swing_median_abs_rel_error_pct",
        ],
        ascending=[True, False, True, False, True, True],
    ).reset_index(drop=True)
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)

    best = leaderboard.iloc[0].to_dict() if not leaderboard.empty else {}
    success = bool(_success(best, v1_baseline)) if best else False

    summary_lines = [
        "# Support Search Runner",
        "",
        f"- stopped_on_success: `{str(bool(stop)).lower()}`",
        f"- final_success: `{str(bool(success)).lower()}`",
        "",
        "## Best Method",
        "",
    ]
    if best:
        summary_lines.extend(
            [
                f"- method: `{best['method']}`",
                f"- source: `{best['source']}`",
                f"- DS median abs relative error / ICC: `{best['double_support_median_abs_rel_error_pct']:.2f}% / {best['double_support_icc_2_1']:.3f}`",
                f"- SS median abs relative error / ICC: `{best['single_support_median_abs_rel_error_pct']:.2f}% / {best['single_support_icc_2_1']:.3f}`",
                f"- mean stance median abs relative error / ICC: `{best['mean_stance_median_abs_rel_error_pct']:.2f}% / {best['mean_stance_icc_2_1']:.3f}`",
                f"- mean swing median abs relative error / ICC: `{best['mean_swing_median_abs_rel_error_pct']:.2f}% / {best['mean_swing_icc_2_1']:.3f}`",
            ]
        )
    else:
        summary_lines.append("- no method results")
    summary_lines.extend(
        [
            "",
            "## Baseline Reference",
            "",
            f"- v1 baseline DS median abs relative error / ICC: `{v1_baseline['double_support_median_abs_rel_error_pct']:.2f}% / {v1_baseline['double_support_icc_2_1']:.3f}`",
            f"- v1 baseline SS median abs relative error / ICC: `{v1_baseline['single_support_median_abs_rel_error_pct']:.2f}% / {v1_baseline['single_support_icc_2_1']:.3f}`",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (out_dir / "aggregate_results.json").write_text(
        json.dumps(
            {
                "v1_baseline": v1_baseline,
                "results": results,
                "best": best,
                "success": success,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
