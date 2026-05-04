#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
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
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase3_eval_utils import aggregate_metric_pair, support_level  # noqa: E402


METRIC_SPECS: List[Tuple[str, str]] = [
    ("median_step_duration_sec", "step_duration"),
    ("median_stride_duration_sec", "stride_duration"),
    ("cadence_spm", "cadence"),
]
SPEED_LABELS = ["slow", "normal", "fast"]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _metric_err_col(metric_col: str) -> str:
    return f"hs_{metric_col}_abs_rel_error_pct"


def _metric_signed_col(metric_col: str) -> str:
    return f"hs_{metric_col}_signed_error"


def _overall_verdict(metric_levels: Sequence[str]) -> str:
    levels = list(metric_levels)
    if levels and all(level == "supported" for level in levels):
        return "supported by current evidence"
    if levels and all(level in {"supported", "partially supported"} for level in levels) and any(
        level == "supported" for level in levels
    ):
        return "partially supported"
    return "not supported"


def _subject_support_level(row: Dict[str, Any]) -> str:
    vals = [row[f"{metric_name}_median_abs_rel_error_pct"] for _metric_col, metric_name in METRIC_SPECS]
    if all(np.isfinite(v) and float(v) <= 5.0 for v in vals):
        return "supported"
    if all(np.isfinite(v) and float(v) <= 10.0 for v in vals):
        return "partially supported"
    return "not supported"


def _safe_q(v: Sequence[float], q: float) -> float:
    x = np.asarray(v, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, q))


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals: List[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.6f}".rstrip("0").rstrip(".") if np.isfinite(v) else "nan")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _assign_speed_bins(retained: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = retained.copy()
    cadence = out["hs_cadence_spm"].to_numpy(dtype=float)
    finite_mask = np.isfinite(cadence)
    if int(np.sum(finite_mask)) < 3:
        raise RuntimeError("Need at least 3 finite QA-pass gold cadence values to define tertiles")

    ranks = pd.Series(cadence[finite_mask]).rank(method="first")
    bins = pd.qcut(ranks, 3, labels=SPEED_LABELS)
    out["speed_bin"] = pd.Series([None] * len(out), index=out.index, dtype="object")
    out.loc[finite_mask, "speed_bin"] = bins.astype(str).to_numpy()

    q1 = _safe_q(cadence[finite_mask], 1.0 / 3.0)
    q2 = _safe_q(cadence[finite_mask], 2.0 / 3.0)
    meta = {
        "assignment": "gold_hs_cadence_spm_ranked_tertiles",
        "q33_hs_cadence_spm": q1,
        "q67_hs_cadence_spm": q2,
        "counts": {label: int(np.sum(out["speed_bin"] == label)) for label in SPEED_LABELS},
    }
    return out, meta


def _aggregate_overall(retained: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metric_levels: List[str] = []
    for metric_col, metric_name in METRIC_SPECS:
        stats = aggregate_metric_pair(retained, f"refined_{metric_col}", f"hs_{metric_col}", f"hs_{metric_col}")
        level = support_level(stats["median_abs_rel_error_pct"], stats["icc_2_1"])
        metric_levels.append(level)
        rows.append(
            {
                "metric": metric_name,
                **stats,
                "support_level": level,
            }
        )
    verdict = _overall_verdict(metric_levels)
    for row in rows:
        row["overall_verdict"] = verdict
        row["n_subjects"] = int(retained["subject"].dropna().nunique())
        row["n_trials_retained"] = int(len(retained))
    return pd.DataFrame(rows)


def _aggregate_by_subject(retained: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for subject, sdf in retained.groupby("subject", dropna=True):
        row: Dict[str, Any] = {
            "subject": subject,
            "n_trials": int(len(sdf)),
        }
        for metric_col, metric_name in METRIC_SPECS:
            vals = sdf[_metric_err_col(metric_col)].to_numpy(dtype=float)
            row[f"{metric_name}_median_abs_rel_error_pct"] = float(np.nanmedian(vals))
            row[f"{metric_name}_iqr_abs_rel_error_pct"] = _safe_q(vals, 0.75) - _safe_q(vals, 0.25)
        row["subject_support_level"] = _subject_support_level(row)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["subject_support_level", "subject"], ascending=[True, True]).reset_index(drop=True)


def _aggregate_speed_bin(retained: pd.DataFrame, speed_bin: str) -> Dict[str, Any]:
    sdf = retained[retained["speed_bin"] == speed_bin].copy()
    row: Dict[str, Any] = {
        "speed_bin": speed_bin,
        "n_trials": int(len(sdf)),
        "n_subjects": int(sdf["subject"].dropna().nunique()),
        "gold_hs_cadence_spm_median": float(np.nanmedian(sdf["hs_cadence_spm"].to_numpy(dtype=float))),
        "gold_hs_cadence_spm_min": float(np.nanmin(sdf["hs_cadence_spm"].to_numpy(dtype=float))),
        "gold_hs_cadence_spm_max": float(np.nanmax(sdf["hs_cadence_spm"].to_numpy(dtype=float))),
    }
    levels: List[str] = []
    for metric_col, metric_name in METRIC_SPECS:
        stats = aggregate_metric_pair(sdf, f"refined_{metric_col}", f"hs_{metric_col}", f"hs_{metric_col}")
        level = support_level(stats["median_abs_rel_error_pct"], stats["icc_2_1"])
        levels.append(level)
        for key, val in stats.items():
            row[f"{metric_name}_{key}"] = val
        row[f"{metric_name}_support_level"] = level
    row["overall_verdict"] = _overall_verdict(levels)
    return row


def _aggregate_by_speed_bin(retained: pd.DataFrame) -> pd.DataFrame:
    rows = [_aggregate_speed_bin(retained, speed_bin) for speed_bin in SPEED_LABELS]
    return pd.DataFrame(rows)


def _write_distribution_csv(series: pd.Series, out_path: Path, label_col: str) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).rename_axis(label_col).reset_index(name="count")
    total = int(counts["count"].sum()) if not counts.empty else 0
    counts["ratio"] = counts["count"] / float(total) if total else np.nan
    counts.to_csv(out_path, index=False)
    return counts


def _cross_person_statement(subject_df: pd.DataFrame) -> str:
    if subject_df.empty:
        return "Cross-person stability is not evaluable because no QA-pass subjects remained."
    counts = subject_df["subject_support_level"].value_counts()
    supported = int(counts.get("supported", 0))
    partial = int(counts.get("partially supported", 0))
    not_supported = int(counts.get("not supported", 0))
    total = int(len(subject_df))
    if supported == total:
        return f"Candidate 1 is stable across people: all {total} retained subjects are supported."
    if supported + partial == total and supported / float(total) >= 0.70:
        return (
            f"Candidate 1 is generally stable across people: {supported}/{total} subjects are supported and "
            f"the remaining {partial} are partially supported."
        )
    if supported + partial >= max(1, int(np.ceil(0.80 * total))):
        return (
            f"Candidate 1 remains usable across people but stability weakens for a minority: "
            f"{supported} supported, {partial} partially supported, {not_supported} not supported."
        )
    return (
        f"Candidate 1 is not stably supported across people in this dataset: "
        f"{supported} supported, {partial} partially supported, {not_supported} not supported."
    )


def _cross_speed_statement(speed_df: pd.DataFrame) -> str:
    if speed_df.empty:
        return "Cross-speed stability is not evaluable because no speed bins were formed."
    verdicts = speed_df["overall_verdict"].astype(str).tolist()
    supported = sum(v == "supported by current evidence" for v in verdicts)
    partial = sum(v == "partially supported" for v in verdicts)
    not_supported = sum(v == "not supported" for v in verdicts)
    if supported == len(verdicts):
        return "Candidate 1 is stable across gold-derived speed bins: all slow/normal/fast bins are supported."
    if supported >= 2 and not_supported == 0:
        return (
            "Candidate 1 is generally stable across gold-derived speed bins: "
            f"{supported} bins are supported and {partial} bins are partially supported."
        )
    return (
        "Candidate 1 does not remain uniformly stable across gold-derived speed bins: "
        f"{supported} supported, {partial} partially supported, {not_supported} not supported."
    )


def _write_markdown(
    out_dir: Path,
    retained: pd.DataFrame,
    speed_meta: Dict[str, Any],
    overall_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    speed_df: pd.DataFrame,
    subject_dist: pd.DataFrame,
    speed_dist: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.extend(
        [
            "# Candidate 1 Dataset Stratified Evaluation",
            "",
            f"- retained QA-pass trials: `{int(len(retained))}`",
            f"- retained subjects: `{int(retained['subject'].dropna().nunique())}`",
            f"- speed assignment: `{speed_meta['assignment']}`",
            f"- gold cadence tertiles: `q33={speed_meta['q33_hs_cadence_spm']:.3f}`, `q67={speed_meta['q67_hs_cadence_spm']:.3f}`",
            "",
            "## Direct answers",
            "",
            f"- {_cross_person_statement(subject_df)}",
            f"- {_cross_speed_statement(speed_df)}",
            "",
            "## Overall summary",
            "",
            _md_table(overall_df),
            "",
            "## Subject support distribution",
            "",
            _md_table(subject_dist),
            "",
            "## Speed-bin summary",
            "",
            _md_table(
                speed_df[
                    [
                        "speed_bin",
                        "n_trials",
                        "n_subjects",
                        "gold_hs_cadence_spm_median",
                        "step_duration_support_level",
                        "stride_duration_support_level",
                        "cadence_support_level",
                        "overall_verdict",
                    ]
                ]
            ),
            "",
            "## Speed-bin support distribution",
            "",
            _md_table(speed_dist),
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build cross-person and cross-speed summaries from Candidate 1 per-trial agreement results.")
    p.add_argument(
        "--per-trial-csv",
        required=True,
        help="per_trial_results.csv from phase3_candidate1_refined_value_agreement_eval.py",
    )
    p.add_argument(
        "--metadata-csv",
        default="",
        help="Optional dataset metadata CSV. If present, merges on `trial` where possible.",
    )
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: sibling folder under the per-trial result directory.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    per_trial_csv = Path(args.per_trial_csv).expanduser().resolve()
    if not per_trial_csv.is_file():
        raise FileNotFoundError(f"per-trial CSV not found: {per_trial_csv}")

    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else per_trial_csv.parent / f"stratified_eval_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(per_trial_csv)
    if args.metadata_csv:
        meta_csv = Path(args.metadata_csv).expanduser().resolve()
        if meta_csv.is_file():
            meta_df = pd.read_csv(meta_csv)
            if "trial" in meta_df.columns:
                extra_cols = [c for c in meta_df.columns if c not in df.columns or c == "trial"]
                df = df.merge(meta_df[extra_cols], on="trial", how="left")

    retained = df[df["qa_status"] == "pass"].copy()
    if retained.empty:
        raise RuntimeError("No QA-pass trials available for stratified evaluation")
    retained, speed_meta = _assign_speed_bins(retained)

    overall_df = _aggregate_overall(retained)
    subject_df = _aggregate_by_subject(retained)
    speed_df = _aggregate_by_speed_bin(retained)

    overall_df.to_csv(out_dir / "overall_summary.csv", index=False)
    subject_df.to_csv(out_dir / "by_subject.csv", index=False)
    speed_df.to_csv(out_dir / "by_speed_bin.csv", index=False)
    retained.to_csv(out_dir / "retained_with_speed_bins.csv", index=False)
    (out_dir / "speed_bin_definition.json").write_text(json.dumps(speed_meta, indent=2), encoding="utf-8")

    subject_dist = _write_distribution_csv(subject_df["subject_support_level"], out_dir / "subject_support_distribution.csv", "subject_support_level")
    speed_dist = _write_distribution_csv(speed_df["overall_verdict"], out_dir / "speed_bin_support_distribution.csv", "overall_verdict")
    _write_markdown(out_dir, retained, speed_meta, overall_df, subject_df, speed_df, subject_dist, speed_dist)
    print(out_dir)


if __name__ == "__main__":
    main()
