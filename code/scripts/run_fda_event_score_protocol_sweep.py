#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

import numpy as np  # noqa: E402

from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    RecordData,
    _aggregate_scenario_metrics,
    _evaluate_rows,
    _precision_recall_f1,
    _read_csv_dicts,
    _safe_mean,
    _train_source_model,
    _write_csv,
)


DEFAULT_MANIFEST = (
    REPO_ROOT
    / "results"
    / "fda_splits"
    / "rq3_split_sensitivity"
    / "seed_20260501"
    / "split_manifest.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "event_score_protocol_sweep"

PARAM_FIELDS = ["label_tol_sec", "peak_threshold", "min_sep_sec"]

SCENARIO_FIELDS = [
    *PARAM_FIELDS,
    "scenario_id",
    "source_train_records",
    "source_val_records",
    "n_ref_events",
    "n_pred_events",
    "event_count_abs_error_mean",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "timing_mae_sec",
    "timing_rmse_sec",
    "sample_auc_mean",
    "sample_f1_mean",
]

SUMMARY_FIELDS = [
    *PARAM_FIELDS,
    "n_scenarios",
    "mean_event_f1",
    "mean_timing_mae_sec",
    "mean_event_precision",
    "mean_event_recall",
    "mean_count_error_per_record",
    "mean_sample_auc",
    "selection_status",
    "selection_reason",
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _clone_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    out = copy.copy(args)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def _stable_score(*parts: str, seed: int) -> int:
    text = "|".join([str(seed), *[str(p) for p in parts]])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _limit_rows(rows: Sequence[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
    if int(limit) <= 0:
        return list(rows)
    return list(rows)[: int(limit)]


def _source_protocol_split(
    rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    seed: int,
    val_fraction: float,
    max_train_records: int,
    max_val_records: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    by_group: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        group = row.get("leakage_group") or row.get("session_id") or row.get("record_id")
        by_group[str(group)].append(row)

    groups = sorted(
        by_group,
        key=lambda g: _stable_score("protocol_sweep", scenario_id, g, seed=seed),
    )
    if len(groups) < 4:
        raise ValueError(f"{scenario_id}: not enough source groups for protocol split")

    n_val = max(1, int(round(len(groups) * float(val_fraction))))
    n_val = min(n_val, len(groups) - 1)
    val_groups = set(groups[:n_val])
    train_groups = set(groups[n_val:])

    train = [row for g in groups for row in by_group[g] if g in train_groups]
    val = [row for g in groups for row in by_group[g] if g in val_groups]
    return _limit_rows(train, max_train_records), _limit_rows(val, max_val_records)


def _scenario_rows(
    record_rows: Sequence[Dict[str, Any]],
    *,
    label_tol: float,
    peak_threshold: float,
    min_sep: float,
    source_train_records: int,
    source_val_records: int,
) -> Dict[str, Any]:
    scenario_metrics = _aggregate_scenario_metrics(record_rows)
    if len(scenario_metrics) != 1:
        raise ValueError(f"Expected one scenario metric row, got {len(scenario_metrics)}")
    row = dict(scenario_metrics[0])
    count_errors = [
        abs(int(r["n_pred_events"]) - int(r["n_ref_events"]))
        for r in record_rows
    ]
    return {
        "label_tol_sec": float(label_tol),
        "peak_threshold": float(peak_threshold),
        "min_sep_sec": float(min_sep),
        "scenario_id": row["scenario_id"],
        "source_train_records": int(source_train_records),
        "source_val_records": int(source_val_records),
        "n_ref_events": int(row["n_ref_events"]),
        "n_pred_events": int(row["n_pred_events"]),
        "event_count_abs_error_mean": _safe_mean(float(v) for v in count_errors),
        "event_tp": int(row["event_tp"]),
        "event_fp": int(row["event_fp"]),
        "event_fn": int(row["event_fn"]),
        "event_precision": float(row["event_precision"]),
        "event_recall": float(row["event_recall"]),
        "event_f1": float(row["event_f1"]),
        "timing_mae_sec": float(row["timing_mae_sec"]),
        "timing_rmse_sec": float(row["timing_rmse_sec"]),
        "sample_auc_mean": float(row["sample_auc_mean"]),
        "sample_f1_mean": float(row["sample_f1_mean"]),
    }


def _summary_rows(rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[float, float, float], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            float(row["label_tol_sec"]),
            float(row["peak_threshold"]),
            float(row["min_sep_sec"]),
        )
        grouped[key].append(row)

    out: List[Dict[str, Any]] = []
    for (label_tol, peak, min_sep), rr in sorted(grouped.items()):
        out.append(
            {
                "label_tol_sec": label_tol,
                "peak_threshold": peak,
                "min_sep_sec": min_sep,
                "n_scenarios": len(rr),
                "mean_event_f1": _safe_mean(float(r["event_f1"]) for r in rr),
                "mean_timing_mae_sec": _safe_mean(float(r["timing_mae_sec"]) for r in rr),
                "mean_event_precision": _safe_mean(float(r["event_precision"]) for r in rr),
                "mean_event_recall": _safe_mean(float(r["event_recall"]) for r in rr),
                "mean_count_error_per_record": _safe_mean(float(r["event_count_abs_error_mean"]) for r in rr),
                "mean_sample_auc": _safe_mean(float(r["sample_auc_mean"]) for r in rr),
                "selection_status": "",
                "selection_reason": "",
            }
        )

    finite = [
        r for r in out
        if np.isfinite(float(r["mean_event_f1"]))
        and np.isfinite(float(r["mean_timing_mae_sec"]))
    ]
    if not finite:
        return out

    # Protocol-selection rule:
    # 1. Keep candidates within a small F1 margin of the best event reliability.
    # 2. Among them, prefer lower timing MAE.
    # 3. If close in MAE, prefer lower event-count error.
    # 4. If still close, prefer conservative/simple defaults closest to 0.05/0.5/0.30.
    best_f1 = max(float(r["mean_event_f1"]) for r in finite)
    f1_margin = float(args.f1_margin)
    eligible = [r for r in finite if float(r["mean_event_f1"]) >= best_f1 - f1_margin]
    best_mae = min(float(r["mean_timing_mae_sec"]) for r in eligible)
    mae_margin = float(args.mae_margin_sec)
    close = [r for r in eligible if float(r["mean_timing_mae_sec"]) <= best_mae + mae_margin]

    def default_distance(row: Dict[str, Any]) -> float:
        return (
            abs(float(row["label_tol_sec"]) - 0.05) / 0.01
            + abs(float(row["peak_threshold"]) - 0.50) / 0.10
            + abs(float(row["min_sep_sec"]) - 0.30) / 0.05
        )

    chosen = sorted(
        close,
        key=lambda r: (
            float(r["mean_count_error_per_record"]),
            default_distance(r),
            float(r["label_tol_sec"]),
            float(r["peak_threshold"]),
            float(r["min_sep_sec"]),
        ),
    )[0]
    for row in out:
        if all(float(row[k]) == float(chosen[k]) for k in PARAM_FIELDS):
            row["selection_status"] = "recommended_by_protocol_rule"
            row["selection_reason"] = (
                f"within {f1_margin:.3f} F1 of best; within {mae_margin_sec(args):.3f}s MAE of best eligible; "
                "then lowest count error / closest simple default"
            )
    return out


def mae_margin_sec(args: argparse.Namespace) -> float:
    return float(args.mae_margin_sec)


def _write_readme(out_dir: Path, args: argparse.Namespace, summary: Sequence[Dict[str, Any]]) -> None:
    rec = [row for row in summary if row.get("selection_status")]
    lines = [
        "# FDA Event-Score Protocol Sweep",
        "",
        "This run selects F0a event-score label and fixed peak-decoder parameters using source/protocol validation only.",
        "",
        "## Guardrail",
        "",
        "- Uses only manifest `train` rows, re-split into source-train and source-validation groups.",
        "- Does not use target support or target query/test rows.",
        "- Selected parameters must be frozen before formal target-domain evaluation.",
        "",
        "## Candidates",
        "",
        f"- label tolerances: `{args.label_tol_sec}`",
        f"- peak thresholds: `{args.peak_threshold}`",
        f"- minimum separations: `{args.min_sep_sec}`",
        f"- scenario filter: `{args.scenario_filter}`",
        "",
        "## Recommendation",
        "",
    ]
    if rec:
        row = rec[0]
        lines.extend(
            [
                "| label_tol | peak_threshold | min_sep | mean F1 | mean MAE | count error / record |",
                "|---:|---:|---:|---:|---:|---:|",
                (
                    f"| {float(row['label_tol_sec']):.3f}"
                    f" | {float(row['peak_threshold']):.2f}"
                    f" | {float(row['min_sep_sec']):.2f}"
                    f" | {float(row['mean_event_f1']):.4f}"
                    f" | {float(row['mean_timing_mae_sec']):.4f}"
                    f" | {float(row['mean_count_error_per_record']):.2f} |"
                ),
            ]
        )
    else:
        lines.append("No recommendation could be produced.")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_float_list(values: Sequence[str] | None, default: Sequence[float]) -> List[float]:
    if not values:
        return [float(v) for v in default]
    out: List[float] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.append(float(part))
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep event-score label and fixed decoder parameters using source validation only.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scenario-filter", default="*_k8")
    parser.add_argument("--label-tol-sec", action="append", default=[])
    parser.add_argument("--peak-threshold", action="append", default=[])
    parser.add_argument("--min-sep-sec", action="append", default=[])
    parser.add_argument("--event", choices=["ic"], default="ic")
    parser.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    parser.add_argument("--match-tol-sec", type=float, default=0.15)
    parser.add_argument("--sample-threshold", type=float, default=0.5)
    parser.add_argument("--neg-per-pos", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=80000)
    parser.add_argument("--max-source-train-records", type=int, default=48)
    parser.add_argument("--max-source-val-records", type=int, default=24)
    parser.add_argument("--source-val-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--f1-margin", type=float, default=0.02)
    parser.add_argument("--mae-margin-sec", type=float, default=0.005)
    args = parser.parse_args()
    args.label_tol_sec = _parse_float_list(args.label_tol_sec, [0.03, 0.05, 0.07])
    args.peak_threshold = _parse_float_list(args.peak_threshold, [0.40, 0.50, 0.60])
    args.min_sep_sec = _parse_float_list(args.min_sep_sec, [0.25, 0.30, 0.35])
    return args


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_root = Path(str(args.output_dir)).expanduser().resolve()
    out_dir = out_root / _now_tag()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_dicts(manifest)
    rows = [
        row for row in rows
        if row.get("rq") == "RQ3"
        and row.get("role") == "train"
        and fnmatch.fnmatch(str(row.get("scenario_id", "")), str(args.scenario_filter))
    ]
    if not rows:
        raise ValueError("No source train rows selected")

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    split_rows: List[Dict[str, Any]] = []
    for scenario_id, rr in sorted(by_scenario.items()):
        train, val = _source_protocol_split(
            rr,
            scenario_id=scenario_id,
            seed=int(args.seed),
            val_fraction=float(args.source_val_fraction),
            max_train_records=int(args.max_source_train_records),
            max_val_records=int(args.max_source_val_records),
        )
        split_rows.append(
            {
                "scenario_id": scenario_id,
                "source_train_records": len(train),
                "source_val_records": len(val),
                "source_train_sessions": len({r["session_id"] for r in train}),
                "source_val_sessions": len({r["session_id"] for r in val}),
                "train_val_session_overlap": len({r["session_id"] for r in train} & {r["session_id"] for r in val}),
            }
        )

    rng = np.random.default_rng(int(args.seed))
    cache: Dict[Tuple[str, str], RecordData] = {}
    scenario_metric_rows: List[Dict[str, Any]] = []
    record_metric_rows: List[Dict[str, Any]] = []

    for label_tol in args.label_tol_sec:
        train_args = _clone_args(
            args,
            label_tol_sec=float(label_tol),
            peak_threshold=0.5,
            min_sep_sec=0.30,
        )
        for scenario_id, rr in sorted(by_scenario.items()):
            source_train, source_val = _source_protocol_split(
                rr,
                scenario_id=scenario_id,
                seed=int(args.seed),
                val_fraction=float(args.source_val_fraction),
                max_train_records=int(args.max_source_train_records),
                max_val_records=int(args.max_source_val_records),
            )
            print(
                f"[{_now_tag()}] label_tol={label_tol:.3f} {scenario_id}: "
                f"source_train={len(source_train)} source_val={len(source_val)}"
            )
            model = _train_source_model(source_train, train_args, rng, cache)
            for peak in args.peak_threshold:
                for min_sep in args.min_sep_sec:
                    eval_args = _clone_args(
                        train_args,
                        peak_threshold=float(peak),
                        min_sep_sec=float(min_sep),
                    )
                    rec_rows = _evaluate_rows(
                        source_val,
                        model,
                        model_variant="source_protocol_event_score",
                        eval_role="source_val",
                        args=eval_args,
                        cache=cache,
                    )
                    for row in rec_rows:
                        row.update(
                            {
                                "label_tol_sec": float(label_tol),
                                "peak_threshold": float(peak),
                                "min_sep_sec": float(min_sep),
                            }
                        )
                    record_metric_rows.extend(rec_rows)
                    scenario_metric_rows.append(
                        _scenario_rows(
                            rec_rows,
                            label_tol=float(label_tol),
                            peak_threshold=float(peak),
                            min_sep=float(min_sep),
                            source_train_records=len(source_train),
                            source_val_records=len(source_val),
                        )
                    )

    summary = _summary_rows(scenario_metric_rows, args)
    record_fields = [*PARAM_FIELDS, *RECORD_METRIC_FIELDS]
    _write_csv(out_dir / "split_check.csv", ["scenario_id", "source_train_records", "source_val_records", "source_train_sessions", "source_val_sessions", "train_val_session_overlap"], split_rows)
    _write_csv(out_dir / "record_metrics.csv", record_fields, record_metric_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SCENARIO_FIELDS, scenario_metric_rows)
    _write_csv(out_dir / "protocol_selection_summary.csv", SUMMARY_FIELDS, summary)
    _write_readme(out_dir, args, summary)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_dir))


if __name__ == "__main__":
    main()
