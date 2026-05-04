#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import json
import math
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

from run_fda_event_score_protocol_sweep import DEFAULT_MANIFEST  # noqa: E402
from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    SCENARIO_METRIC_FIELDS,
    ModelState,
    RecordData,
    _adapt_model,
    _aggregate_scenario_metrics,
    _evaluate_rows,
    _load_record,
    _match_events,
    _pick_events,
    _precision_recall_f1,
    _predict_record,
    _read_csv_dicts,
    _safe_mean,
    _train_source_model,
    _write_csv,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "event_score_init_ablation"

INIT_FIELDS = [
    "scenario_id",
    "model_variant",
    "label_tol_sec",
    "peak_threshold",
    "min_sep_sec",
    "support_p05_delta_ic_sec",
    "support_median_delta_ic_sec",
    "support_n_ic_intervals",
    "threshold_source",
    "support_calib_event_precision",
    "support_calib_event_recall",
    "support_calib_event_f1",
    "support_calib_count_error",
    "support_calib_mae_sec",
]

SUMMARY_FIELDS = [
    "model_variant",
    "n_scenarios",
    "n_records",
    "total_ref_events",
    "total_pred_events",
    "total_tp",
    "total_fp",
    "total_fn",
    "micro_event_precision",
    "micro_event_recall",
    "micro_event_f1",
    "mean_scenario_event_f1",
    "mean_timing_mae_sec",
    "mean_count_error_per_record",
    "mean_label_tol_sec",
    "mean_peak_threshold",
    "mean_min_sep_sec",
]

FACTOR_FIELDS = [
    "factor",
    "level",
    "model_variant",
    "n_records",
    "n_ref_events",
    "n_pred_events",
    "event_tp",
    "event_fp",
    "event_fn",
    "event_precision",
    "event_recall",
    "event_f1",
    "timing_mae_sec",
    "count_error_per_record",
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    out = copy.copy(args)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def _finite_mean(values: Iterable[float]) -> float:
    return _safe_mean(float(v) for v in values)


def _clip(x: float, low: float, high: float) -> float:
    return float(min(max(float(x), float(low)), float(high)))


def _support_interval_stats(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    diffs: List[float] = []
    for row in rows:
        rec = _load_record(row, event, cache)
        times = np.sort(np.asarray(rec.event_times, dtype=float))
        dd = np.diff(times)
        dd = dd[np.isfinite(dd) & (dd > 0.0)]
        diffs.extend(float(v) for v in dd)
    if not diffs:
        return {
            "support_p05_delta_ic_sec": float("nan"),
            "support_median_delta_ic_sec": float("nan"),
            "support_n_ic_intervals": 0,
        }
    arr = np.asarray(diffs, dtype=float)
    return {
        "support_p05_delta_ic_sec": float(np.percentile(arr, 5.0)),
        "support_median_delta_ic_sec": float(np.median(arr)),
        "support_n_ic_intervals": int(arr.size),
    }


def _initialized_params(
    support_rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    stats = _support_interval_stats(support_rows, event=str(args.event), cache=cache)
    p05 = float(stats["support_p05_delta_ic_sec"])
    if np.isfinite(p05) and p05 > 0:
        label_tol = _clip(
            float(args.init_label_interval_ratio) * p05,
            float(args.init_label_min_sec),
            float(args.init_label_max_sec),
        )
        min_sep = _clip(
            float(args.init_min_sep_ratio) * p05,
            float(args.init_min_sep_min_sec),
            float(args.init_min_sep_max_sec),
        )
    else:
        label_tol = float(args.fixed_label_tol_sec)
        min_sep = float(args.fixed_min_sep_sec)

    return {
        "label_tol_sec": float(label_tol),
        "min_sep_sec": float(min_sep),
        **stats,
    }


def _local_peak_scores(p: np.ndarray) -> np.ndarray:
    if p.size < 3:
        return np.array([], dtype=float)
    idx = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    return np.asarray(p[idx], dtype=float)


def _threshold_candidates(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> np.ndarray:
    scores: List[float] = []
    for row in rows:
        _rec, _y, p = _predict_record(row, model, args, cache)
        scores.extend(float(v) for v in _local_peak_scores(p) if np.isfinite(float(v)))
    if not scores:
        return np.asarray([float(args.fixed_peak_threshold)], dtype=float)
    arr = np.unique(np.asarray(scores, dtype=float))
    if arr.size > int(args.max_threshold_candidates):
        qs = np.linspace(0.0, 1.0, int(args.max_threshold_candidates))
        arr = np.unique(np.quantile(arr, qs))
    arr = np.unique(np.concatenate([arr, np.asarray([float(args.fixed_peak_threshold), 0.5], dtype=float)]))
    return arr[(arr >= 0.0) & (arr <= 1.0)]


def _score_threshold_on_support(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    threshold: float,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, float]:
    tp = fp = fn = 0
    count_errors: List[float] = []
    maes: List[float] = []
    for row in rows:
        rec, _y, p = _predict_record(row, model, args, cache)
        pred_idx = _pick_events(rec.t, p, rec.sampling_rate_hz, float(args.min_sep_sec), float(threshold))
        pred_times = rec.t[pred_idx]
        errors, rec_fp, rec_fn = _match_events(pred_times, rec.event_times, float(args.match_tol_sec))
        tp += int(errors.size)
        fp += int(rec_fp)
        fn += int(rec_fn)
        count_errors.append(float(abs(int(len(pred_times)) - int(len(rec.event_times)))))
        if errors.size:
            maes.append(float(np.mean(errors)))
    precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "count_error": _finite_mean(count_errors),
        "mae_sec": _finite_mean(maes),
    }


def _calibrate_peak_threshold(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
    strategy: str,
) -> Dict[str, Any]:
    candidates = _threshold_candidates(rows, model, args=args, cache=cache)
    scored: List[Dict[str, Any]] = []
    for thr in candidates:
        score = _score_threshold_on_support(rows, model, threshold=float(thr), args=args, cache=cache)
        row = {
            "peak_threshold": float(thr),
            "threshold_source": f"support_{strategy}",
            "support_calib_event_precision": float(score["event_precision"]),
            "support_calib_event_recall": float(score["event_recall"]),
            "support_calib_event_f1": float(score["event_f1"]),
            "support_calib_count_error": float(score["count_error"]),
            "support_calib_mae_sec": float(score["mae_sec"]),
        }
        scored.append(row)
    best: Dict[str, Any] | None = None
    if strategy == "event_f1":
        def key(row: Dict[str, Any]) -> Tuple[float, float, float, float]:
            return (
                float(row["support_calib_event_f1"]),
                -float(row["support_calib_count_error"]) if np.isfinite(float(row["support_calib_count_error"])) else -1e9,
                -float(row["support_calib_mae_sec"]) if np.isfinite(float(row["support_calib_mae_sec"])) else -1e9,
                -abs(float(row["peak_threshold"]) - float(args.fixed_peak_threshold)),
            )
        best = max(scored, key=key) if scored else None
    elif strategy == "recall_guarded":
        eligible = [
            row for row in scored
            if float(row["support_calib_event_recall"]) >= float(args.threshold_min_support_recall)
        ]
        if not eligible:
            eligible = scored

        def key(row: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
            # First keep enough recall, then reduce count error. This avoids the
            # overly conservative threshold picked by pure support-F1 tuning.
            return (
                -float(row["support_calib_count_error"]) if np.isfinite(float(row["support_calib_count_error"])) else -1e9,
                float(row["support_calib_event_precision"]),
                float(row["support_calib_event_f1"]),
                -float(row["support_calib_mae_sec"]) if np.isfinite(float(row["support_calib_mae_sec"])) else -1e9,
                -abs(float(row["peak_threshold"]) - float(args.fixed_peak_threshold)),
            )
        best = max(eligible, key=key) if eligible else None
    else:
        raise ValueError(f"Unsupported threshold calibration strategy: {strategy}")
    if best is None:
        return {
            "peak_threshold": float(args.fixed_peak_threshold),
            "threshold_source": "fallback_fixed",
            "support_calib_event_precision": float("nan"),
            "support_calib_event_recall": float("nan"),
            "support_calib_event_f1": float("nan"),
            "support_calib_count_error": float("nan"),
            "support_calib_mae_sec": float("nan"),
        }
    return best


def _fixed_threshold_info(args: argparse.Namespace, *, source: str) -> Dict[str, Any]:
    return {
        "peak_threshold": float(args.fixed_peak_threshold),
        "threshold_source": source,
        "support_calib_event_precision": float("nan"),
        "support_calib_event_recall": float("nan"),
        "support_calib_event_f1": float("nan"),
        "support_calib_count_error": float("nan"),
        "support_calib_mae_sec": float("nan"),
    }


def _variant_specs() -> List[Dict[str, Any]]:
    return [
        {
            "model_variant": "fixed_all",
            "init_label": False,
            "init_min_sep": False,
            "threshold_strategy": "fixed",
        },
        {
            "model_variant": "init_label_only",
            "init_label": True,
            "init_min_sep": False,
            "threshold_strategy": "fixed",
        },
        {
            "model_variant": "init_min_sep_only",
            "init_label": False,
            "init_min_sep": True,
            "threshold_strategy": "fixed",
        },
        {
            "model_variant": "init_label_min_sep_only",
            "init_label": True,
            "init_min_sep": True,
            "threshold_strategy": "fixed",
        },
        {
            "model_variant": "init_threshold_f1_only",
            "init_label": False,
            "init_min_sep": False,
            "threshold_strategy": "event_f1",
        },
        {
            "model_variant": "init_threshold_recall_guard_only",
            "init_label": False,
            "init_min_sep": False,
            "threshold_strategy": "recall_guarded",
        },
        {
            "model_variant": "init_min_sep_threshold_f1",
            "init_label": False,
            "init_min_sep": True,
            "threshold_strategy": "event_f1",
        },
        {
            "model_variant": "init_min_sep_threshold_recall_guard",
            "init_label": False,
            "init_min_sep": True,
            "threshold_strategy": "recall_guarded",
        },
        {
            "model_variant": "init_all_f1",
            "init_label": True,
            "init_min_sep": True,
            "threshold_strategy": "event_f1",
        },
        {
            "model_variant": "init_all_recall_guard",
            "init_label": True,
            "init_min_sep": True,
            "threshold_strategy": "recall_guarded",
        },
    ]


def _annotate_record_rows(rows: Sequence[Dict[str, Any]], init: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item.update({k: init.get(k, "") for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}})
        out.append(item)
    return out


def _scenario_param_row(scenario_row: Dict[str, Any], init: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(scenario_row)
    out.update({k: init.get(k, "") for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}})
    return out


def _summary_by_variant(scenario_rows: Sequence[Dict[str, Any]], record_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rec_by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        by_variant[str(row["model_variant"])].append(row)
    for row in record_rows:
        rec_by_variant[str(row["model_variant"])].append(row)

    out: List[Dict[str, Any]] = []
    for variant in sorted(by_variant):
        scen = by_variant[variant]
        recs = rec_by_variant.get(variant, [])
        tp = int(sum(int(r["event_tp"]) for r in recs))
        fp = int(sum(int(r["event_fp"]) for r in recs))
        fn = int(sum(int(r["event_fn"]) for r in recs))
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        count_errors = [abs(int(r["n_pred_events"]) - int(r["n_ref_events"])) for r in recs]
        out.append(
            {
                "model_variant": variant,
                "n_scenarios": int(len(scen)),
                "n_records": int(len(recs)),
                "total_ref_events": int(sum(int(r["n_ref_events"]) for r in recs)),
                "total_pred_events": int(sum(int(r["n_pred_events"]) for r in recs)),
                "total_tp": tp,
                "total_fp": fp,
                "total_fn": fn,
                "micro_event_precision": float(precision),
                "micro_event_recall": float(recall),
                "micro_event_f1": float(f1),
                "mean_scenario_event_f1": _finite_mean(float(r["event_f1"]) for r in scen),
                "mean_timing_mae_sec": _finite_mean(float(r["timing_mae_sec"]) for r in scen),
                "mean_count_error_per_record": _finite_mean(float(v) for v in count_errors),
                "mean_label_tol_sec": _finite_mean(float(r["label_tol_sec"]) for r in scen),
                "mean_peak_threshold": _finite_mean(float(r["peak_threshold"]) for r in scen),
                "mean_min_sep_sec": _finite_mean(float(r["min_sep_sec"]) for r in scen),
            }
        )
    return out


def _record_factor_rows(record_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = list(record_rows)
    cadences = np.asarray(
        [float(r["cadence_ref_spm"]) for r in rows if np.isfinite(float(r["cadence_ref_spm"]))],
        dtype=float,
    )
    if cadences.size >= 3:
        q1, q2 = np.quantile(cadences, [1.0 / 3.0, 2.0 / 3.0])
    else:
        q1 = q2 = float("nan")

    tagged: List[Tuple[str, str, Dict[str, Any]]] = []
    for row in rows:
        tagged.append(("placement", str(row.get("placement", "")), row))
        tagged.append(("task", str(row.get("task", "")), row))
        cadence = float(row["cadence_ref_spm"])
        if np.isfinite(cadence) and np.isfinite(q1) and np.isfinite(q2):
            if cadence <= q1:
                speed = "slow"
            elif cadence <= q2:
                speed = "middle"
            else:
                speed = "fast"
            tagged.append(("speed_bin", speed, row))

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for factor, level, row in tagged:
        grouped[(factor, level, str(row["model_variant"]))].append(row)

    out: List[Dict[str, Any]] = []
    for (factor, level, variant), rr in sorted(grouped.items()):
        tp = int(sum(int(r["event_tp"]) for r in rr))
        fp = int(sum(int(r["event_fp"]) for r in rr))
        fn = int(sum(int(r["event_fn"]) for r in rr))
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        count_errors = [abs(int(r["n_pred_events"]) - int(r["n_ref_events"])) for r in rr]
        out.append(
            {
                "factor": factor,
                "level": level,
                "model_variant": variant,
                "n_records": int(len(rr)),
                "n_ref_events": int(sum(int(r["n_ref_events"]) for r in rr)),
                "n_pred_events": int(sum(int(r["n_pred_events"]) for r in rr)),
                "event_tp": tp,
                "event_fp": fp,
                "event_fn": fn,
                "event_precision": float(precision),
                "event_recall": float(recall),
                "event_f1": float(f1),
                "timing_mae_sec": _finite_mean(float(r["timing_mae_sec"]) for r in rr),
                "count_error_per_record": _finite_mean(float(v) for v in count_errors),
            }
        )
    return out


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    summary_rows: Sequence[Dict[str, Any]],
    factor_rows: Sequence[Dict[str, Any]],
) -> None:
    lines = [
        "# FDA Event-Score Initialization Strategy Ablation",
        "",
        "This experiment isolates which event-score parameters should be initialized from target support IC labels.",
        "",
        "## Fairness Rule",
        "",
        "- Both variants use the same source train, target support, and target query rows.",
        "- Support IC labels are true IC labels in this run, as a supervised support test of the initialization mechanism.",
        "- Query IC labels are used only for evaluation.",
        "- No query/test record is used to choose `label_tol_sec`, `peak_threshold`, or `min_sep_sec`.",
        "",
        "## Compared Variants",
        "",
        (
            f"- fixed constants: label_tol={float(args.fixed_label_tol_sec):.3f}, "
            f"peak_threshold={float(args.fixed_peak_threshold):.3f}, "
            f"min_sep={float(args.fixed_min_sep_sec):.3f}."
        ),
        (
            "- support initialization rules: "
            "`label_tol_sec = clip(label_ratio * P05(delta IC_support), label_min, label_max)`; "
            "`min_sep_sec = clip(min_sep_ratio * P05(delta IC_support), min_sep_min, min_sep_max)`; "
            "`peak_threshold` is either support-F1 calibrated or recall-guarded calibrated."
        ),
        f"- recall guard: support recall must be at least `{float(args.threshold_min_support_recall):.2f}` when possible.",
        "",
        "## Overall Result",
        "",
        "| variant | scenarios | records | event F1 | MAE sec | count error / record | mean label_tol | mean peak | mean min_sep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['model_variant']}"
            f" | {int(row['n_scenarios'])}"
            f" | {int(row['n_records'])}"
            f" | {float(row['micro_event_f1']):.4f}"
            f" | {float(row['mean_timing_mae_sec']):.4f}"
            f" | {float(row['mean_count_error_per_record']):.2f}"
            f" | {float(row['mean_label_tol_sec']):.4f}"
            f" | {float(row['mean_peak_threshold']):.4f}"
            f" | {float(row['mean_min_sep_sec']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Factor Check",
            "",
            "| factor | level | variant | records | event F1 | MAE sec | count error / record |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in factor_rows:
        if str(row["factor"]) not in {"placement", "speed_bin"}:
            continue
        lines.append(
            f"| {row['factor']} | {row['level']} | {row['model_variant']}"
            f" | {int(row['n_records'])}"
            f" | {float(row['event_f1']):.4f}"
            f" | {float(row['timing_mae_sec']):.4f}"
            f" | {float(row['count_error_per_record']):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Command",
            "",
            "```bash",
            " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
            "```",
            "",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare fixed C-route event-score parameters against support-initialized parameters.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario-filter", default="rq3_*")
    p.add_argument("--event", choices=["ic"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--fixed-label-tol-sec", type=float, default=0.05)
    p.add_argument("--fixed-peak-threshold", type=float, default=0.57)
    p.add_argument("--fixed-min-sep-sec", type=float, default=0.34)
    p.add_argument("--init-label-interval-ratio", type=float, default=0.10)
    p.add_argument("--init-label-min-sec", type=float, default=0.03)
    p.add_argument("--init-label-max-sec", type=float, default=0.08)
    p.add_argument("--init-min-sep-ratio", type=float, default=0.80)
    p.add_argument("--init-min-sep-min-sec", type=float, default=0.30)
    p.add_argument("--init-min-sep-max-sec", type=float, default=0.50)
    p.add_argument("--max-threshold-candidates", type=int, default=160)
    p.add_argument("--threshold-min-support-recall", type=float, default=0.90)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=80000)
    p.add_argument("--max-support-samples", type=int, default=50000)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--adapt-epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--adapt-lr", type=float, default=0.04)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_root = Path(str(args.output_dir)).expanduser().resolve()
    out_dir = out_root / _now_tag()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        row for row in _read_csv_dicts(manifest)
        if row.get("rq") == "RQ3"
        and fnmatch.fnmatch(str(row.get("scenario_id", "")), str(args.scenario_filter))
    ]
    if not rows:
        raise ValueError("No RQ3 rows selected")

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    rng = np.random.default_rng(int(args.seed))
    cache: Dict[Tuple[str, str], RecordData] = {}
    record_rows: List[Dict[str, Any]] = []
    scenario_rows: List[Dict[str, Any]] = []
    init_rows: List[Dict[str, Any]] = []

    source_args = _copy_args(
        args,
        label_tol_sec=float(args.fixed_label_tol_sec),
        peak_threshold=float(args.fixed_peak_threshold),
        min_sep_sec=float(args.fixed_min_sep_sec),
    )

    for scenario_id in sorted(by_scenario):
        roles: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in by_scenario[scenario_id]:
            roles[row["role"]].append(row)
        if not roles.get("train") or not roles.get("support") or not roles.get("query"):
            raise ValueError(f"{scenario_id} must have train/support/query rows")

        print(
            f"[{_now_tag()}] {scenario_id}: "
            f"train={len(roles['train'])} support={len(roles['support'])} query={len(roles['query'])}"
        )
        source_model = _train_source_model(roles["train"], source_args, rng, cache)

        init_params = _initialized_params(roles["support"], args=args, cache=cache)
        adapted_cache: Dict[float, ModelState] = {}
        for spec in _variant_specs():
            label_tol = float(init_params["label_tol_sec"]) if spec["init_label"] else float(args.fixed_label_tol_sec)
            min_sep = float(init_params["min_sep_sec"]) if spec["init_min_sep"] else float(args.fixed_min_sep_sec)
            variant_args = _copy_args(
                source_args,
                label_tol_sec=label_tol,
                min_sep_sec=min_sep,
                peak_threshold=float(args.fixed_peak_threshold),
            )
            if label_tol not in adapted_cache:
                adapted_cache[label_tol] = _adapt_model(source_model, roles["support"], variant_args, rng, cache)
            adapted_model = adapted_cache[label_tol]

            threshold_strategy = str(spec["threshold_strategy"])
            if threshold_strategy == "fixed":
                threshold_info = _fixed_threshold_info(args, source="fixed")
            else:
                threshold_info = _calibrate_peak_threshold(
                    roles["support"],
                    adapted_model,
                    args=variant_args,
                    cache=cache,
                    strategy=threshold_strategy,
                )

            init_full = {
                "scenario_id": scenario_id,
                "model_variant": str(spec["model_variant"]),
                "label_tol_sec": label_tol,
                "min_sep_sec": min_sep,
                "support_p05_delta_ic_sec": init_params["support_p05_delta_ic_sec"],
                "support_median_delta_ic_sec": init_params["support_median_delta_ic_sec"],
                "support_n_ic_intervals": init_params["support_n_ic_intervals"],
                **threshold_info,
            }
            eval_args = _copy_args(variant_args, peak_threshold=float(init_full["peak_threshold"]))
            recs = _evaluate_rows(
                roles["query"],
                adapted_model,
                model_variant=str(spec["model_variant"]),
                eval_role="query",
                args=eval_args,
                cache=cache,
            )
            recs = _annotate_record_rows(recs, init_full)
            scen = _aggregate_scenario_metrics(recs)
            record_rows.extend(recs)
            scenario_rows.extend(_scenario_param_row(r, init_full) for r in scen)
            init_rows.append(init_full)

        print(
            f"[{_now_tag()}] {scenario_id}: support P05={float(init_params['support_p05_delta_ic_sec']):.4f} "
            f"init_label={float(init_params['label_tol_sec']):.4f} init_min_sep={float(init_params['min_sep_sec']):.4f}"
        )

    summary_rows = _summary_by_variant(scenario_rows, record_rows)
    factor_rows = _record_factor_rows(record_rows)

    record_fields = [k for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}] + RECORD_METRIC_FIELDS
    scenario_fields = [k for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}] + SCENARIO_METRIC_FIELDS
    _write_csv(out_dir / "init_params_by_scenario.csv", INIT_FIELDS, init_rows)
    _write_csv(out_dir / "record_metrics.csv", record_fields, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", scenario_fields, scenario_rows)
    _write_csv(out_dir / "overall_summary.csv", SUMMARY_FIELDS, summary_rows)
    _write_csv(out_dir / "factor_summary.csv", FACTOR_FIELDS, factor_rows)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(out_dir, args, summary_rows, factor_rows)
    print(str(out_dir))


if __name__ == "__main__":
    main()
