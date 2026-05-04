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
from typing import Any, Dict, List, Sequence, Tuple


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

from run_fda_event_score_protocol_sweep import (  # noqa: E402
    DEFAULT_MANIFEST,
    PARAM_FIELDS,
    SCENARIO_FIELDS,
    _clone_args,
    _now_tag,
    _scenario_rows,
    _source_protocol_split,
)
from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    RecordData,
    _evaluate_rows,
    _load_record,
    _read_csv_dicts,
    _safe_mean,
    _train_source_model,
    _write_csv,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "event_score_protocol_bo"

TRACE_FIELDS = [
    "iteration",
    "phase",
    *PARAM_FIELDS,
    "objective",
    "mean_event_f1",
    "mean_timing_mae_sec",
    "mean_event_precision",
    "mean_event_recall",
    "mean_count_error_per_record",
    "mean_sample_auc",
    "is_best_so_far",
]

SPLIT_FIELDS = [
    "scenario_id",
    "source_train_records",
    "source_val_records",
    "source_train_sessions",
    "source_val_sessions",
    "train_val_session_overlap",
]


def _copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    out = copy.copy(args)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def _parse_bounds(text: str, *, name: str) -> Tuple[float, float]:
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"{name} must be 'low,high'")
    low, high = float(parts[0]), float(parts[1])
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise ValueError(f"{name} must have finite low < high")
    return low, high


def _min_sep_bounds_from_reference_events(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    lower: float,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[Tuple[float, float], Dict[str, Any]]:
    deltas: List[float] = []
    n_records_with_deltas = 0
    for row in rows:
        rec = _load_record(row, event, cache)
        times = np.sort(np.asarray(rec.event_times, dtype=float))
        diffs = np.diff(times)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            n_records_with_deltas += 1
            deltas.extend(float(v) for v in diffs)

    if not deltas:
        raise ValueError("Cannot compute P05(delta r): no reference-event intervals were found.")

    p05 = float(np.percentile(np.asarray(deltas, dtype=float), 5.0))
    upper = min(0.50, 0.8 * p05)
    if not np.isfinite(upper) or upper <= float(lower):
        raise ValueError(
            f"Invalid auto min_sep bounds: lower={float(lower):.4f}, "
            f"P05(delta r)={p05:.4f}, upper=min(0.50,0.8*p05)={upper:.4f}"
        )

    return (
        (float(lower), float(upper)),
        {
            "rule": "min_sep_sec in [lower, min(0.50, 0.8 * P05(delta_r))]",
            "lower_sec": float(lower),
            "p05_delta_r_sec": p05,
            "upper_sec": upper,
            "n_intervals": len(deltas),
            "n_records_with_intervals": n_records_with_deltas,
        },
    )


def _scale_x(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return (x - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def _unscale_x(z: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return bounds[:, 0] + z * (bounds[:, 1] - bounds[:, 0])


def _latin_hypercube(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, dim), dtype=float)
    for d in range(dim):
        perm = rng.permutation(n)
        out[:, d] = (perm + rng.random(n)) / float(n)
    return out


def _rbf_kernel(a: np.ndarray, b: np.ndarray, length_scale: float) -> np.ndarray:
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    dist2 = np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)
    return np.exp(-0.5 * dist2 / max(float(length_scale) ** 2, 1e-9))


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _propose_next(
    xs: np.ndarray,
    ys: np.ndarray,
    bounds: np.ndarray,
    rng: np.random.Generator,
    *,
    length_scale: float,
    noise: float,
    candidate_pool: int,
    xi: float,
) -> np.ndarray:
    dim = xs.shape[1]
    pool = rng.random((int(candidate_pool), dim))
    xz = _scale_x(xs, bounds)
    y_mean = float(np.mean(ys))
    y_std = float(np.std(ys))
    if y_std < 1e-9 or len(ys) < 3:
        return _unscale_x(pool[0], bounds)

    y_norm = (ys - y_mean) / y_std
    k_xx = _rbf_kernel(xz, xz, length_scale=float(length_scale))
    k_xx = k_xx + (float(noise) + 1e-8) * np.eye(k_xx.shape[0])
    k_px = _rbf_kernel(pool, xz, length_scale=float(length_scale))
    k_pp_diag = np.ones(pool.shape[0], dtype=float)

    try:
        chol = np.linalg.cholesky(k_xx)
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_norm))
        mu = k_px @ alpha
        v = np.linalg.solve(chol, k_px.T)
        var = np.maximum(k_pp_diag - np.sum(v * v, axis=0), 1e-12)
    except np.linalg.LinAlgError:
        k_inv = np.linalg.pinv(k_xx)
        mu = k_px @ k_inv @ y_norm
        var = np.maximum(k_pp_diag - np.sum((k_px @ k_inv) * k_px, axis=1), 1e-12)

    sigma = np.sqrt(var)
    best = float(np.max(y_norm))
    improvement = mu - best - float(xi)
    z = improvement / sigma
    ei = improvement * _normal_cdf(z) + sigma * _normal_pdf(z)
    next_z = pool[int(np.argmax(ei))]
    return _unscale_x(next_z, bounds)


def _objective(row: Dict[str, Any], args: argparse.Namespace) -> float:
    return (
        float(row["mean_event_f1"])
        - float(args.mae_weight) * float(row["mean_timing_mae_sec"])
        - float(args.count_error_weight) * float(row["mean_count_error_per_record"])
        - float(args.recall_shortfall_weight) * max(0.0, float(args.min_recall_target) - float(row["mean_event_recall"]))
    )


def _aggregate_candidate(
    scenario_rows: Sequence[Dict[str, Any]],
    *,
    label_tol: float,
    peak_threshold: float,
    min_sep: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    row = {
        "label_tol_sec": float(label_tol),
        "peak_threshold": float(peak_threshold),
        "min_sep_sec": float(min_sep),
        "n_scenarios": len(scenario_rows),
        "mean_event_f1": _safe_mean(float(r["event_f1"]) for r in scenario_rows),
        "mean_timing_mae_sec": _safe_mean(float(r["timing_mae_sec"]) for r in scenario_rows),
        "mean_event_precision": _safe_mean(float(r["event_precision"]) for r in scenario_rows),
        "mean_event_recall": _safe_mean(float(r["event_recall"]) for r in scenario_rows),
        "mean_count_error_per_record": _safe_mean(float(r["event_count_abs_error_mean"]) for r in scenario_rows),
        "mean_sample_auc": _safe_mean(float(r["sample_auc_mean"]) for r in scenario_rows),
    }
    row["objective"] = _objective(row, args)
    return row


def _write_readme(out_dir: Path, args: argparse.Namespace, best: Dict[str, Any], n_evals: int) -> None:
    bounds_meta = getattr(args, "bounds_metadata", {})
    min_sep_meta = bounds_meta.get("min_sep_sec", {}) if isinstance(bounds_meta, dict) else {}
    lines = [
        "# FDA Event-Score Protocol Bayesian Optimization",
        "",
        "This run selects F0a event-score label and fixed peak-decoder parameters using source/protocol validation only.",
        "",
        "## Method",
        "",
        "- Optimizer: Gaussian-process Bayesian optimization with expected improvement.",
        "- Search space is continuous, not a manual candidate grid.",
        "- Uses only manifest `train` rows, re-split into source-train and source-validation groups.",
        "- Does not use target support or target query/test rows.",
        "- Selected parameters must be frozen before formal target-domain evaluation.",
        "",
        "## Continuous Search Bounds",
        "",
        f"- label_tol_sec: `{args.label_tol_bounds}`",
        f"- peak_threshold: `{args.peak_bounds}`",
        f"- min_sep_sec: `{args.resolved_min_sep_bounds}`",
    ]
    if min_sep_meta:
        lines.extend(
            [
                (
                    "- min_sep upper rule: `min(0.50, 0.8 * P05(delta_r))`; "
                    f"P05(delta_r) = `{float(min_sep_meta['p05_delta_r_sec']):.4f}` sec"
                ),
                f"- reference intervals used for P05(delta_r): `{int(min_sep_meta['n_intervals'])}`",
            ]
        )
    lines.extend(
        [
        "",
        "## Objective",
        "",
        (
            "`objective = macro_F1"
            f" - {float(args.mae_weight):.3f} * timing_MAE"
            f" - {float(args.count_error_weight):.3f} * count_error"
            f" - {float(args.recall_shortfall_weight):.3f} * recall_shortfall`"
        ),
        "",
        "## Recommendation",
        "",
        "| label_tol | peak_threshold | min_sep | objective | mean F1 | mean MAE | precision | recall | count error / record |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {float(best['label_tol_sec']):.4f}"
            f" | {float(best['peak_threshold']):.4f}"
            f" | {float(best['min_sep_sec']):.4f}"
            f" | {float(best['objective']):.4f}"
            f" | {float(best['mean_event_f1']):.4f}"
            f" | {float(best['mean_timing_mae_sec']):.4f}"
            f" | {float(best['mean_event_precision']):.4f}"
            f" | {float(best['mean_event_recall']):.4f}"
            f" | {float(best['mean_count_error_per_record']):.2f} |"
        ),
        "",
        f"- total optimizer evaluations: `{n_evals}`",
        "",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Source-only continuous Bayesian optimization for C-route event-score label and fixed decoder parameters."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scenario-filter", default="*_k8")
    parser.add_argument("--label-tol-bounds", default="0.02,0.10")
    parser.add_argument("--peak-bounds", default="0.20,0.80")
    parser.add_argument("--min-sep-bounds", default="auto-p05")
    parser.add_argument("--min-sep-lower-sec", type=float, default=0.20)
    parser.add_argument("--init-points", type=int, default=8)
    parser.add_argument("--bo-iterations", type=int, default=12)
    parser.add_argument("--candidate-pool", type=int, default=256)
    parser.add_argument("--gp-length-scale", type=float, default=0.35)
    parser.add_argument("--gp-noise", type=float, default=1e-4)
    parser.add_argument("--ei-xi", type=float, default=0.01)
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
    parser.add_argument("--mae-weight", type=float, default=1.0)
    parser.add_argument("--count-error-weight", type=float, default=0.002)
    parser.add_argument("--recall-shortfall-weight", type=float, default=0.25)
    parser.add_argument("--min-recall-target", type=float, default=0.90)
    return parser.parse_args()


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

    data_cache: Dict[Tuple[str, str], RecordData] = {}
    label_bounds = _parse_bounds(str(args.label_tol_bounds), name="label_tol_bounds")
    peak_bounds = _parse_bounds(str(args.peak_bounds), name="peak_bounds")
    min_sep_text = str(args.min_sep_bounds).strip().lower()
    if min_sep_text in {"auto", "auto-p05", "p05"}:
        min_sep_bounds, min_sep_metadata = _min_sep_bounds_from_reference_events(
            rows,
            event=str(args.event),
            lower=float(args.min_sep_lower_sec),
            cache=data_cache,
        )
    else:
        min_sep_bounds = _parse_bounds(str(args.min_sep_bounds), name="min_sep_bounds")
        min_sep_metadata = {
            "rule": "manual_bounds",
            "lower_sec": float(min_sep_bounds[0]),
            "upper_sec": float(min_sep_bounds[1]),
        }
    args.resolved_min_sep_bounds = f"{float(min_sep_bounds[0]):.6f},{float(min_sep_bounds[1]):.6f}"
    args.bounds_metadata = {
        "label_tol_sec": {"lower_sec": float(label_bounds[0]), "upper_sec": float(label_bounds[1])},
        "peak_threshold": {"lower": float(peak_bounds[0]), "upper": float(peak_bounds[1])},
        "min_sep_sec": min_sep_metadata,
    }
    bounds = np.asarray([label_bounds, peak_bounds, min_sep_bounds], dtype=float)

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    split_rows: List[Dict[str, Any]] = []
    split_cache: Dict[str, Tuple[List[Dict[str, str]], List[Dict[str, str]]]] = {}
    for scenario_id, rr in sorted(by_scenario.items()):
        train, val = _source_protocol_split(
            rr,
            scenario_id=scenario_id,
            seed=int(args.seed),
            val_fraction=float(args.source_val_fraction),
            max_train_records=int(args.max_source_train_records),
            max_val_records=int(args.max_source_val_records),
        )
        split_cache[scenario_id] = (train, val)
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
    init = _latin_hypercube(int(args.init_points), 3, rng)
    pending: List[Tuple[str, np.ndarray]] = [("init", _unscale_x(z, bounds)) for z in init]

    xs: List[np.ndarray] = []
    ys: List[float] = []
    trace_rows: List[Dict[str, Any]] = []
    scenario_metric_rows: List[Dict[str, Any]] = []
    record_metric_rows: List[Dict[str, Any]] = []
    total_evals = int(args.init_points) + int(args.bo_iterations)
    for iteration in range(total_evals):
        if pending:
            phase, x = pending.pop(0)
        else:
            phase = "bayes_opt"
            x = _propose_next(
                np.vstack(xs),
                np.asarray(ys, dtype=float),
                bounds,
                rng,
                length_scale=float(args.gp_length_scale),
                noise=float(args.gp_noise),
                candidate_pool=int(args.candidate_pool),
                xi=float(args.ei_xi),
            )

        label_tol, peak_threshold, min_sep = [float(v) for v in x]
        train_args = _copy_args(
            args,
            label_tol_sec=label_tol,
            peak_threshold=peak_threshold,
            min_sep_sec=min_sep,
        )
        print(
            f"[{_now_tag()}] iter={iteration:02d} {phase} "
            f"label_tol={label_tol:.4f} peak={peak_threshold:.4f} min_sep={min_sep:.4f}"
        )

        candidate_scenario_rows: List[Dict[str, Any]] = []
        for scenario_id in sorted(split_cache):
            source_train, source_val = split_cache[scenario_id]
            model = _train_source_model(source_train, train_args, rng, data_cache)
            rec_rows = _evaluate_rows(
                source_val,
                model,
                model_variant="source_protocol_event_score_bo",
                eval_role="source_val",
                args=train_args,
                cache=data_cache,
            )
            for row in rec_rows:
                row.update(
                    {
                        "iteration": iteration,
                        "label_tol_sec": label_tol,
                        "peak_threshold": peak_threshold,
                        "min_sep_sec": min_sep,
                    }
                )
            record_metric_rows.extend(rec_rows)
            scenario_row = _scenario_rows(
                rec_rows,
                label_tol=label_tol,
                peak_threshold=peak_threshold,
                min_sep=min_sep,
                source_train_records=len(source_train),
                source_val_records=len(source_val),
            )
            scenario_row["iteration"] = iteration
            candidate_scenario_rows.append(scenario_row)
            scenario_metric_rows.append(scenario_row)

        agg = _aggregate_candidate(
            candidate_scenario_rows,
            label_tol=label_tol,
            peak_threshold=peak_threshold,
            min_sep=min_sep,
            args=args,
        )
        xs.append(np.asarray([label_tol, peak_threshold, min_sep], dtype=float))
        ys.append(float(agg["objective"]))
        best_so_far = float(agg["objective"]) >= max(ys)
        trace_rows.append(
            {
                "iteration": iteration,
                "phase": phase,
                **{k: agg[k] for k in PARAM_FIELDS},
                "objective": float(agg["objective"]),
                "mean_event_f1": float(agg["mean_event_f1"]),
                "mean_timing_mae_sec": float(agg["mean_timing_mae_sec"]),
                "mean_event_precision": float(agg["mean_event_precision"]),
                "mean_event_recall": float(agg["mean_event_recall"]),
                "mean_count_error_per_record": float(agg["mean_count_error_per_record"]),
                "mean_sample_auc": float(agg["mean_sample_auc"]),
                "is_best_so_far": int(best_so_far),
            }
        )
        print(
            f"[{_now_tag()}] iter={iteration:02d} objective={float(agg['objective']):.4f} "
            f"F1={float(agg['mean_event_f1']):.4f} MAE={float(agg['mean_timing_mae_sec']):.4f} "
            f"count_err={float(agg['mean_count_error_per_record']):.2f}"
        )

    best = max(trace_rows, key=lambda r: float(r["objective"]))
    best["selection_status"] = "recommended_by_source_only_bayesian_optimization"

    record_fields = ["iteration", *PARAM_FIELDS, *RECORD_METRIC_FIELDS]
    scenario_fields = ["iteration", *SCENARIO_FIELDS]
    _write_csv(out_dir / "split_check.csv", SPLIT_FIELDS, split_rows)
    _write_csv(out_dir / "optimization_trace.csv", TRACE_FIELDS, trace_rows)
    _write_csv(out_dir / "record_metrics.csv", record_fields, record_metric_rows)
    _write_csv(out_dir / "scenario_metrics.csv", scenario_fields, scenario_metric_rows)
    (out_dir / "best_summary.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(out_dir, args, best, len(trace_rows))
    print(str(out_dir))


if __name__ == "__main__":
    main()
