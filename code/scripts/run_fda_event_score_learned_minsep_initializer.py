#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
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
try:  # noqa: E402
    import torch  # noqa: E402
    import torch.nn as nn  # noqa: E402
except Exception:  # pragma: no cover - optional experiment dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from run_fda_event_score_protocol_sweep import DEFAULT_MANIFEST, _stable_score  # noqa: E402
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
    _predict_record,
    _read_csv_dicts,
    _safe_mean,
    _train_source_model,
    _write_csv,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "event_score_learned_minsep_initializer"

FULL_PERCENTILES = list(range(1, 100))
FULL_PERCENTILE_FEATURE_NAMES = [
    *[f"support_delta_ic_p{q:02d}_sec" for q in FULL_PERCENTILES],
    *[f"adjacent_rep_dist_p{q:02d}_sec" for q in FULL_PERCENTILES],
    *[f"duplicate_dist_p{q:02d}_sec" for q in FULL_PERCENTILES],
]

FEATURE_NAMES = [
    "support_records",
    "support_ref_events",
    "support_duration_sec",
    "support_mean_delta_ic_sec",
    "support_p05_delta_ic_sec",
    "support_p10_delta_ic_sec",
    "support_p25_delta_ic_sec",
    "support_median_delta_ic_sec",
    "support_p75_delta_ic_sec",
    "support_iqr_delta_ic_sec",
    "support_cadence_spm",
    "peak_count",
    "peaks_per_sec",
    "peaks_per_ref_event",
    "peak_score_mean",
    "peak_score_std",
    "peak_score_p90",
    "assigned_peak_fraction",
    "duplicate_dist_max",
    "duplicate_dist_p90",
    "duplicate_dist_median",
    "adjacent_rep_dist_min",
    "mean_adjacent_rep_dist_sec",
    "adjacent_rep_dist_p10",
    "adjacent_rep_dist_median",
    "peak_boundary_min_sep",
    "hand_p05_min_sep",
    "placement_back_frac",
    "placement_thigh_frac",
    "task_curve_frac",
    "task_straight_frac",
    *FULL_PERCENTILE_FEATURE_NAMES,
]

COMPACT_FEATURE_NAMES = [
    "support_p10_delta_ic_sec",
    "support_p25_delta_ic_sec",
    "support_median_delta_ic_sec",
    "support_iqr_delta_ic_sec",
    "support_cadence_spm",
    "peaks_per_ref_event",
    "assigned_peak_fraction",
    "duplicate_dist_p90",
    "adjacent_rep_dist_p10",
    "peak_boundary_min_sep",
    "hand_p05_min_sep",
    "placement_back_frac",
    "placement_thigh_frac",
]

CLEAN_FEATURE_NAMES = [
    "support_p10_delta_ic_sec",
    "support_p25_delta_ic_sec",
    "support_median_delta_ic_sec",
    "support_iqr_delta_ic_sec",
    "support_cadence_spm",
    "peaks_per_ref_event",
    "assigned_peak_fraction",
    "duplicate_dist_p90",
    "adjacent_rep_dist_p10",
    "peak_score_p90",
    "placement_back_frac",
    "placement_thigh_frac",
]

FORMULA_CORE_FEATURE_NAMES = [
    "support_p10_delta_ic_sec",
    "support_p25_delta_ic_sec",
    "support_median_delta_ic_sec",
    "support_p75_delta_ic_sec",
    "support_iqr_delta_ic_sec",
    "support_cadence_spm",
    "peaks_per_ref_event",
    "assigned_peak_fraction",
    "duplicate_dist_p90",
    "adjacent_rep_dist_p10",
    "peak_score_p90",
]

NO_PERCENTILE3_FEATURE_NAMES = [
    "support_mean_delta_ic_sec",
    "peaks_per_ref_event",
    "mean_adjacent_rep_dist_sec",
]

EPISODE_FIELDS = [
    "episode_id",
    "scenario_id",
    "source_train_records",
    "support_records",
    "query_records",
    "oracle_min_sep_sec",
    "oracle_objective",
    "oracle_event_f1",
    "oracle_timing_mae_sec",
    "oracle_count_error_per_record",
    *FEATURE_NAMES,
]

INIT_FIELDS = [
    "scenario_id",
    "model_variant",
    "min_sep_sec",
    "initializer_source",
    "predicted_raw_min_sep_sec",
    *FEATURE_NAMES,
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
    "mean_min_sep_sec",
]

RAW_SET_NAMES = ["delta_ic", "adjacent_rep_dist", "duplicate_dist"]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    out = copy.copy(args)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def _finite_mean(vals: Iterable[float]) -> float:
    return _safe_mean(float(v) for v in vals)


def _clip(x: float, low: float, high: float) -> float:
    return float(min(max(float(x), float(low)), float(high)))


def _selected_feature_names(args: argparse.Namespace) -> List[str]:
    if str(args.feature_set) == "all":
        return list(FEATURE_NAMES)
    if str(args.feature_set) == "compact":
        return list(COMPACT_FEATURE_NAMES)
    if str(args.feature_set) == "clean":
        return list(CLEAN_FEATURE_NAMES)
    if str(args.feature_set) == "no_percentile3":
        return list(NO_PERCENTILE3_FEATURE_NAMES)
    if str(args.feature_set) == "full_percentile":
        return list(FULL_PERCENTILE_FEATURE_NAMES)
    raise ValueError(f"Unsupported feature set: {args.feature_set}")


def _percentile(arr: Sequence[float], q: float) -> float:
    x = np.asarray([float(v) for v in arr if np.isfinite(float(v))], dtype=float)
    return float(np.percentile(x, q)) if x.size else float("nan")


def _percentile_features(prefix: str, arr: Sequence[float], percentiles: Sequence[int] = FULL_PERCENTILES) -> Dict[str, float]:
    return {f"{prefix}_p{int(q):02d}_sec": _percentile(arr, float(q)) for q in percentiles}


def _local_peak_indices(p: np.ndarray, *, threshold: float) -> np.ndarray:
    if p.size < 3:
        return np.array([], dtype=int)
    idx = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    if np.isfinite(float(threshold)):
        idx = idx[p[idx] >= float(threshold)]
    return idx.astype(int)


def _clean_float_list(vals: Iterable[float], *, max_len: int = 0) -> List[float]:
    out = [float(v) for v in vals if np.isfinite(float(v)) and float(v) > 0.0]
    out = sorted(out)
    if int(max_len) > 0 and len(out) > int(max_len):
        idx = np.linspace(0, len(out) - 1, int(max_len)).round().astype(int)
        out = [out[int(i)] for i in idx]
    return out


def _extract_support_raw_sets(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, List[float]]:
    delta_ic: List[float] = []
    duplicate_distances: List[float] = []
    adjacent_rep_distances: List[float] = []
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        dd = np.diff(np.sort(np.asarray(rec.event_times, dtype=float)))
        delta_ic.extend(float(v) for v in dd if np.isfinite(float(v)) and float(v) > 0.0)

        rec, _y, p = _predict_record(row, model, args, cache)
        peak_idx = _local_peak_indices(p, threshold=float(args.fixed_peak_threshold))
        groups: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        for idx in peak_idx:
            if len(rec.event_times) == 0:
                continue
            time = float(rec.t[int(idx)])
            nearest = int(np.argmin(np.abs(rec.event_times - time)))
            err = abs(float(rec.event_times[nearest]) - time)
            if err <= float(args.match_tol_sec):
                groups[nearest].append((time, float(p[int(idx)])))
        for items in groups.values():
            if len(items) >= 2:
                times = sorted(t for t, _score in items)
                duplicate_distances.extend(float(times[i + 1] - times[i]) for i in range(len(times) - 1))
        reps: List[Tuple[int, float]] = []
        for event_i, items in groups.items():
            if items:
                reps.append((int(event_i), max(items, key=lambda x: x[1])[0]))
        reps = sorted(reps, key=lambda x: x[0])
        for (event_a, time_a), (event_b, time_b) in zip(reps, reps[1:]):
            if event_b == event_a + 1:
                adjacent_rep_distances.append(float(time_b - time_a))
    max_len = int(getattr(args, "raw_set_max_len", 256))
    return {
        "delta_ic": _clean_float_list(delta_ic, max_len=max_len),
        "adjacent_rep_dist": _clean_float_list(adjacent_rep_distances, max_len=max_len),
        "duplicate_dist": _clean_float_list(duplicate_distances, max_len=max_len),
    }


def _interval_stats(rows: Sequence[Dict[str, str]], *, args: argparse.Namespace, cache: Dict[Tuple[str, str], RecordData]) -> Dict[str, Any]:
    deltas: List[float] = []
    total_events = 0
    total_duration = 0.0
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        total_events += int(len(rec.event_times))
        total_duration += float(rec.t[-1] - rec.t[0]) if len(rec.t) else 0.0
        dd = np.diff(np.sort(np.asarray(rec.event_times, dtype=float)))
        deltas.extend(float(v) for v in dd if np.isfinite(float(v)) and float(v) > 0.0)
    med = _percentile(deltas, 50.0)
    mean_delta = _finite_mean(deltas)
    return {
        "support_records": int(len(rows)),
        "support_ref_events": int(total_events),
        "support_duration_sec": float(total_duration),
        "support_mean_delta_ic_sec": float(mean_delta),
        "support_p05_delta_ic_sec": _percentile(deltas, 5.0),
        "support_p10_delta_ic_sec": _percentile(deltas, 10.0),
        "support_p25_delta_ic_sec": _percentile(deltas, 25.0),
        "support_median_delta_ic_sec": med,
        "support_p75_delta_ic_sec": _percentile(deltas, 75.0),
        "support_iqr_delta_ic_sec": _percentile(deltas, 75.0) - _percentile(deltas, 25.0)
        if np.isfinite(_percentile(deltas, 75.0)) and np.isfinite(_percentile(deltas, 25.0))
        else float("nan"),
        "support_cadence_spm": float(60.0 / med) if np.isfinite(med) and med > 0 else float("nan"),
        **_percentile_features("support_delta_ic", deltas),
    }


def _hand_min_sep_from_features(feat: Dict[str, Any], args: argparse.Namespace) -> float:
    p05 = float(feat.get("support_p05_delta_ic_sec", float("nan")))
    if np.isfinite(p05) and p05 > 0:
        return _clip(float(args.hand_min_sep_ratio) * p05, float(args.min_sep_min_sec), float(args.min_sep_max_sec))
    return float(args.fixed_min_sep_sec)


def _extract_support_features(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    feat = _interval_stats(rows, args=args, cache=cache)
    peak_scores: List[float] = []
    assigned_peaks = 0
    duplicate_distances: List[float] = []
    adjacent_rep_distances: List[float] = []

    for row in rows:
        rec, _y, p = _predict_record(row, model, args, cache)
        peak_idx = _local_peak_indices(p, threshold=float(args.fixed_peak_threshold))
        peak_scores.extend(float(p[i]) for i in peak_idx)

        groups: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        for idx in peak_idx:
            if len(rec.event_times) == 0:
                continue
            time = float(rec.t[int(idx)])
            nearest = int(np.argmin(np.abs(rec.event_times - time)))
            err = abs(float(rec.event_times[nearest]) - time)
            if err <= float(args.match_tol_sec):
                assigned_peaks += 1
                groups[nearest].append((time, float(p[int(idx)])))

        for items in groups.values():
            if len(items) >= 2:
                times = sorted(t for t, _score in items)
                duplicate_distances.extend(float(times[i + 1] - times[i]) for i in range(len(times) - 1))

        reps: List[Tuple[int, float]] = []
        for event_i, items in groups.items():
            if items:
                reps.append((int(event_i), max(items, key=lambda x: x[1])[0]))
        reps = sorted(reps, key=lambda x: x[0])
        for (event_a, time_a), (event_b, time_b) in zip(reps, reps[1:]):
            if event_b == event_a + 1:
                adjacent_rep_distances.append(float(time_b - time_a))

    peak_count = len(peak_scores)
    duration = float(feat["support_duration_sec"])
    ref_events = int(feat["support_ref_events"])
    dup_max = max(duplicate_distances) if duplicate_distances else float("nan")
    adj_min = min(adjacent_rep_distances) if adjacent_rep_distances else float("nan")
    if np.isfinite(dup_max) and np.isfinite(adj_min) and dup_max < adj_min:
        boundary = _clip(0.5 * (dup_max + adj_min), float(args.min_sep_min_sec), float(args.min_sep_max_sec))
    else:
        boundary = float(args.fixed_min_sep_sec)

    feat.update(
        {
            "peak_count": int(peak_count),
            "peaks_per_sec": float(peak_count / duration) if duration > 0 else float("nan"),
            "peaks_per_ref_event": float(peak_count / ref_events) if ref_events > 0 else float("nan"),
            "peak_score_mean": _finite_mean(peak_scores),
            "peak_score_std": float(np.std(np.asarray(peak_scores, dtype=float))) if peak_scores else float("nan"),
            "peak_score_p90": _percentile(peak_scores, 90.0),
            "assigned_peak_fraction": float(assigned_peaks / peak_count) if peak_count > 0 else float("nan"),
            "duplicate_dist_max": float(dup_max),
            "duplicate_dist_p90": _percentile(duplicate_distances, 90.0),
            "duplicate_dist_median": _percentile(duplicate_distances, 50.0),
            "adjacent_rep_dist_min": float(adj_min),
            "mean_adjacent_rep_dist_sec": _finite_mean(adjacent_rep_distances),
            "adjacent_rep_dist_p10": _percentile(adjacent_rep_distances, 10.0),
            "adjacent_rep_dist_median": _percentile(adjacent_rep_distances, 50.0),
            **_percentile_features("adjacent_rep_dist", adjacent_rep_distances),
            **_percentile_features("duplicate_dist", duplicate_distances),
            "peak_boundary_min_sep": float(boundary),
            "hand_p05_min_sep": float(_hand_min_sep_from_features(feat, args)),
            "placement_back_frac": float(sum(1 for r in rows if r.get("placement") == "back") / max(1, len(rows))),
            "placement_thigh_frac": float(sum(1 for r in rows if r.get("placement") == "thigh") / max(1, len(rows))),
            "task_curve_frac": float(sum(1 for r in rows if r.get("task") == "curve") / max(1, len(rows))),
            "task_straight_frac": float(sum(1 for r in rows if r.get("task") == "straight") / max(1, len(rows))),
        }
    )
    return feat


def _candidate_min_sep_values(
    rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> np.ndarray:
    vals: List[float] = [
        float(args.fixed_min_sep_sec),
        float(args.min_sep_min_sec),
        float(args.min_sep_max_sec),
    ]
    for row in rows:
        rec, _y, p = _predict_record(row, model, args, cache)
        peak_idx = _local_peak_indices(p, threshold=float(args.fixed_peak_threshold))
        times = np.sort(np.asarray(rec.t[peak_idx], dtype=float))
        diffs = np.diff(times)
        vals.extend(float(v) for v in diffs if float(args.min_sep_min_sec) <= float(v) <= float(args.min_sep_max_sec))
    arr = np.unique(np.round(np.asarray(vals, dtype=float), 4))
    arr = arr[np.isfinite(arr)]
    arr = arr[(arr >= float(args.min_sep_min_sec)) & (arr <= float(args.min_sep_max_sec))]
    if arr.size > int(args.max_oracle_candidates):
        qs = np.linspace(0.0, 1.0, int(args.max_oracle_candidates))
        arr = np.unique(np.round(np.quantile(arr, qs), 4))
    return np.sort(arr)


def _record_count_error(row: Dict[str, Any]) -> float:
    return float(abs(int(row["n_pred_events"]) - int(row["n_ref_events"])))


def _objective(record_rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, float]:
    scen = _aggregate_scenario_metrics(record_rows)
    if len(scen) != 1:
        raise ValueError(f"Expected one scenario aggregate for oracle objective, got {len(scen)}")
    row = scen[0]
    count_err = _finite_mean(_record_count_error(r) for r in record_rows)
    obj = (
        float(row["event_f1"])
        - float(args.oracle_mae_weight) * float(row["timing_mae_sec"])
        - float(args.oracle_count_error_weight) * count_err
    )
    return {
        "objective": float(obj),
        "event_f1": float(row["event_f1"]),
        "timing_mae_sec": float(row["timing_mae_sec"]),
        "count_error_per_record": float(count_err),
    }


def _oracle_min_sep(
    query_rows: Sequence[Dict[str, str]],
    model: ModelState,
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, float]:
    candidates = _candidate_min_sep_values(query_rows, model, args=args, cache=cache)
    best: Dict[str, float] | None = None
    for min_sep in candidates:
        eval_args = _copy_args(args, min_sep_sec=float(min_sep), peak_threshold=float(args.fixed_peak_threshold))
        recs = _evaluate_rows(
            query_rows,
            model,
            model_variant="source_meta_oracle",
            eval_role="source_query",
            args=eval_args,
            cache=cache,
        )
        score = _objective(recs, args)
        score["min_sep_sec"] = float(min_sep)
        if best is None or (
            score["objective"],
            -abs(score["min_sep_sec"] - float(args.fixed_min_sep_sec)),
        ) > (
            best["objective"],
            -abs(best["min_sep_sec"] - float(args.fixed_min_sep_sec)),
        ):
            best = score
    if best is None:
        raise ValueError("No oracle min_sep candidates were available")
    return best


def _limit_rows(rows: Sequence[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
    if int(limit) <= 0:
        return list(rows)
    return list(rows)[: int(limit)]


def _source_episode_split(
    rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    episode_i: int,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    by_group: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        group = row.get("leakage_group") or row.get("session_id") or row.get("record_id")
        by_group[str(group)].append(row)
    groups = sorted(
        by_group,
        key=lambda g: _stable_score("learned_minsep_episode", scenario_id, str(episode_i), g, seed=int(args.seed)),
    )
    support_n = int(args.meta_support_records)
    query_n = int(args.meta_query_records)
    if len(groups) <= support_n + query_n + 2:
        raise ValueError(f"{scenario_id}: not enough source groups for meta episode")
    support_groups = set(groups[:support_n])
    query_groups = set(groups[support_n : support_n + query_n])
    train_groups = set(groups[support_n + query_n :])
    support = [row for g in groups for row in by_group[g] if g in support_groups]
    query = [row for g in groups for row in by_group[g] if g in query_groups]
    train = [row for g in groups for row in by_group[g] if g in train_groups]
    return (
        _limit_rows(train, int(args.max_source_train_records)),
        _limit_rows(support, int(args.meta_support_records)),
        _limit_rows(query, int(args.meta_query_records)),
    )


def _build_meta_episodes(
    by_scenario: Dict[str, List[Dict[str, str]]],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, List[Dict[str, List[float]]]]:
    episode_rows: List[Dict[str, Any]] = []
    x_rows: List[List[float]] = []
    y_vals: List[float] = []
    raw_sets: List[Dict[str, List[float]]] = []
    rng = np.random.default_rng(int(args.seed))
    source_args = _copy_args(
        args,
        label_tol_sec=float(args.fixed_label_tol_sec),
        peak_threshold=float(args.fixed_peak_threshold),
        min_sep_sec=float(args.fixed_min_sep_sec),
    )

    for scenario_id, rows in sorted(by_scenario.items()):
        source_rows = [r for r in rows if r.get("role") == "train"]
        for episode_i in range(int(args.meta_episodes_per_scenario)):
            train_rows, support_rows, query_rows = _source_episode_split(
                source_rows,
                scenario_id=scenario_id,
                episode_i=episode_i,
                args=args,
            )
            episode_id = f"{scenario_id}__ep{episode_i:02d}"
            print(
                f"[{_now_tag()}] meta {episode_id}: "
                f"train={len(train_rows)} support={len(support_rows)} query={len(query_rows)}"
            )
            source_model = _train_source_model(train_rows, source_args, rng, cache)
            adapted = _adapt_model(source_model, support_rows, source_args, rng, cache)
            feat = _extract_support_features(support_rows, adapted, args=source_args, cache=cache)
            raw = _extract_support_raw_sets(support_rows, adapted, args=source_args, cache=cache)
            oracle = _oracle_min_sep(query_rows, adapted, args=source_args, cache=cache)
            row = {
                "episode_id": episode_id,
                "scenario_id": scenario_id,
                "source_train_records": len(train_rows),
                "support_records": len(support_rows),
                "query_records": len(query_rows),
                "oracle_min_sep_sec": float(oracle["min_sep_sec"]),
                "oracle_objective": float(oracle["objective"]),
                "oracle_event_f1": float(oracle["event_f1"]),
                "oracle_timing_mae_sec": float(oracle["timing_mae_sec"]),
                "oracle_count_error_per_record": float(oracle["count_error_per_record"]),
                **feat,
            }
            episode_rows.append(row)
            x_rows.append([float(feat.get(name, float("nan"))) for name in FEATURE_NAMES])
            y_vals.append(float(oracle["min_sep_sec"]))
            raw_sets.append(raw)
    return episode_rows, np.asarray(x_rows, dtype=float), np.asarray(y_vals, dtype=float), raw_sets


def _fit_ridge(x: np.ndarray, y: np.ndarray, *, alpha: float, feature_names: Sequence[str]) -> Dict[str, Any]:
    col_mean = np.nanmean(x, axis=0)
    col_mean[~np.isfinite(col_mean)] = 0.0
    x_imp = np.where(np.isfinite(x), x, col_mean)
    mu = np.mean(x_imp, axis=0)
    sd = np.std(x_imp, axis=0)
    sd[sd == 0] = 1.0
    z = (x_imp - mu) / sd
    x_aug = np.column_stack([np.ones(z.shape[0]), z])
    reg = float(alpha) * np.eye(x_aug.shape[1])
    reg[0, 0] = 0.0
    coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    pred = x_aug @ coef
    rmse = float(np.sqrt(np.mean((pred - y) ** 2))) if y.size else float("nan")
    return {
        "coef": coef.astype(float),
        "col_mean": col_mean.astype(float),
        "mu": mu.astype(float),
        "sd": sd.astype(float),
        "train_rmse": rmse,
        "target_mean": float(np.mean(y)) if y.size else float("nan"),
        "target_std": float(np.std(y)) if y.size else float("nan"),
        "feature_names": list(feature_names),
    }


def _predict_ridge(model: Dict[str, Any], feat: Dict[str, Any], args: argparse.Namespace) -> Tuple[float, float]:
    feature_names = list(model.get("feature_names", FEATURE_NAMES))
    x = np.asarray([float(feat.get(name, float("nan"))) for name in feature_names], dtype=float)
    col_mean = np.asarray(model["col_mean"], dtype=float)
    x = np.where(np.isfinite(x), x, col_mean)
    z = (x - np.asarray(model["mu"], dtype=float)) / np.asarray(model["sd"], dtype=float)
    raw = float(np.r_[1.0, z] @ np.asarray(model["coef"], dtype=float))
    return raw, _clip(raw, float(args.min_sep_min_sec), float(args.min_sep_max_sec))


def _fit_ols_formula(x: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Dict[str, Any]:
    col_mean = np.nanmean(x, axis=0)
    col_mean[~np.isfinite(col_mean)] = 0.0
    x_imp = np.where(np.isfinite(x), x, col_mean)
    x_aug = np.column_stack([np.ones(x_imp.shape[0]), x_imp])
    coef = np.linalg.lstsq(x_aug, y, rcond=None)[0]
    pred = x_aug @ coef
    rmse = float(np.sqrt(np.mean((pred - y) ** 2))) if y.size else float("nan")
    return {
        "feature_names": list(feature_names),
        "coef": coef.astype(float),
        "col_mean": col_mean.astype(float),
        "train_rmse": rmse,
    }


def _formula_predict_array(model: Dict[str, Any], x: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    col_mean = np.asarray(model["col_mean"], dtype=float)
    x_imp = np.where(np.isfinite(x), x, col_mean)
    pred = np.column_stack([np.ones(x_imp.shape[0]), x_imp]) @ np.asarray(model["coef"], dtype=float)
    return np.clip(pred, float(args.min_sep_min_sec), float(args.min_sep_max_sec))


def _formula_cv_rmse(x: np.ndarray, y: np.ndarray, feature_names: Sequence[str], args: argparse.Namespace) -> float:
    preds: List[float] = []
    refs: List[float] = []
    if len(y) < 3:
        model = _fit_ols_formula(x, y, feature_names)
        pred = _formula_predict_array(model, x, args)
        return float(np.sqrt(np.mean((pred - y) ** 2)))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        model = _fit_ols_formula(x[keep], y[keep], feature_names)
        pred = _formula_predict_array(model, x[~keep], args)
        preds.append(float(pred[0]))
        refs.append(float(y[i]))
    return float(np.sqrt(np.mean((np.asarray(preds) - np.asarray(refs)) ** 2)))


def _formula_feature_names(args: argparse.Namespace) -> List[str]:
    raw = str(getattr(args, "formula_features", "core"))
    if raw == "core":
        return list(FORMULA_CORE_FEATURE_NAMES)
    if raw == "clean":
        return list(CLEAN_FEATURE_NAMES)
    return [s.strip() for s in raw.split(",") if s.strip()]


def _fit_formula_initializer(x_all: np.ndarray, y: np.ndarray, args: argparse.Namespace) -> Dict[str, Any]:
    from itertools import combinations

    candidates = _formula_feature_names(args)
    idx = [FEATURE_NAMES.index(name) for name in candidates]
    x = x_all[:, idx]
    max_terms = max(1, int(args.formula_max_terms))
    rows: List[Dict[str, Any]] = []
    best: Dict[str, Any] | None = None
    best_score = float("inf")
    for k in range(1, min(max_terms, len(candidates)) + 1):
        for combo in combinations(range(len(candidates)), k):
            names = [candidates[i] for i in combo]
            xx = x[:, list(combo)]
            model = _fit_ols_formula(xx, y, names)
            cv_rmse = _formula_cv_rmse(xx, y, names, args)
            score = float(cv_rmse) + float(args.formula_complexity_penalty) * float(k)
            row = {
                "feature_names": names,
                "cv_rmse": float(cv_rmse),
                "train_rmse": float(model["train_rmse"]),
                "score": float(score),
                "coef": [float(v) for v in np.asarray(model["coef"], dtype=float)],
            }
            rows.append(row)
            if score < best_score:
                best_score = score
                best = {**model, "cv_rmse": float(cv_rmse), "score": float(score), "candidates": rows}
    if best is None:
        raise ValueError("No formula candidates were available")
    best["candidate_feature_names"] = candidates
    return best


def _predict_formula(model: Dict[str, Any], feat: Dict[str, Any], args: argparse.Namespace) -> Tuple[float, float]:
    names = list(model["feature_names"])
    x = np.asarray([[float(feat.get(name, float("nan"))) for name in names]], dtype=float)
    raw = float(_formula_predict_array(model, x, args)[0])
    # raw and clipped are identical here because formula predictions are clipped for protocol bounds.
    return raw, raw


def _prepare_feature_matrix(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    col_mean = np.nanmean(x, axis=0)
    col_mean[~np.isfinite(col_mean)] = 0.0
    x_imp = np.where(np.isfinite(x), x, col_mean)
    mu = np.mean(x_imp, axis=0)
    sd = np.std(x_imp, axis=0)
    sd[sd == 0] = 1.0
    z = (x_imp - mu) / sd
    return z.astype(np.float32), col_mean.astype(float), mu.astype(float), sd.astype(float)


def _fit_gated_selector_once(
    x: np.ndarray,
    y: np.ndarray,
    *,
    args: argparse.Namespace,
    seed: int,
) -> Dict[str, Any]:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for --enable-gated-selector")
    z, col_mean, mu, sd = _prepare_feature_matrix(x)
    torch.manual_seed(int(seed))
    x_t = torch.tensor(z, dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
    n_features = int(x_t.shape[1])
    gate_logits = nn.Parameter(torch.zeros(n_features, dtype=torch.float32))
    weights = nn.Parameter(0.01 * torch.randn(n_features, 1, dtype=torch.float32))
    bias = nn.Parameter(torch.tensor([[float(np.mean(y))]], dtype=torch.float32))
    opt = torch.optim.Adam([gate_logits, weights, bias], lr=float(args.selector_lr))
    for _epoch in range(int(args.selector_epochs)):
        gates = torch.sigmoid(gate_logits)
        pred = (x_t * gates) @ weights + bias
        mse = torch.mean((pred - y_t) ** 2)
        sparsity = torch.mean(gates)
        shrinkage = torch.mean(weights ** 2)
        loss = mse + float(args.selector_l1) * sparsity + float(args.selector_weight_decay) * shrinkage
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        gates = torch.sigmoid(gate_logits).detach().cpu().numpy().astype(float)
        pred = ((x_t * torch.tensor(gates, dtype=torch.float32)) @ weights + bias).detach().cpu().numpy().reshape(-1)
        rmse = float(np.sqrt(np.mean((pred - np.asarray(y, dtype=float)) ** 2)))
    return {
        "gates": gates,
        "train_rmse": rmse,
        "col_mean": col_mean,
        "mu": mu,
        "sd": sd,
    }


def _fit_gated_feature_selector(
    x: np.ndarray,
    y: np.ndarray,
    *,
    args: argparse.Namespace,
    feature_names: Sequence[str],
) -> Dict[str, Any]:
    seed_list = [int(s.strip()) for s in str(args.selector_seeds).split(",") if s.strip()]
    if not seed_list:
        seed_list = [int(args.seed)]
    runs: List[Dict[str, Any]] = []
    selected_counts = np.zeros(len(feature_names), dtype=int)
    gate_sum = np.zeros(len(feature_names), dtype=float)
    top_k = max(1, min(int(args.selector_top_k), len(feature_names)))
    for seed in seed_list:
        run = _fit_gated_selector_once(x, y, args=args, seed=seed)
        gates = np.asarray(run["gates"], dtype=float)
        order = np.argsort(-gates)
        selected = np.zeros(len(feature_names), dtype=bool)
        selected[order[:top_k]] = True
        selected &= gates >= float(args.selector_gate_threshold)
        if not np.any(selected):
            selected[order[:top_k]] = True
        selected_counts += selected.astype(int)
        gate_sum += gates
        runs.append(
            {
                "seed": int(seed),
                "train_rmse": float(run["train_rmse"]),
                "gates": [float(v) for v in gates],
                "selected_features": [str(feature_names[i]) for i, ok in enumerate(selected) if bool(ok)],
            }
        )
    mean_gate = gate_sum / max(1, len(seed_list))
    selection_rate = selected_counts / max(1, len(seed_list))
    stable = selection_rate >= float(args.selector_stability_threshold)
    if not np.any(stable):
        stable[np.argsort(-mean_gate)[:top_k]] = True
    selected_names = [str(feature_names[i]) for i, ok in enumerate(stable) if bool(ok)]
    return {
        "feature_names": list(feature_names),
        "selected_feature_names": selected_names,
        "mean_gate": [float(v) for v in mean_gate],
        "selection_rate": [float(v) for v in selection_rate],
        "runs": runs,
    }


class _RawDeepSetNet(nn.Module if nn is not None else object):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        h = int(hidden)
        self.phi = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(1, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
                for name in RAW_SET_NAMES
            }
        )
        self.rho = nn.Sequential(nn.Linear(len(RAW_SET_NAMES) * h * 2, h * 2), nn.ReLU(), nn.Linear(h * 2, 1))

    def _pool(self, name: str, x: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
        z = self.phi[name](x.unsqueeze(-1))
        m = mask.unsqueeze(-1)
        denom = torch.clamp(m.sum(dim=1), min=1.0)
        mean_pool = (z * m).sum(dim=1) / denom
        z_masked = z.masked_fill(~m.bool(), -1e9)
        max_pool = z_masked.max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        return torch.cat([mean_pool, max_pool], dim=1)

    def forward(self, batch: Dict[str, "torch.Tensor"]) -> "torch.Tensor":
        reps = [self._pool(name, batch[name], batch[f"{name}_mask"]) for name in RAW_SET_NAMES]
        return self.rho(torch.cat(reps, dim=1)).squeeze(-1)


def _raw_normalizers(raw_sets: Sequence[Dict[str, List[float]]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name in RAW_SET_NAMES:
        vals = [float(v) for raw in raw_sets for v in raw.get(name, []) if np.isfinite(float(v))]
        if vals:
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            if sd <= 0:
                sd = 1.0
        else:
            mu, sd = 0.0, 1.0
        out[name] = {"mu": mu, "sd": sd}
    return out


def _raw_batch(
    raw_sets: Sequence[Dict[str, List[float]]],
    normalizers: Dict[str, Dict[str, float]],
    *,
    max_len: int,
) -> Dict[str, "torch.Tensor"]:
    if torch is None:
        raise RuntimeError("PyTorch is required for raw DeepSets")
    batch: Dict[str, torch.Tensor] = {}
    for name in RAW_SET_NAMES:
        seqs = [_clean_float_list(raw.get(name, []), max_len=max_len) for raw in raw_sets]
        width = max([len(s) for s in seqs] + [1])
        x = np.zeros((len(seqs), width), dtype=np.float32)
        m = np.zeros((len(seqs), width), dtype=np.float32)
        mu = float(normalizers[name]["mu"])
        sd = float(normalizers[name]["sd"]) or 1.0
        for i, seq in enumerate(seqs):
            if not seq:
                continue
            arr = (np.asarray(seq, dtype=np.float32) - mu) / sd
            x[i, : len(arr)] = arr
            m[i, : len(arr)] = 1.0
        batch[name] = torch.tensor(x, dtype=torch.float32)
        batch[f"{name}_mask"] = torch.tensor(m, dtype=torch.float32)
    return batch


def _fit_raw_deepset_initializer(
    raw_sets: Sequence[Dict[str, List[float]]],
    y: np.ndarray,
    *,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for --enable-raw-deepset")
    torch.manual_seed(int(args.seed))
    normalizers = _raw_normalizers(raw_sets)
    batch = _raw_batch(raw_sets, normalizers, max_len=int(args.raw_set_max_len))
    y_t = torch.tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32)
    model = _RawDeepSetNet(hidden=int(args.raw_deepset_hidden))
    opt = torch.optim.Adam(model.parameters(), lr=float(args.raw_deepset_lr), weight_decay=float(args.raw_deepset_weight_decay))
    for _epoch in range(int(args.raw_deepset_epochs)):
        pred = model(batch)
        loss = torch.mean((pred - y_t) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(batch).detach().cpu().numpy().astype(float)
    return {
        "model": model,
        "normalizers": normalizers,
        "train_rmse": float(np.sqrt(np.mean((pred - np.asarray(y, dtype=float)) ** 2))),
        "raw_set_sizes": {
            name: {
                "mean": float(np.mean([len(raw.get(name, [])) for raw in raw_sets])) if raw_sets else 0.0,
                "max": int(max([len(raw.get(name, [])) for raw in raw_sets] + [0])),
            }
            for name in RAW_SET_NAMES
        },
    }


def _predict_raw_deepset(model_spec: Dict[str, Any], raw: Dict[str, List[float]], args: argparse.Namespace) -> Tuple[float, float]:
    if torch is None:
        raise RuntimeError("PyTorch is required for raw DeepSets prediction")
    model = model_spec["model"]
    model.eval()
    batch = _raw_batch([raw], model_spec["normalizers"], max_len=int(args.raw_set_max_len))
    with torch.no_grad():
        raw_pred = float(model(batch).detach().cpu().numpy().reshape(-1)[0])
    return raw_pred, _clip(raw_pred, float(args.min_sep_min_sec), float(args.min_sep_max_sec))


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
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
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
                "mean_min_sep_sec": _finite_mean(float(r["min_sep_sec"]) for r in scen),
            }
        )
    return out


def _annotate_record_rows(rows: Sequence[Dict[str, Any]], init: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    extras = {k: init.get(k, "") for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}}
    for row in rows:
        item = dict(row)
        item.update(extras)
        out.append(item)
    return out


def _scenario_param_rows(rows: Sequence[Dict[str, Any]], init: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    extras = {k: init.get(k, "") for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}}
    for row in rows:
        item = dict(row)
        item.update(extras)
        out.append(item)
    return out


def _variant_min_seps(
    feat: Dict[str, Any],
    ridge_model: Dict[str, Any],
    args: argparse.Namespace,
    *,
    raw_sets: Dict[str, List[float]] | None = None,
) -> List[Dict[str, Any]]:
    raw, pred = _predict_ridge(ridge_model, feat, args)
    variants = [
        {
            "model_variant": "fixed_min_sep",
            "min_sep_sec": float(args.fixed_min_sep_sec),
            "initializer_source": "fixed_source_protocol",
            "predicted_raw_min_sep_sec": float(args.fixed_min_sep_sec),
        },
        {
            "model_variant": "hand_p05_rule",
            "min_sep_sec": float(feat["hand_p05_min_sep"]),
            "initializer_source": "hand_p05_ratio_rule",
            "predicted_raw_min_sep_sec": float(feat["hand_p05_min_sep"]),
        },
        {
            "model_variant": "support_peak_boundary_rule",
            "min_sep_sec": float(feat["peak_boundary_min_sep"]),
            "initializer_source": "support_peak_boundary_or_fallback",
            "predicted_raw_min_sep_sec": float(feat["peak_boundary_min_sep"]),
        },
        {
            "model_variant": "learned_ridge_initializer",
            "min_sep_sec": float(pred),
            "initializer_source": "source_episode_ridge",
            "predicted_raw_min_sep_sec": float(raw),
        },
    ]
    selected_model = ridge_model.get("gated_selected_ridge_model")
    if isinstance(selected_model, dict):
        sel_raw, sel_pred = _predict_ridge(selected_model, feat, args)
        variants.append(
            {
                "model_variant": "gated_selected_ridge_initializer",
                "min_sep_sec": float(sel_pred),
                "initializer_source": "source_episode_gated_selected_ridge",
                "predicted_raw_min_sep_sec": float(sel_raw),
            }
        )
    formula_model = ridge_model.get("formula_model")
    if isinstance(formula_model, dict):
        formula_raw, formula_pred = _predict_formula(formula_model, feat, args)
        variants.append(
            {
                "model_variant": "formula_initializer",
                "min_sep_sec": float(formula_pred),
                "initializer_source": "source_episode_formula_search",
                "predicted_raw_min_sep_sec": float(formula_raw),
            }
        )
    raw_model = ridge_model.get("raw_deepset_model")
    if isinstance(raw_model, dict) and raw_sets is not None:
        raw_pred, pred = _predict_raw_deepset(raw_model, raw_sets, args)
        variants.append(
            {
                "model_variant": "raw_deepset_initializer",
                "min_sep_sec": float(pred),
                "initializer_source": "source_episode_raw_deepset",
                "predicted_raw_min_sep_sec": float(raw_pred),
            }
        )
    return variants


def _evaluate_target_scenarios(
    by_scenario: Dict[str, List[Dict[str, str]]],
    ridge_model: Dict[str, Any],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(int(args.seed) + 1009)
    source_args = _copy_args(
        args,
        label_tol_sec=float(args.fixed_label_tol_sec),
        peak_threshold=float(args.fixed_peak_threshold),
        min_sep_sec=float(args.fixed_min_sep_sec),
    )
    init_rows: List[Dict[str, Any]] = []
    record_rows: List[Dict[str, Any]] = []
    scenario_rows: List[Dict[str, Any]] = []
    for scenario_id, rows in sorted(by_scenario.items()):
        roles: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in rows:
            roles[str(row["role"])].append(row)
        if not roles.get("train") or not roles.get("support") or not roles.get("query"):
            raise ValueError(f"{scenario_id} must have train/support/query rows")
        print(
            f"[{_now_tag()}] target {scenario_id}: "
            f"train={len(roles['train'])} support={len(roles['support'])} query={len(roles['query'])}"
        )
        source_model = _train_source_model(roles["train"], source_args, rng, cache)
        adapted = _adapt_model(source_model, roles["support"], source_args, rng, cache)
        feat = _extract_support_features(roles["support"], adapted, args=source_args, cache=cache)
        raw = _extract_support_raw_sets(roles["support"], adapted, args=source_args, cache=cache)
        for spec in _variant_min_seps(feat, ridge_model, args, raw_sets=raw):
            init = {
                "scenario_id": scenario_id,
                **spec,
                **feat,
            }
            eval_args = _copy_args(source_args, min_sep_sec=float(init["min_sep_sec"]))
            recs = _evaluate_rows(
                roles["query"],
                adapted,
                model_variant=str(init["model_variant"]),
                eval_role="query",
                args=eval_args,
                cache=cache,
            )
            recs = _annotate_record_rows(recs, init)
            scen = _scenario_param_rows(_aggregate_scenario_metrics(recs), init)
            init_rows.append(init)
            record_rows.extend(recs)
            scenario_rows.extend(scen)
    return init_rows, record_rows, scenario_rows


def _write_readme(out_dir: Path, args: argparse.Namespace, summary: Sequence[Dict[str, Any]], ridge_model: Dict[str, Any]) -> None:
    lines = [
        "# FDA Event-Score Learned Min-Separator Initializer",
        "",
        "This experiment learns `min_sep_sec = f(support statistics)` from source-domain episodes, then evaluates the learned initializer on target RQ3 support/query splits.",
        "",
        "## Guardrail",
        "",
        "- `label_tol_sec` and `peak_threshold` are fixed in this experiment.",
        "- Source episodes may use source-query records to define the oracle training target.",
        "- Target query records are used only for final evaluation.",
        "- The learned initializer receives only target support statistics at target evaluation time.",
        "",
        "## Learned Initializer",
        "",
        f"- model: ridge regression",
        f"- ridge alpha: `{float(args.ridge_alpha):.3g}`",
        f"- source meta episodes per scenario: `{int(args.meta_episodes_per_scenario)}`",
        f"- ridge train RMSE: `{float(ridge_model['train_rmse']):.4f}` sec",
        f"- formula search enabled: `{bool(args.enable_formula_search)}`",
        f"- gated feature selector enabled: `{bool(args.enable_gated_selector)}`",
        f"- raw DeepSets initializer enabled: `{bool(args.enable_raw_deepset)}`",
        "",
        "## Overall Result",
        "",
        "| variant | scenarios | records | event F1 | MAE sec | count error / record | mean min_sep |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['model_variant']}"
            f" | {int(row['n_scenarios'])}"
            f" | {int(row['n_records'])}"
            f" | {float(row['micro_event_f1']):.4f}"
            f" | {float(row['mean_timing_mae_sec']):.4f}"
            f" | {float(row['mean_count_error_per_record']):.2f}"
            f" | {float(row['mean_min_sep_sec']):.4f} |"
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
    p = argparse.ArgumentParser(description="Learn a source-episode support-conditioned initializer for event-score min_sep_sec.")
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
    p.add_argument("--min-sep-min-sec", type=float, default=0.30)
    p.add_argument("--min-sep-max-sec", type=float, default=0.55)
    p.add_argument("--hand-min-sep-ratio", type=float, default=0.80)
    p.add_argument("--meta-episodes-per-scenario", type=int, default=2)
    p.add_argument("--meta-support-records", type=int, default=8)
    p.add_argument("--meta-query-records", type=int, default=16)
    p.add_argument("--max-source-train-records", type=int, default=48)
    p.add_argument("--max-oracle-candidates", type=int, default=32)
    p.add_argument("--oracle-mae-weight", type=float, default=1.0)
    p.add_argument("--oracle-count-error-weight", type=float, default=0.002)
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--feature-set", choices=["clean", "compact", "no_percentile3", "full_percentile", "all"], default="compact")
    p.add_argument("--enable-formula-search", action="store_true")
    p.add_argument("--formula-features", default="core")
    p.add_argument("--formula-max-terms", type=int, default=2)
    p.add_argument("--formula-complexity-penalty", type=float, default=0.001)
    p.add_argument("--enable-gated-selector", action="store_true")
    p.add_argument("--selector-seeds", default="20260501,20260502,20260503,20260504,20260505")
    p.add_argument("--selector-epochs", type=int, default=2000)
    p.add_argument("--selector-lr", type=float, default=0.01)
    p.add_argument("--selector-hidden", type=int, default=8)
    p.add_argument("--selector-l1", type=float, default=0.01)
    p.add_argument("--selector-weight-decay", type=float, default=1e-4)
    p.add_argument("--selector-top-k", type=int, default=5)
    p.add_argument("--selector-gate-threshold", type=float, default=0.20)
    p.add_argument("--selector-stability-threshold", type=float, default=0.60)
    p.add_argument("--enable-raw-deepset", action="store_true")
    p.add_argument("--raw-deepset-epochs", type=int, default=2000)
    p.add_argument("--raw-deepset-lr", type=float, default=0.01)
    p.add_argument("--raw-deepset-hidden", type=int, default=8)
    p.add_argument("--raw-deepset-weight-decay", type=float, default=1e-4)
    p.add_argument("--raw-set-max-len", type=int, default=256)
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
        by_scenario[str(row["scenario_id"])].append(row)

    cache: Dict[Tuple[str, str], RecordData] = {}
    episode_rows, x_all, y, raw_episode_sets = _build_meta_episodes(by_scenario, args=args, cache=cache)
    feature_names = _selected_feature_names(args)
    feature_idx = [FEATURE_NAMES.index(name) for name in feature_names]
    x = x_all[:, feature_idx]
    ridge_model = _fit_ridge(x, y, alpha=float(args.ridge_alpha), feature_names=feature_names)
    if bool(args.enable_formula_search):
        ridge_model["formula_model"] = _fit_formula_initializer(x_all, y, args)
    gated_selector: Dict[str, Any] | None = None
    if bool(args.enable_gated_selector):
        gated_selector = _fit_gated_feature_selector(x, y, args=args, feature_names=feature_names)
        selected_feature_names = list(gated_selector["selected_feature_names"])
        selected_idx = [feature_names.index(name) for name in selected_feature_names]
        selected_x = x[:, selected_idx]
        ridge_model["gated_selected_ridge_model"] = _fit_ridge(
            selected_x,
            y,
            alpha=float(args.ridge_alpha),
            feature_names=selected_feature_names,
        )
    if bool(args.enable_raw_deepset):
        ridge_model["raw_deepset_model"] = _fit_raw_deepset_initializer(raw_episode_sets, y, args=args)
    init_rows, record_rows, scenario_rows = _evaluate_target_scenarios(by_scenario, ridge_model, args=args, cache=cache)
    summary = _summary_by_variant(scenario_rows, record_rows)

    record_fields = [k for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}] + RECORD_METRIC_FIELDS
    scenario_fields = [k for k in INIT_FIELDS if k not in {"scenario_id", "model_variant"}] + SCENARIO_METRIC_FIELDS
    _write_csv(out_dir / "source_meta_episodes.csv", EPISODE_FIELDS, episode_rows)
    _write_csv(out_dir / "target_init_params_by_scenario.csv", INIT_FIELDS, init_rows)
    _write_csv(out_dir / "record_metrics.csv", record_fields, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", scenario_fields, scenario_rows)
    _write_csv(out_dir / "overall_summary.csv", SUMMARY_FIELDS, summary)
    if gated_selector is not None:
        selector_rows = []
        for name, gate, rate in zip(
            gated_selector["feature_names"],
            gated_selector["mean_gate"],
            gated_selector["selection_rate"],
        ):
            selector_rows.append(
                {
                    "feature_name": name,
                    "mean_gate": float(gate),
                    "selection_rate": float(rate),
                    "selected_final": str(name in set(gated_selector["selected_feature_names"])),
                }
            )
        _write_csv(
            out_dir / "gated_feature_selection.csv",
            ["feature_name", "mean_gate", "selection_rate", "selected_final"],
            selector_rows,
        )
        (out_dir / "gated_selector.json").write_text(json.dumps(gated_selector, indent=2), encoding="utf-8")
    model_json = {
        "feature_names": list(ridge_model["feature_names"]),
        "coef": [float(v) for v in np.asarray(ridge_model["coef"], dtype=float)],
        "col_mean": [float(v) for v in np.asarray(ridge_model["col_mean"], dtype=float)],
        "mu": [float(v) for v in np.asarray(ridge_model["mu"], dtype=float)],
        "sd": [float(v) for v in np.asarray(ridge_model["sd"], dtype=float)],
        "train_rmse": float(ridge_model["train_rmse"]),
        "target_mean": float(ridge_model["target_mean"]),
        "target_std": float(ridge_model["target_std"]),
    }
    formula_model = ridge_model.get("formula_model")
    if isinstance(formula_model, dict):
        model_json["formula_model"] = {
            "feature_names": list(formula_model["feature_names"]),
            "coef": [float(v) for v in np.asarray(formula_model["coef"], dtype=float)],
            "col_mean": [float(v) for v in np.asarray(formula_model["col_mean"], dtype=float)],
            "train_rmse": float(formula_model["train_rmse"]),
            "cv_rmse": float(formula_model["cv_rmse"]),
            "score": float(formula_model["score"]),
            "candidate_feature_names": list(formula_model.get("candidate_feature_names", [])),
            "top_candidates": [
                {
                    "feature_names": list(row["feature_names"]),
                    "coef": [float(v) for v in row["coef"]],
                    "cv_rmse": float(row["cv_rmse"]),
                    "train_rmse": float(row["train_rmse"]),
                    "score": float(row["score"]),
                }
                for row in sorted(formula_model.get("candidates", []), key=lambda r: float(r["score"]))[:20]
            ],
        }
    selected_model = ridge_model.get("gated_selected_ridge_model")
    if isinstance(selected_model, dict):
        model_json["gated_selected_ridge_model"] = {
            "feature_names": list(selected_model["feature_names"]),
            "coef": [float(v) for v in np.asarray(selected_model["coef"], dtype=float)],
            "col_mean": [float(v) for v in np.asarray(selected_model["col_mean"], dtype=float)],
            "mu": [float(v) for v in np.asarray(selected_model["mu"], dtype=float)],
            "sd": [float(v) for v in np.asarray(selected_model["sd"], dtype=float)],
            "train_rmse": float(selected_model["train_rmse"]),
            "target_mean": float(selected_model["target_mean"]),
            "target_std": float(selected_model["target_std"]),
        }
    raw_model = ridge_model.get("raw_deepset_model")
    if isinstance(raw_model, dict):
        model_json["raw_deepset_model"] = {
            "train_rmse": float(raw_model["train_rmse"]),
            "normalizers": raw_model["normalizers"],
            "raw_set_sizes": raw_model["raw_set_sizes"],
            "hidden": int(args.raw_deepset_hidden),
            "epochs": int(args.raw_deepset_epochs),
            "lr": float(args.raw_deepset_lr),
            "weight_decay": float(args.raw_deepset_weight_decay),
        }
    (out_dir / "ridge_model.json").write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(out_dir, args, summary, ridge_model)
    print(str(out_dir))


if __name__ == "__main__":
    main()
