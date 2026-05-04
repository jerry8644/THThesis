#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

from src.phase3_eval_utils import (  # noqa: E402
    aggregate_metric_pair,
    error_metrics,
    icc_2_1,
    plot_bland_altman,
    safe_corr,
)


PRIOR_VARIANT = "raw_cycle_contrastive"
V3_VARIANTS = [
    "raw_cycle_contrastive_v1_legacy",
    "raw_cycle_temporal_cooccurrence_v3",
    "raw_cycle_cpc_v3",
]
ALL_VARIANTS = [PRIOR_VARIANT, *V3_VARIANTS]
DECISIONS = [
    "Proceed to Bottleneck 2",
    "Repair benchmark first",
    "Reframe claim / representation ceiling",
]


def _now_tag() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_script_module(module_name: str, path: Path):
    os.environ["THESIS_VENV_REEXEC"] = "1"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _json_load(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x_shift = x - np.nanmax(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    denom = np.sum(ex, axis=axis, keepdims=True) + 1e-12
    return ex / denom


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_corr(x: Iterable[float], y: Iterable[float]) -> float:
    xx = np.asarray(list(x), dtype=float)
    yy = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xx) & np.isfinite(yy)
    xx = xx[mask]
    yy = yy[mask]
    if len(xx) < 2:
        return float("nan")
    return safe_corr(_rankdata_average(xx), _rankdata_average(yy))


def _binary_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score) & np.isfinite(y_true)
    y_true = y_true[mask]
    score = score[mask]
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = _rankdata_average(score)
    rank_sum_pos = float(np.sum(ranks[y_true == 1]))
    auc = (rank_sum_pos - (pos * (pos + 1) / 2.0)) / float(pos * neg)
    return float(auc)


def _average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score) & np.isfinite(y_true)
    y_true = y_true[mask]
    score = score[mask]
    pos = int(np.sum(y_true == 1))
    if pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / float(pos)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = np.sum((recall - recall_prev) * precision)
    return float(ap)


def _record_group(record_id: str) -> str:
    return str(record_id).split("_")[0]


def _build_record_cycle_counts(samples: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=["record_id", f"{prefix}_n_candidate_cycles", f"{prefix}_n_valid_samples"])
    grouped = samples.groupby("record_id", observed=False)
    return (
        grouped.agg(
            **{
                f"{prefix}_n_candidate_cycles": ("cycle_index", "nunique"),
                f"{prefix}_n_valid_samples": ("phase_index", "size"),
            }
        )
        .reset_index()
    )


def _build_trial_predictions(sample_df: pd.DataFrame, variant: str) -> pd.DataFrame:
    work = sample_df.copy()
    rows: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in work.groupby(["record_id", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        dur = float(sdf["cycle_duration_sec"].iloc[0])
        pred_ds_fraction = float(np.mean(sdf["pred_ds_label"]))
        pred_ds_time = float(pred_ds_fraction * dur)
        pred_ss_time = float((1.0 - pred_ds_fraction) * dur)
        rows.append(
            {
                "record_id": record_id,
                "cycle_index": int(cycle_index),
                f"{variant}_double_support_time_sec": pred_ds_time,
                f"{variant}_single_support_time_sec": pred_ss_time,
                "gold_double_support_time_sec": float(sdf["gold_cycle_double_support_time_sec"].iloc[0]),
                "gold_single_support_time_sec": float(sdf["gold_cycle_single_support_time_sec"].iloc[0]),
                f"{variant}_pred_ds_fraction": pred_ds_fraction,
                "gold_ds_fraction": float(np.mean(sdf["gold_ds_label"])),
                "candidate_stride_time_sec": dur,
            }
        )
    cycle_df = pd.DataFrame(rows)
    if cycle_df.empty:
        return cycle_df
    out = cycle_df.groupby("record_id", observed=False).mean(numeric_only=True).reset_index()
    for metric in ["double_support_time_sec", "single_support_time_sec"]:
        errs = [
            error_metrics(p, r)
            for p, r in zip(out[f"{variant}_{metric}"], out[f"gold_{metric}"], strict=False)
        ]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{variant}_{metric}_{key}"] = [row[key] for row in errs]
    return out


def _profile_region(profile: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    arr = np.asarray(profile, dtype=float)
    mask = np.isfinite(arr)
    arr = np.where(mask, arr, 0.0)
    active = np.flatnonzero(arr >= threshold)
    peak_idx = int(np.argmax(arr)) if arr.size else -1
    if active.size == 0:
        return {
            "peak_phase": float("nan"),
            "onset_phase": float("nan"),
            "offset_phase": float("nan"),
            "width_fraction": 0.0,
            "center_phase": float("nan"),
        }
    onset = int(active[0])
    offset = int(active[-1])
    width = float(active.size / max(1, len(arr)))
    center = float(np.mean(active) / max(1, len(arr) - 1))
    return {
        "peak_phase": float(peak_idx / max(1, len(arr) - 1)),
        "onset_phase": float(onset / max(1, len(arr) - 1)),
        "offset_phase": float(offset / max(1, len(arr) - 1)),
        "width_fraction": width,
        "center_phase": center,
    }


def _iou_from_profiles(pred: np.ndarray, gold: np.ndarray, threshold: float = 0.5) -> float:
    pred_mask = np.asarray(pred, dtype=float) >= threshold
    gold_mask = np.asarray(gold, dtype=float) >= threshold
    union = np.sum(pred_mask | gold_mask)
    if union == 0:
        return float("nan")
    return float(np.sum(pred_mask & gold_mask) / union)


def _plot_phase_alignment(out_path: Path, phase: np.ndarray, gold: np.ndarray, pred: np.ndarray, variant: str) -> None:
    diff = pred - gold
    plt.figure(figsize=(7, 4.5))
    plt.plot(phase, gold, label="gold DS occupancy", linewidth=2.0)
    plt.plot(phase, pred, label="pred DS occupancy", linewidth=2.0)
    plt.plot(phase, diff, label="difference", linestyle="--", linewidth=1.5)
    plt.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    plt.title(f"{variant}: normalized-cycle DS profile")
    plt.xlabel("Normalized phase")
    plt.ylabel("Occupancy rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _quantile_rows(scores: np.ndarray, labels: np.ndarray, variant: str, n_bins: int = 10) -> List[Dict[str, Any]]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    mask = np.isfinite(scores) & np.isfinite(labels)
    scores = scores[mask]
    labels = labels[mask]
    if scores.size == 0:
        return []
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(scores, quantiles)
    rows: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == n_bins - 1:
            bin_mask = (scores >= lo) & (scores <= hi)
        else:
            bin_mask = (scores >= lo) & (scores < hi)
        if not np.any(bin_mask):
            continue
        rows.append(
            {
                "variant": variant,
                "row_type": "calibration_bin",
                "bin_index": int(i),
                "score_lo": float(lo),
                "score_hi": float(hi),
                "mean_pred_score": float(np.mean(scores[bin_mask])),
                "observed_ds_rate": float(np.mean(labels[bin_mask] == 1)),
                "n_samples": int(np.sum(bin_mask)),
            }
        )
    return rows


def _load_artifact_trial_table(path: Path, variant: str, wide: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    if wide:
        keep = ["record_id", "gold_double_support_time_sec", "gold_single_support_time_sec"]
        pref = f"{variant}_"
        keep.extend([c for c in df.columns if c.startswith(pref)])
        return df[keep].copy()
    sdf = df[df["variant"] == variant].copy()
    keep = ["record_id", "gold_double_support_time_sec", "gold_single_support_time_sec"]
    pref = f"{variant}_"
    keep.extend([c for c in sdf.columns if c.startswith(pref)])
    keep.extend([c for c in ["cycle_index", "variant"] if c in sdf.columns])
    return sdf[keep].copy()


def _build_variant_from_artifacts(
    *,
    module: Any,
    eval_samples: pd.DataFrame,
    artifact_dir: Path,
    variant: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    artifacts = _json_load(artifact_dir / "representation_artifacts.json")
    variant_cfg = artifacts["variants"][variant]
    summary_df = pd.read_csv(artifact_dir / "eval_sample_state_summary.csv")
    ds_proto = int(summary_df.loc[summary_df["variant"] == variant, "prototype_ds_prior"].iloc[0])

    model = module.ContrastiveModel(
        feature_cols=list(variant_cfg["feature_cols"]),
        mean=np.asarray(variant_cfg["mean"], dtype=float),
        std=np.asarray(variant_cfg["std"], dtype=float),
        w1=np.asarray(variant_cfg["w1"], dtype=float),
        b1=np.asarray(variant_cfg["b1"], dtype=float),
        w2=np.asarray(variant_cfg["w2"], dtype=float),
        b2=np.asarray(variant_cfg["b2"], dtype=float),
        wp=np.asarray(variant_cfg["wp"], dtype=float),
        bp=np.asarray(variant_cfg["bp"], dtype=float),
    )
    emb = module._embed(model, eval_samples)
    centers = np.asarray(variant_cfg["centers"], dtype=float)
    labels = module._kmeans_predict(emb, centers)
    dists = np.sum((emb[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    probs = _softmax(-dists, axis=1)
    scores = probs[:, ds_proto]

    sample_df = eval_samples[
        [
            "record_id",
            "cycle_index",
            "phase_index",
            "phase",
            "cycle_duration_sec",
            "gold_ds_label",
            "gold_ss_label",
            "gold_cycle_double_support_time_sec",
            "gold_cycle_single_support_time_sec",
        ]
    ].copy()
    sample_df["record_group"] = sample_df["record_id"].map(_record_group)
    sample_df["variant"] = variant
    sample_df["pred_ds_label"] = (labels == ds_proto).astype(int)
    sample_df["pred_ds_score"] = scores.astype(float)
    sample_df["pred_ds_distance"] = dists[:, ds_proto].astype(float)
    sample_df["pred_proto"] = labels.astype(int)

    trial_df = _build_trial_predictions(sample_df, variant)
    meta = {
        "variant": variant,
        "prototype_ds_prior": ds_proto,
        "mutual_information_eval_only": float(
            summary_df.loc[summary_df["variant"] == variant, "mutual_information_eval_only"].iloc[0]
        ),
        "n_eval_samples": int(len(sample_df)),
        "n_eval_records": int(sample_df["record_id"].nunique()),
    }
    return sample_df, trial_df, meta


def _common_subset_metric_rows(trial_df: pd.DataFrame, variant: str, subset_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if trial_df.empty:
        return rows
    for metric, metric_name in [
        ("double_support_time_sec", "double_support"),
        ("single_support_time_sec", "single_support"),
    ]:
        stats = aggregate_metric_pair(trial_df, f"{variant}_{metric}", f"gold_{metric}", f"{variant}_{metric}")
        rows.append(
            {
                "subset": subset_name,
                "variant": variant,
                "metric": metric_name,
                **stats,
            }
        )
    return rows


def _phase_alignment_rows(sample_df: pd.DataFrame, variant: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    dataset_profile = (
        sample_df.groupby(["variant", "phase_index", "phase"], observed=False)
        .agg(
            gold_ds_occupancy_rate=("gold_ds_label", "mean"),
            predicted_ds_occupancy_rate=("pred_ds_label", "mean"),
            predicted_ds_score_mean=("pred_ds_score", "mean"),
            n_samples=("gold_ds_label", "size"),
        )
        .reset_index()
    )
    dataset_profile["difference"] = (
        dataset_profile["predicted_ds_occupancy_rate"] - dataset_profile["gold_ds_occupancy_rate"]
    )

    trial_profiles = (
        sample_df.groupby(["variant", "record_id", "record_group", "phase_index", "phase"], observed=False)
        .agg(
            gold_ds_occupancy_rate=("gold_ds_label", "mean"),
            predicted_ds_occupancy_rate=("pred_ds_label", "mean"),
            predicted_ds_score_mean=("pred_ds_score", "mean"),
            candidate_stride_time_sec=("cycle_duration_sec", "mean"),
        )
        .reset_index()
    )

    metric_rows: List[Dict[str, Any]] = []
    for record_id, sdf in trial_profiles.groupby("record_id", observed=False):
        sdf = sdf.sort_values("phase_index")
        gold = sdf["gold_ds_occupancy_rate"].to_numpy(dtype=float)
        pred = sdf["predicted_ds_occupancy_rate"].to_numpy(dtype=float)
        gold_region = _profile_region(gold)
        pred_region = _profile_region(pred)
        metric_rows.append(
            {
                "variant": variant,
                "record_id": record_id,
                "record_group": str(sdf["record_group"].iloc[0]),
                "peak_phase_offset": pred_region["peak_phase"] - gold_region["peak_phase"]
                if np.isfinite(pred_region["peak_phase"]) and np.isfinite(gold_region["peak_phase"])
                else float("nan"),
                "onset_bias": pred_region["onset_phase"] - gold_region["onset_phase"]
                if np.isfinite(pred_region["onset_phase"]) and np.isfinite(gold_region["onset_phase"])
                else float("nan"),
                "offset_bias": pred_region["offset_phase"] - gold_region["offset_phase"]
                if np.isfinite(pred_region["offset_phase"]) and np.isfinite(gold_region["offset_phase"])
                else float("nan"),
                "pred_width_fraction": pred_region["width_fraction"],
                "gold_width_fraction": gold_region["width_fraction"],
                "width_bias": pred_region["width_fraction"] - gold_region["width_fraction"],
                "pred_center_phase": pred_region["center_phase"],
                "gold_center_phase": gold_region["center_phase"],
                "center_bias": pred_region["center_phase"] - gold_region["center_phase"]
                if np.isfinite(pred_region["center_phase"]) and np.isfinite(gold_region["center_phase"])
                else float("nan"),
                "region_iou": _iou_from_profiles(pred, gold),
            }
        )
    metrics_df = pd.DataFrame(metric_rows)
    agg = {
        "mean_peak_phase_offset": float(np.nanmean(metrics_df["peak_phase_offset"])) if not metrics_df.empty else float("nan"),
        "mean_onset_bias": float(np.nanmean(metrics_df["onset_bias"])) if not metrics_df.empty else float("nan"),
        "mean_offset_bias": float(np.nanmean(metrics_df["offset_bias"])) if not metrics_df.empty else float("nan"),
        "mean_region_iou": float(np.nanmean(metrics_df["region_iou"])) if not metrics_df.empty else float("nan"),
        "mean_width_bias": float(np.nanmean(metrics_df["width_bias"])) if not metrics_df.empty else float("nan"),
    }
    return dataset_profile, metrics_df, agg


def _coverage_shift_rows(phase_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if phase_metrics.empty:
        return phase_metrics.copy(), {}
    out = phase_metrics.copy()
    width_thresh = 0.05
    shift_thresh = 0.05
    labels: List[str] = []
    for _, row in out.iterrows():
        width_flag = np.isfinite(row["width_bias"]) and abs(float(row["width_bias"])) > width_thresh
        shift_flag = np.isfinite(row["center_bias"]) and abs(float(row["center_bias"])) > shift_thresh
        if width_flag and not shift_flag:
            labels.append("primarily over-coverage")
        elif shift_flag and not width_flag:
            labels.append("primarily shift")
        elif width_flag and shift_flag:
            labels.append("mixed")
        else:
            labels.append("no-clear-structure")
    out["failure_mode"] = labels
    shares = out["failure_mode"].value_counts(normalize=True, dropna=False).to_dict()
    return out, {str(k): float(v) for k, v in shares.items()}


def _assign_speed_bins(record_speed: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"record_id": record_speed.index.astype(str), "candidate_stride_time_sec": record_speed.to_numpy(dtype=float)})
    valid = base["candidate_stride_time_sec"].to_numpy(dtype=float)
    q1, q2 = np.nanquantile(valid, [1.0 / 3.0, 2.0 / 3.0])

    def to_bin(x: float) -> str:
        if x <= q1:
            return "fast_like"
        if x <= q2:
            return "mid_like"
        return "slow_like"

    base["speed_bin"] = [to_bin(float(x)) for x in base["candidate_stride_time_sec"]]
    return base


def _speed_bin_metric_rows(trial_df: pd.DataFrame, variant: str, speed_bins: pd.DataFrame, phase_metrics: pd.DataFrame) -> List[Dict[str, Any]]:
    merged = trial_df.merge(speed_bins, on="record_id", how="left")
    phase_subset = phase_metrics[phase_metrics["variant"] == variant][["record_id", "onset_bias", "offset_bias"]].copy()
    merged = merged.merge(phase_subset, on="record_id", how="left")
    rows: List[Dict[str, Any]] = []
    for speed_bin, sdf in merged.groupby("speed_bin", observed=False):
        if sdf.empty:
            continue
        stats = aggregate_metric_pair(
            sdf,
            f"{variant}_double_support_time_sec",
            "gold_double_support_time_sec",
            f"{variant}_double_support_time_sec",
        )
        rows.append(
            {
                "split_type": "speed_bin",
                "split_value": str(speed_bin),
                "variant": variant,
                "metric": "double_support",
                **stats,
                "mean_ds_fraction_bias": float(np.nanmean(sdf[f"{variant}_pred_ds_fraction"] - sdf["gold_ds_fraction"])),
                "mean_onset_bias": float(np.nanmean(sdf["onset_bias"])),
                "mean_offset_bias": float(np.nanmean(sdf["offset_bias"])),
                "n_records": int(len(sdf)),
            }
        )
    if merged["record_id"].map(_record_group).nunique() > 1:
        for group, sdf in merged.groupby(merged["record_id"].map(_record_group), observed=False):
            stats = aggregate_metric_pair(
                sdf,
                f"{variant}_double_support_time_sec",
                "gold_double_support_time_sec",
                f"{variant}_double_support_time_sec",
            )
            rows.append(
                {
                    "split_type": "record_group",
                    "split_value": str(group),
                    "variant": variant,
                    "metric": "double_support",
                    **stats,
                    "mean_ds_fraction_bias": float(np.nanmean(sdf[f"{variant}_pred_ds_fraction"] - sdf["gold_ds_fraction"])),
                    "mean_onset_bias": float(np.nanmean(sdf["onset_bias"])),
                    "mean_offset_bias": float(np.nanmean(sdf["offset_bias"])),
                    "n_records": int(len(sdf)),
                }
            )
    return rows


def _continuous_rows(sample_df: pd.DataFrame, trial_df: pd.DataFrame, variant: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    y = sample_df["gold_ds_label"].to_numpy(dtype=int)
    score = sample_df["pred_ds_score"].to_numpy(dtype=float)
    rows.append(
        {
            "variant": variant,
            "row_type": "summary",
            "sample_level_auroc": _binary_auc(y, score),
            "sample_level_average_precision": _average_precision(y, score),
            "trial_level_pearson_mean_score_vs_gold_fraction": safe_corr(
                trial_df[f"{variant}_pred_ds_fraction"], trial_df["gold_ds_fraction"]
            ),
            "trial_level_spearman_mean_score_vs_gold_fraction": _spearman_corr(
                trial_df[f"{variant}_pred_ds_fraction"], trial_df["gold_ds_fraction"]
            ),
            "mean_pred_score": float(np.nanmean(score)),
            "mean_gold_ds_label": float(np.nanmean(y)),
            "n_samples": int(len(sample_df)),
            "n_records": int(trial_df["record_id"].nunique()),
        }
    )
    rows.extend(_quantile_rows(score, y, variant))
    return rows


def _select_best_temporal(common_metrics_df: pd.DataFrame) -> str:
    sdf = common_metrics_df[
        (common_metrics_df["variant"].isin(["raw_cycle_temporal_cooccurrence_v3", "raw_cycle_cpc_v3"]))
        & (common_metrics_df["metric"] == "double_support")
    ].copy()
    if sdf.empty:
        return "raw_cycle_temporal_cooccurrence_v3"
    sdf = sdf.sort_values(["median_abs_rel_error_pct", "icc_2_1"], ascending=[True, False])
    return str(sdf["variant"].iloc[0])


def _make_decision(
    *,
    common_metrics_df: pd.DataFrame,
    full_metrics_df: pd.DataFrame,
    continuous_df: pd.DataFrame,
    phase_agg: Dict[str, Dict[str, float]],
    coverage_shares: Dict[str, Dict[str, float]],
    trial_intersection_summary: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    prior_full = full_metrics_df[
        (full_metrics_df["variant"] == PRIOR_VARIANT) & (full_metrics_df["metric"] == "double_support")
    ].iloc[0]
    prior_common = common_metrics_df[
        (common_metrics_df["variant"] == PRIOR_VARIANT) & (common_metrics_df["metric"] == "double_support")
    ].iloc[0]
    v3_legacy_common = common_metrics_df[
        (common_metrics_df["variant"] == "raw_cycle_contrastive_v1_legacy") & (common_metrics_df["metric"] == "double_support")
    ].iloc[0]

    best_temporal = _select_best_temporal(common_metrics_df)
    temporal_common = common_metrics_df[
        (common_metrics_df["variant"] == best_temporal) & (common_metrics_df["metric"] == "double_support")
    ].iloc[0]
    temporal_cont = continuous_df[
        (continuous_df["variant"] == best_temporal) & (continuous_df["row_type"] == "summary")
    ].iloc[0]
    temporal_phase = phase_agg.get(best_temporal, {})
    temporal_coverage = coverage_shares.get(best_temporal, {})

    full_gap_med = abs(float(v3_legacy_common["median_abs_rel_error_pct"]) - float(prior_full["median_abs_rel_error_pct"]))
    subset_drift_med = abs(float(prior_common["median_abs_rel_error_pct"]) - float(prior_full["median_abs_rel_error_pct"]))
    full_gap_icc = abs(float(v3_legacy_common["icc_2_1"]) - float(prior_full["icc_2_1"]))
    subset_drift_icc = abs(float(prior_common["icc_2_1"]) - float(prior_full["icc_2_1"]))

    drift_ratio_med = subset_drift_med / full_gap_med if full_gap_med > 1e-9 else 0.0
    drift_ratio_icc = subset_drift_icc / full_gap_icc if full_gap_icc > 1e-9 else 0.0
    overlap_ratio = float(trial_intersection_summary["n_overlap_trials"] / max(1, trial_intersection_summary["n_union_trials"]))

    repair_benchmark = (
        drift_ratio_med >= 0.50
        or drift_ratio_icc >= 0.50
        or overlap_ratio < 0.95
    )
    if repair_benchmark:
        return "Repair benchmark first", {
            "reason": "benchmark_drift",
            "drift_ratio_med": float(drift_ratio_med),
            "drift_ratio_icc": float(drift_ratio_icc),
            "overlap_ratio": float(overlap_ratio),
            "best_temporal_variant": best_temporal,
        }

    continuous_strong = (
        np.isfinite(temporal_cont["sample_level_auroc"])
        and float(temporal_cont["sample_level_auroc"]) >= 0.65
        and np.isfinite(temporal_cont["trial_level_pearson_mean_score_vs_gold_fraction"])
        and float(temporal_cont["trial_level_pearson_mean_score_vs_gold_fraction"]) >= 0.35
    )
    phase_reasonable = (
        np.isfinite(temporal_phase.get("mean_region_iou", float("nan")))
        and float(temporal_phase.get("mean_region_iou", float("nan"))) >= 0.30
        and np.isfinite(temporal_phase.get("mean_onset_bias", float("nan")))
        and abs(float(temporal_phase.get("mean_onset_bias", float("nan")))) <= 0.10
        and np.isfinite(temporal_phase.get("mean_offset_bias", float("nan")))
        and abs(float(temporal_phase.get("mean_offset_bias", float("nan")))) <= 0.10
    )
    overcoverage_dominant = float(temporal_coverage.get("primarily over-coverage", 0.0)) >= float(
        temporal_coverage.get("primarily shift", 0.0)
    )

    if continuous_strong and phase_reasonable and overcoverage_dominant:
        return "Proceed to Bottleneck 2", {
            "reason": "mapping_calibration_failure",
            "best_temporal_variant": best_temporal,
            "sample_level_auroc": float(temporal_cont["sample_level_auroc"]),
            "trial_level_pearson": float(temporal_cont["trial_level_pearson_mean_score_vs_gold_fraction"]),
            "mean_region_iou": float(temporal_phase.get("mean_region_iou", float("nan"))),
        }

    return "Reframe claim / representation ceiling", {
        "reason": "oracle_free_support_evidence_weak",
        "best_temporal_variant": best_temporal,
        "sample_level_auroc": float(temporal_cont["sample_level_auroc"]),
        "trial_level_pearson": float(temporal_cont["trial_level_pearson_mean_score_vs_gold_fraction"]),
        "mean_region_iou": float(temporal_phase.get("mean_region_iou", float("nan"))),
        "overcoverage_share": float(temporal_coverage.get("primarily over-coverage", 0.0)),
        "shift_share": float(temporal_coverage.get("primarily shift", 0.0)),
    }


def _write_summary(
    out_dir: Path,
    decision: str,
    decision_meta: Dict[str, Any],
    trial_intersection_summary: Dict[str, Any],
    common_metrics_df: pd.DataFrame,
    phase_agg: Dict[str, Dict[str, float]],
    coverage_shares: Dict[str, Dict[str, float]],
    continuous_df: pd.DataFrame,
) -> None:
    lines = [
        "# Post-V3 Diagnostic",
        "",
        "## Benchmark Reconciliation",
        "",
        f"- overlap trials: `{trial_intersection_summary['n_overlap_trials']}` / union `{trial_intersection_summary['n_union_trials']}`",
        f"- prior-best retained: `{trial_intersection_summary['n_prior_trials']}`",
        f"- v3 retained: `{trial_intersection_summary['n_v3_trials']}`",
        "",
        "| variant | DS median abs rel err (common subset) | DS ICC (common subset) |",
        "| --- | ---: | ---: |",
    ]
    for variant in ALL_VARIANTS:
        sdf = common_metrics_df[
            (common_metrics_df["variant"] == variant) & (common_metrics_df["metric"] == "double_support")
        ]
        if sdf.empty:
            continue
        row = sdf.iloc[0]
        lines.append(
            f"| {variant} | {row['median_abs_rel_error_pct']:.2f}% | {row['icc_2_1']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Phase Alignment",
            "",
        ]
    )
    for variant in ALL_VARIANTS:
        agg = phase_agg.get(variant, {})
        lines.append(
            f"- `{variant}`: IoU `{agg.get('mean_region_iou', float('nan')):.3f}`, onset bias `{agg.get('mean_onset_bias', float('nan')):.3f}`, offset bias `{agg.get('mean_offset_bias', float('nan')):.3f}`"
        )

    lines.extend(
        [
            "",
            "## Over-Coverage vs Boundary Shift",
            "",
        ]
    )
    for variant in ALL_VARIANTS:
        shares = coverage_shares.get(variant, {})
        lines.append(
            f"- `{variant}`: over-coverage `{shares.get('primarily over-coverage', 0.0):.2%}`, shift `{shares.get('primarily shift', 0.0):.2%}`, mixed `{shares.get('mixed', 0.0):.2%}`"
        )

    lines.extend(
        [
            "",
            "## Speed-Bin Diagnostics",
            "",
            "- See `speed_bin_diagnostics.csv` for tertile and record-group breakdowns.",
            "",
            "## Continuous Occupancy Evidence",
            "",
        ]
    )
    cont_summary = continuous_df[continuous_df["row_type"] == "summary"].copy()
    for _, row in cont_summary.iterrows():
        lines.append(
            f"- `{row['variant']}`: AUROC `{row['sample_level_auroc']:.3f}`, AP `{row['sample_level_average_precision']:.3f}`, trial Pearson `{row['trial_level_pearson_mean_score_vs_gold_fraction']:.3f}`, trial Spearman `{row['trial_level_spearman_mean_score_vs_gold_fraction']:.3f}`"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- final decision: `{decision}`",
            f"- reason: `{decision_meta.get('reason', 'n/a')}`",
        ]
    )
    for key, value in decision_meta.items():
        if key == "reason":
            continue
        if isinstance(value, float):
            lines.append(f"- {key}: `{value:.4f}`")
        else:
            lines.append(f"- {key}: `{value}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Post-V3 diagnostic analysis for zero-GT support-phase experiments.")
    p.add_argument(
        "--prior-dir",
        default=str(REPO_ROOT / "results" / "phase3" / "label_free_gait_representation" / "zero_gt_candidate1_ssl_full_20260415"),
    )
    p.add_argument(
        "--v3-dir",
        default=str(REPO_ROOT / "results" / "phase3" / "label_free_gait_representation_v3_temporal_full_20260416"),
    )
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    prior_dir = Path(args.prior_dir).expanduser().resolve()
    v3_dir = Path(args.v3_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (REPO_ROOT / "results" / "phase3" / f"post_v3_diagnostic_{_now_tag()}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_plot_dir = out_dir / "phase_alignment_plots"
    phase_plot_dir.mkdir(exist_ok=True)
    ba_dir = out_dir / "bland_altman_figures"
    ba_dir.mkdir(exist_ok=True)

    prior_module = _load_script_module(
        "phase3_label_free_gait_representation_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_label_free_gait_representation.py",
    )
    v3_module = _load_script_module(
        "phase3_label_free_gait_representation_v3_temporal_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_label_free_gait_representation_v3_temporal.py",
    )

    prior_artifacts = _json_load(prior_dir / "representation_artifacts.json")
    v3_artifacts = _json_load(v3_dir / "representation_artifacts.json")
    prior_args = SimpleNamespace(**prior_artifacts["args"])
    v3_args = SimpleNamespace(**v3_artifacts["args"])

    prior_eval_trials, prior_eval_samples, prior_qa = prior_module._load_eval_samples(
        Path(prior_args.eval_ground_truth_dir), prior_args
    )
    v3_eval_trials, v3_eval_samples, v3_qa = v3_module._load_eval_samples(
        Path(v3_args.eval_ground_truth_dir), v3_args
    )

    prior_sample_df, prior_trial_df, prior_meta = _build_variant_from_artifacts(
        module=prior_module,
        eval_samples=prior_eval_samples,
        artifact_dir=prior_dir,
        variant=PRIOR_VARIANT,
    )
    v3_variant_outputs = {}
    for variant in V3_VARIANTS:
        v3_variant_outputs[variant] = _build_variant_from_artifacts(
            module=v3_module,
            eval_samples=v3_eval_samples,
            artifact_dir=v3_dir,
            variant=variant,
        )

    trial_tables: Dict[str, pd.DataFrame] = {PRIOR_VARIANT: prior_trial_df}
    sample_tables: Dict[str, pd.DataFrame] = {PRIOR_VARIANT: prior_sample_df}
    variant_meta: Dict[str, Dict[str, Any]] = {PRIOR_VARIANT: prior_meta}
    for variant, (sample_df, trial_df, meta) in v3_variant_outputs.items():
        sample_tables[variant] = sample_df
        trial_tables[variant] = trial_df
        variant_meta[variant] = meta

    prior_records = set(prior_trial_df["record_id"].astype(str))
    v3_records = set(v3_variant_outputs["raw_cycle_contrastive_v1_legacy"][1]["record_id"].astype(str))
    overlap_records = sorted(prior_records & v3_records)
    union_records = sorted(prior_records | v3_records)

    trial_intersection = pd.DataFrame({"record_id": union_records})
    trial_intersection["in_prior"] = trial_intersection["record_id"].isin(prior_records)
    trial_intersection["in_v3"] = trial_intersection["record_id"].isin(v3_records)
    trial_intersection["record_group"] = trial_intersection["record_id"].map(_record_group)
    trial_intersection = trial_intersection.merge(
        _build_record_cycle_counts(prior_eval_samples, "prior"), on="record_id", how="left"
    )
    trial_intersection = trial_intersection.merge(
        _build_record_cycle_counts(v3_eval_samples, "v3"), on="record_id", how="left"
    )
    trial_intersection["candidate_cycle_diff"] = (
        trial_intersection["v3_n_candidate_cycles"] - trial_intersection["prior_n_candidate_cycles"]
    )
    trial_intersection["valid_sample_diff"] = (
        trial_intersection["v3_n_valid_samples"] - trial_intersection["prior_n_valid_samples"]
    )
    trial_intersection.to_csv(out_dir / "benchmark_reconciliation.csv", index=False)

    trial_intersection_summary = {
        "n_prior_trials": int(len(prior_records)),
        "n_v3_trials": int(len(v3_records)),
        "n_overlap_trials": int(len(overlap_records)),
        "n_union_trials": int(len(union_records)),
        "n_only_in_prior": int(len(prior_records - v3_records)),
        "n_only_in_v3": int(len(v3_records - prior_records)),
        "prior_qa": prior_qa,
        "v3_qa": v3_qa,
    }
    (out_dir / "trial_intersection_summary.json").write_text(
        json.dumps(trial_intersection_summary, indent=2), encoding="utf-8"
    )

    full_metric_rows: List[Dict[str, Any]] = []
    common_metric_rows: List[Dict[str, Any]] = []
    for variant, tdf in trial_tables.items():
        full_metric_rows.extend(_common_subset_metric_rows(tdf, variant, "full"))
        common_metric_rows.extend(
            _common_subset_metric_rows(
                tdf[tdf["record_id"].isin(overlap_records)].copy(),
                variant,
                "common_subset",
            )
        )
        plot_bland_altman(
            tdf[f"{variant}_double_support_time_sec"],
            tdf["gold_double_support_time_sec"],
            ba_dir / f"{variant}_double_support_time_sec.png",
            title=f"{variant}: double_support_time_sec",
            ylabel="Prediction - gold",
        )
        plot_bland_altman(
            tdf[f"{variant}_single_support_time_sec"],
            tdf["gold_single_support_time_sec"],
            ba_dir / f"{variant}_single_support_time_sec.png",
            title=f"{variant}: single_support_time_sec",
            ylabel="Prediction - gold",
        )
    full_metrics_df = pd.DataFrame(full_metric_rows)
    common_metrics_df = pd.DataFrame(common_metric_rows)

    phase_alignment_rows: List[pd.DataFrame] = []
    trial_phase_metric_rows: List[pd.DataFrame] = []
    phase_agg: Dict[str, Dict[str, float]] = {}
    coverage_rows: List[pd.DataFrame] = []
    coverage_shares: Dict[str, Dict[str, float]] = {}
    for variant, sample_df in sample_tables.items():
        sdf = sample_df[sample_df["record_id"].isin(overlap_records)].copy()
        dataset_profile, trial_phase_metrics, agg = _phase_alignment_rows(sdf, variant)
        phase_alignment_rows.append(dataset_profile)
        trial_phase_metric_rows.append(trial_phase_metrics)
        phase_agg[variant] = agg
        _plot_phase_alignment(
            phase_plot_dir / f"{variant}_phase_alignment.png",
            dataset_profile["phase"].to_numpy(dtype=float),
            dataset_profile["gold_ds_occupancy_rate"].to_numpy(dtype=float),
            dataset_profile["predicted_ds_occupancy_rate"].to_numpy(dtype=float),
            variant,
        )
        cov_df, shares = _coverage_shift_rows(trial_phase_metrics)
        coverage_rows.append(cov_df)
        coverage_shares[variant] = shares
    phase_alignment_df = pd.concat(phase_alignment_rows, ignore_index=True)
    trial_phase_metrics_df = pd.concat(trial_phase_metric_rows, ignore_index=True)
    coverage_shift_df = pd.concat(coverage_rows, ignore_index=True)
    phase_alignment_df.to_csv(out_dir / "phase_alignment_summary.csv", index=False)
    trial_phase_metrics_df.to_csv(out_dir / "phase_alignment_trial_profiles.csv", index=False)
    coverage_shift_df.to_csv(out_dir / "coverage_shift_summary.csv", index=False)

    speed_basis_series = (
        trial_tables["raw_cycle_contrastive_v1_legacy"]
        .set_index("record_id")
        .loc[overlap_records, "candidate_stride_time_sec"]
    )
    speed_bins = _assign_speed_bins(speed_basis_series)
    speed_rows: List[Dict[str, Any]] = []
    for variant in ALL_VARIANTS:
        speed_rows.extend(
            _speed_bin_metric_rows(
                trial_tables[variant][trial_tables[variant]["record_id"].isin(overlap_records)].copy(),
                variant,
                speed_bins,
                trial_phase_metrics_df,
            )
        )
    speed_diag_df = pd.DataFrame(speed_rows)
    speed_diag_df.to_csv(out_dir / "speed_bin_diagnostics.csv", index=False)

    continuous_rows: List[Dict[str, Any]] = []
    for variant in ALL_VARIANTS:
        continuous_rows.extend(
            _continuous_rows(
                sample_tables[variant][sample_tables[variant]["record_id"].isin(overlap_records)].copy(),
                trial_tables[variant][trial_tables[variant]["record_id"].isin(overlap_records)].copy(),
                variant,
            )
        )
    continuous_df = pd.DataFrame(continuous_rows)
    continuous_df.to_csv(out_dir / "continuous_occupancy_summary.csv", index=False)

    decision, decision_meta = _make_decision(
        common_metrics_df=common_metrics_df,
        full_metrics_df=full_metrics_df,
        continuous_df=continuous_df,
        phase_agg=phase_agg,
        coverage_shares=coverage_shares,
        trial_intersection_summary=trial_intersection_summary,
    )
    if decision not in DECISIONS:
        raise RuntimeError(f"Unexpected decision: {decision}")

    aggregate = {
        "prior_dir": str(prior_dir),
        "v3_dir": str(v3_dir),
        "trial_intersection_summary": trial_intersection_summary,
        "variant_meta": variant_meta,
        "metrics": {
            "full": full_metrics_df.to_dict(orient="records"),
            "common_subset": common_metrics_df.to_dict(orient="records"),
        },
        "phase_alignment_aggregate": phase_agg,
        "coverage_shift_shares": coverage_shares,
        "decision": {
            "final_decision": decision,
            **decision_meta,
        },
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(
        out_dir,
        decision,
        decision_meta,
        trial_intersection_summary,
        common_metrics_df,
        phase_agg,
        coverage_shares,
        continuous_df,
    )


if __name__ == "__main__":
    main()
