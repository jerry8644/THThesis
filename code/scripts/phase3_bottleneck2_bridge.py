#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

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

from src.phase3_eval_utils import aggregate_metric_pair, plot_bland_altman, safe_corr  # noqa: E402


TEMPORAL_VARIANT = "raw_cycle_temporal_cooccurrence_v3"
CPC_VARIANT = "raw_cycle_cpc_v3"
MAIN_ARMS = [
    "temporal_frozen_baseline",
    "temporal_frozen_nuisance_projected",
    "temporal_frozen_nuisance_projected_plus_scale",
]
SENSITIVITY_ARMS = [
    "cpc_frozen_baseline",
    "cpc_frozen_nuisance_projected",
]
ALL_ARMS = [*MAIN_ARMS, *SENSITIVITY_ARMS]
DECISIONS = [
    "Bridge supports Bottleneck 2",
    "Bridge weakly helps but does not rescue DS/SS",
    "Bridge does not help",
]


@dataclass
class LoadedVariant:
    name: str
    model: Any
    centers: np.ndarray
    train_emb: np.ndarray
    train_labels: np.ndarray
    eval_emb: np.ndarray


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_load(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_script_module(module_name: str, path: Path):
    os.environ["THESIS_VENV_REEXEC"] = "1"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x_shift = x - np.nanmax(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)


def _build_model(module: Any, cfg: Dict[str, Any]) -> Any:
    return module.ContrastiveModel(
        feature_cols=list(cfg["feature_cols"]),
        mean=np.asarray(cfg["mean"], dtype=float),
        std=np.asarray(cfg["std"], dtype=float),
        w1=np.asarray(cfg["w1"], dtype=float),
        b1=np.asarray(cfg["b1"], dtype=float),
        w2=np.asarray(cfg["w2"], dtype=float),
        b2=np.asarray(cfg["b2"], dtype=float),
        wp=np.asarray(cfg["wp"], dtype=float),
        bp=np.asarray(cfg["bp"], dtype=float),
    )


def _sample_base_df(eval_samples: pd.DataFrame) -> pd.DataFrame:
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
    sample_df["record_group"] = sample_df["record_id"].map(lambda x: str(x).split("_")[0])
    return sample_df


def _placement_probe_stats(emb: np.ndarray, placements: np.ndarray) -> Dict[str, float]:
    place_df = pd.DataFrame({"placement": placements.astype(str)})
    centroids = []
    labels = []
    for placement, idx in place_df.groupby("placement", observed=False).groups.items():
        vec = np.mean(emb[np.asarray(list(idx), dtype=int)], axis=0)
        centroids.append(vec)
        labels.append(str(placement))
    if not centroids:
        return {
            "n_placements": 0,
            "centroid_spread_mean": float("nan"),
            "centroid_spread_max": float("nan"),
            "nearest_centroid_probe_accuracy": float("nan"),
        }
    centers = np.vstack(centroids)
    if len(centers) == 1:
        return {
            "n_placements": 1,
            "centroid_spread_mean": 0.0,
            "centroid_spread_max": 0.0,
            "nearest_centroid_probe_accuracy": 1.0,
        }
    dmat = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2))
    tri = dmat[np.triu_indices(len(centers), k=1)]
    sample_dist = np.sqrt(np.sum((emb[:, None, :] - centers[None, :, :]) ** 2, axis=2))
    pred = np.argmin(sample_dist, axis=1)
    truth = np.asarray([labels.index(str(p)) for p in placements], dtype=int)
    acc = float(np.mean(pred == truth))
    balanced_acc = float(np.mean([(pred[truth == i] == i).mean() for i in range(len(labels))]))
    return {
        "n_placements": int(len(labels)),
        "centroid_spread_mean": float(np.mean(tri)),
        "centroid_spread_max": float(np.max(tri)),
        "nearest_centroid_probe_accuracy": acc,
        "balanced_nearest_centroid_probe_accuracy": balanced_acc,
    }


def _fit_nuisance_projection(emb: np.ndarray, placements: np.ndarray, rank: int) -> Dict[str, Any]:
    placements = placements.astype(str)
    mu = np.mean(emb, axis=0)
    unique = sorted(pd.unique(placements).tolist())
    if len(unique) <= 1 or rank <= 0:
        return {
            "mean": mu,
            "basis": np.zeros((emb.shape[1], 0), dtype=float),
            "rank": 0,
            "retained_variance_fraction": 1.0,
        }
    centroid_rows = []
    for placement in unique:
        centroid_rows.append(np.mean(emb[placements == placement], axis=0) - mu)
    centroid_mat = np.vstack(centroid_rows)
    _u, s, vh = np.linalg.svd(centroid_mat, full_matrices=False)
    r = int(max(0, min(rank, vh.shape[0])))
    basis = vh[:r].T.copy()
    total = float(np.sum(s**2))
    removed = float(np.sum(s[:r] ** 2))
    retained = 1.0 - (removed / total) if total > 1e-12 else 1.0
    return {
        "mean": mu,
        "basis": basis,
        "rank": r,
        "retained_variance_fraction": float(retained),
    }


def _apply_nuisance_projection(emb: np.ndarray, model: Dict[str, Any]) -> np.ndarray:
    basis = np.asarray(model["basis"], dtype=float)
    mean = np.asarray(model["mean"], dtype=float)
    if basis.size == 0:
        return emb.copy()
    centered = emb - mean
    projected = centered - centered @ basis @ basis.T
    return projected + mean


def _fit_scale_bridge(emb: np.ndarray, cycle_duration: np.ndarray, cycle_rms: np.ndarray) -> Dict[str, Any]:
    cov = np.column_stack(
        [
            np.asarray(cycle_duration, dtype=float),
            np.asarray(cycle_rms, dtype=float),
            np.linalg.norm(emb, axis=1),
        ]
    )
    mean = np.mean(cov, axis=0)
    std = np.std(cov, axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    xs = (cov - mean) / std
    y = np.linalg.norm(emb, axis=1)
    design = np.column_stack([np.ones(len(xs)), xs])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    target_norm = float(np.mean(y))
    return {
        "cov_mean": mean,
        "cov_std": std,
        "coef": coef,
        "target_norm": target_norm,
    }


def _apply_scale_bridge(emb: np.ndarray, cycle_duration: np.ndarray, cycle_rms: np.ndarray, model: Dict[str, Any]) -> np.ndarray:
    cov = np.column_stack(
        [
            np.asarray(cycle_duration, dtype=float),
            np.asarray(cycle_rms, dtype=float),
            np.linalg.norm(emb, axis=1),
        ]
    )
    xs = (cov - np.asarray(model["cov_mean"], dtype=float)) / np.asarray(model["cov_std"], dtype=float)
    design = np.column_stack([np.ones(len(xs)), xs])
    pred_norm = design @ np.asarray(model["coef"], dtype=float)
    pred_norm = np.clip(pred_norm, 1e-6, np.inf)
    scale = np.clip(float(model["target_norm"]) / pred_norm, 0.67, 1.50)
    return emb * scale[:, None]


def _fit_kmeans(x: np.ndarray, k: int, seed: int, max_iter: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(max_iter):
        dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dist, axis=1)
        new = centers.copy()
        for j in range(k):
            if np.any(labels == j):
                new[j] = np.mean(x[labels == j], axis=0)
        if np.allclose(new, centers):
            break
        centers = new
    return centers.astype(float)


def _variant_output(
    *,
    post_module: Any,
    arm_name: str,
    eval_samples: pd.DataFrame,
    eval_emb: np.ndarray,
    train_emb: np.ndarray,
    centers: np.ndarray,
    ds_proto: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    labels = np.argmin(np.sum((eval_emb[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
    dists = np.sum((eval_emb[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    probs = _softmax(-dists, axis=1)
    sample_df = _sample_base_df(eval_samples)
    sample_df["variant"] = arm_name
    sample_df["pred_ds_label"] = (labels == ds_proto).astype(int)
    sample_df["pred_ds_score"] = probs[:, ds_proto].astype(float)
    sample_df["pred_ds_distance"] = dists[:, ds_proto].astype(float)
    sample_df["pred_proto"] = labels.astype(int)
    trial_df = post_module._build_trial_predictions(sample_df, arm_name)
    meta = {
        "variant": arm_name,
        "prototype_ds_prior": int(ds_proto),
        "n_eval_samples": int(len(sample_df)),
        "n_eval_records": int(sample_df["record_id"].nunique()),
        "train_ds_rate_proxy": float(np.mean(np.argmin(np.sum((train_emb[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1) == ds_proto)),
    }
    return sample_df, trial_df, meta


def _headline_rows(trial_df: pd.DataFrame, variant: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metric, metric_name in [
        ("double_support_time_sec", "double_support"),
        ("single_support_time_sec", "single_support"),
    ]:
        stats = aggregate_metric_pair(
            trial_df,
            f"{variant}_{metric}",
            f"gold_{metric}",
            f"{variant}_{metric}",
        )
        rows.append({"variant": variant, "metric": metric_name, **stats})
    return rows


def _decision(summary_rows: pd.DataFrame, continuous_df: pd.DataFrame, phase_agg: Dict[str, Dict[str, float]]) -> Tuple[str, Dict[str, Any]]:
    baseline = summary_rows[
        (summary_rows["variant"] == "temporal_frozen_baseline") & (summary_rows["metric"] == "double_support")
    ].iloc[0]
    candidates = summary_rows[
        (summary_rows["variant"].isin(["temporal_frozen_nuisance_projected", "temporal_frozen_nuisance_projected_plus_scale"]))
        & (summary_rows["metric"] == "double_support")
    ].copy()
    candidates = candidates.sort_values(["median_abs_rel_error_pct", "icc_2_1"], ascending=[True, False])
    best = candidates.iloc[0]
    best_name = str(best["variant"])
    cont_base = continuous_df[
        (continuous_df["variant"] == "temporal_frozen_baseline") & (continuous_df["row_type"] == "summary")
    ].iloc[0]
    cont_best = continuous_df[
        (continuous_df["variant"] == best_name) & (continuous_df["row_type"] == "summary")
    ].iloc[0]
    phase_base = phase_agg["temporal_frozen_baseline"]
    phase_best = phase_agg[best_name]

    primary_pass = (
        float(best["icc_2_1"]) > float(baseline["icc_2_1"])
        and float(cont_best["trial_level_pearson_mean_score_vs_gold_fraction"])
        > float(cont_base["trial_level_pearson_mean_score_vs_gold_fraction"])
        and float(cont_best["sample_level_auroc"]) >= float(cont_base["sample_level_auroc"]) - 0.02
        and float(phase_best["mean_region_iou"]) >= float(phase_base["mean_region_iou"]) - 0.02
    )
    secondary_help = (
        float(best["median_abs_rel_error_pct"]) < float(baseline["median_abs_rel_error_pct"])
        or float(best["icc_2_1"]) > float(baseline["icc_2_1"])
        or float(cont_best["trial_level_pearson_mean_score_vs_gold_fraction"])
        > float(cont_base["trial_level_pearson_mean_score_vs_gold_fraction"])
    )
    meta = {
        "best_bridge_arm": best_name,
        "baseline_ds_median_abs_rel_error_pct": float(baseline["median_abs_rel_error_pct"]),
        "best_bridge_ds_median_abs_rel_error_pct": float(best["median_abs_rel_error_pct"]),
        "baseline_ds_icc": float(baseline["icc_2_1"]),
        "best_bridge_ds_icc": float(best["icc_2_1"]),
        "baseline_trial_pearson": float(cont_base["trial_level_pearson_mean_score_vs_gold_fraction"]),
        "best_bridge_trial_pearson": float(cont_best["trial_level_pearson_mean_score_vs_gold_fraction"]),
        "baseline_sample_auroc": float(cont_base["sample_level_auroc"]),
        "best_bridge_sample_auroc": float(cont_best["sample_level_auroc"]),
        "baseline_phase_iou": float(phase_base["mean_region_iou"]),
        "best_bridge_phase_iou": float(phase_best["mean_region_iou"]),
    }
    if primary_pass:
        return "Bridge supports Bottleneck 2", meta
    if secondary_help:
        return "Bridge weakly helps but does not rescue DS/SS", meta
    return "Bridge does not help", meta


def _write_summary(
    out_dir: Path,
    decision: str,
    decision_meta: Dict[str, Any],
    walkrec_probe_df: pd.DataFrame,
    headline_df: pd.DataFrame,
    continuous_df: pd.DataFrame,
    phase_agg: Dict[str, Dict[str, float]],
) -> None:
    lines = [
        "# Bottleneck 2 Bridge",
        "",
        "## Claim Boundary",
        "",
        "- This is a nuisance-robust bridge on frozen temporal latent, not a new DS/SS estimator.",
        "- Candidate 1 remains only a cycle anchor; no DS/SS supervision is used in bridge fitting.",
        "- DS/SS remains a diagnostic/control target.",
        "",
        "## Bridge Design",
        "",
        "- Main frontend: `raw_cycle_temporal_cooccurrence_v3`",
        "- Sensitivity frontend: `raw_cycle_cpc_v3`",
        "- Bridge arms: frozen baseline, nuisance-projected, nuisance-projected-plus-scale",
        "",
        "## Baseline vs Bridge",
        "",
        "| variant | DS median abs rel err | DS ICC | SS median abs rel err | SS ICC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant in MAIN_ARMS:
        ds = headline_df[(headline_df["variant"] == variant) & (headline_df["metric"] == "double_support")].iloc[0]
        ss = headline_df[(headline_df["variant"] == variant) & (headline_df["metric"] == "single_support")].iloc[0]
        lines.append(
            f"| {variant} | {ds['median_abs_rel_error_pct']:.2f}% | {ds['icc_2_1']:.3f} | {ss['median_abs_rel_error_pct']:.2f}% | {ss['icc_2_1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Placement/Domain Nuisance Evidence",
            "",
        ]
    )
    for _, row in walkrec_probe_df.iterrows():
        lines.append(
            f"- `{row['variant']}`: probe acc `{row['nearest_centroid_probe_accuracy']:.3f}`, balanced probe acc `{row['balanced_nearest_centroid_probe_accuracy']:.3f}`, centroid spread mean `{row['centroid_spread_mean']:.3f}`"
        )
    lines.extend(
        [
            "",
            "## Clinical DS/SS Diagnostics",
            "",
        ]
    )
    cont = continuous_df[continuous_df["row_type"] == "summary"].copy()
    for _, row in cont[cont["variant"].isin(MAIN_ARMS)].iterrows():
        phase = phase_agg[str(row["variant"])]
        lines.append(
            f"- `{row['variant']}`: AUROC `{row['sample_level_auroc']:.3f}`, trial Pearson `{row['trial_level_pearson_mean_score_vs_gold_fraction']:.3f}`, phase IoU `{phase['mean_region_iou']:.3f}`"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- final decision: `{decision}`",
        ]
    )
    for key, value in decision_meta.items():
        if isinstance(value, float):
            lines.append(f"- {key}: `{value:.4f}`")
        else:
            lines.append(f"- {key}: `{value}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bottleneck 2 bridge on frozen V3 temporal latent.")
    p.add_argument(
        "--v3-dir",
        default=str(REPO_ROOT / "results" / "phase3" / "label_free_gait_representation_v3_temporal_full_20260416"),
    )
    p.add_argument("--output-dir", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nuisance-rank", type=int, default=-1)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    v3_dir = Path(args.v3_dir).expanduser().resolve()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (REPO_ROOT / "results" / "phase3" / f"bottleneck2_bridge_{_now_tag()}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ba_dir = out_dir / "bland_altman_figures"
    ba_dir.mkdir(exist_ok=True)

    v3_module = _load_script_module(
        "phase3_label_free_gait_representation_v3_temporal_bridge_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_label_free_gait_representation_v3_temporal.py",
    )
    post_module = _load_script_module(
        "phase3_post_v3_diagnostic_bridge_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_post_v3_diagnostic.py",
    )

    artifacts = _json_load(v3_dir / "representation_artifacts.json")
    cfg_args = SimpleNamespace(**artifacts["args"])

    records, training_audit = v3_module._discover_walkrec_records(Path(cfg_args.walkrec_root), int(cfg_args.max_walkrec_records))
    train_cycle_rows: List[Dict[str, Any]] = []
    train_sample_rows: List[Dict[str, Any]] = []
    for rec in records:
        t, channels, fs = v3_module._load_walkrec_record(rec)
        crows, srows = v3_module._cycle_rows_for_signal(
            record_id=rec.record_id,
            placement=rec.placement,
            subject=rec.subject,
            t=t,
            channels=channels,
            fs=fs,
            phase_bins=int(cfg_args.phase_bins),
            min_sep_sec=float(cfg_args.min_sep_sec),
            band_low=float(cfg_args.band_low),
            band_high=float(cfg_args.band_high),
            max_cycles_per_record=int(cfg_args.max_cycles_per_record),
        )
        train_cycle_rows.extend(crows)
        train_sample_rows.extend(srows)
    train_samples = pd.DataFrame(train_sample_rows)
    if train_samples.empty:
        raise RuntimeError("No WalkRec samples rebuilt for bridge.")

    _eval_trials, eval_samples, eval_qa = v3_module._load_eval_samples(Path(cfg_args.eval_ground_truth_dir), cfg_args)
    if eval_samples.empty:
        raise RuntimeError("No clinical eval samples available for bridge.")

    (out_dir / "training_data_audit.json").write_text(json.dumps(training_audit, indent=2), encoding="utf-8")

    loaded: Dict[str, LoadedVariant] = {}
    for variant in [TEMPORAL_VARIANT, CPC_VARIANT]:
        cfg = artifacts["variants"][variant]
        model = _build_model(v3_module, cfg)
        train_emb = v3_module._embed(model, train_samples)
        train_labels = v3_module._kmeans_predict(train_emb, np.asarray(cfg["centers"], dtype=float))
        eval_emb = v3_module._embed(model, eval_samples)
        loaded[variant] = LoadedVariant(
            name=variant,
            model=model,
            centers=np.asarray(cfg["centers"], dtype=float),
            train_emb=train_emb,
            train_labels=train_labels,
            eval_emb=eval_emb,
        )

    nuisance_rows: List[Dict[str, Any]] = []
    latent_rows: List[Dict[str, Any]] = []
    all_trial_frames: List[pd.DataFrame] = []
    all_sample_frames: List[pd.DataFrame] = []
    headline_rows: List[Dict[str, Any]] = []
    phase_alignment_rows: List[pd.DataFrame] = []
    coverage_rows: List[pd.DataFrame] = []
    continuous_rows: List[Dict[str, Any]] = []
    phase_agg: Dict[str, Dict[str, float]] = {}

    for variant, arm_names in [
        (TEMPORAL_VARIANT, MAIN_ARMS),
        (CPC_VARIANT, SENSITIVITY_ARMS),
    ]:
        lv = loaded[variant]
        placements = train_samples["placement"].to_numpy(dtype=str)
        before_stats = _placement_probe_stats(lv.train_emb, placements)
        rank = int(args.nuisance_rank if int(args.nuisance_rank) >= 0 else min(max(len(pd.unique(placements)) - 1, 0), 2))
        nuisance_model = _fit_nuisance_projection(lv.train_emb, placements, rank)
        train_proj = _apply_nuisance_projection(lv.train_emb, nuisance_model)
        eval_proj = _apply_nuisance_projection(lv.eval_emb, nuisance_model)
        after_stats = _placement_probe_stats(train_proj, placements)
        scale_model = _fit_scale_bridge(
            train_proj,
            train_samples["cycle_duration_sec"].to_numpy(dtype=float),
            train_samples["cycle_rms"].to_numpy(dtype=float),
        )
        train_proj_scale = _apply_scale_bridge(
            train_proj,
            train_samples["cycle_duration_sec"].to_numpy(dtype=float),
            train_samples["cycle_rms"].to_numpy(dtype=float),
            scale_model,
        )
        eval_proj_scale = _apply_scale_bridge(
            eval_proj,
            eval_samples["cycle_duration_sec"].to_numpy(dtype=float),
            eval_samples["cycle_rms"].to_numpy(dtype=float),
            scale_model,
        )

        nuisance_rows.extend(
            [
                {"variant": arm_names[0], "stage": "before_bridge", **before_stats},
                {"variant": arm_names[1], "stage": "after_projection", **after_stats},
            ]
        )
        latent_rows.extend(
            [
                {
                    "variant": arm_names[0],
                    "latent_dimension": int(lv.train_emb.shape[1]),
                    "removed_nuisance_rank": 0,
                    "retained_variance_fraction": 1.0,
                    "train_cycle_duration_corr": float(safe_corr(np.linalg.norm(lv.train_emb, axis=1), train_samples["cycle_duration_sec"])),
                    "train_cycle_rms_corr": float(safe_corr(np.linalg.norm(lv.train_emb, axis=1), train_samples["cycle_rms"])),
                },
                {
                    "variant": arm_names[1],
                    "latent_dimension": int(train_proj.shape[1]),
                    "removed_nuisance_rank": int(nuisance_model["rank"]),
                    "retained_variance_fraction": float(nuisance_model["retained_variance_fraction"]),
                    "train_cycle_duration_corr": float(safe_corr(np.linalg.norm(train_proj, axis=1), train_samples["cycle_duration_sec"])),
                    "train_cycle_rms_corr": float(safe_corr(np.linalg.norm(train_proj, axis=1), train_samples["cycle_rms"])),
                },
            ]
        )
        if len(arm_names) == 3:
            nuisance_rows.append(
                {"variant": arm_names[2], "stage": "after_projection_plus_scale", **_placement_probe_stats(train_proj_scale, placements)}
            )
            latent_rows.append(
                {
                    "variant": arm_names[2],
                    "latent_dimension": int(train_proj_scale.shape[1]),
                    "removed_nuisance_rank": int(nuisance_model["rank"]),
                    "retained_variance_fraction": float(nuisance_model["retained_variance_fraction"]),
                    "train_cycle_duration_corr": float(safe_corr(np.linalg.norm(train_proj_scale, axis=1), train_samples["cycle_duration_sec"])),
                    "train_cycle_rms_corr": float(safe_corr(np.linalg.norm(train_proj_scale, axis=1), train_samples["cycle_rms"])),
                }
            )

        arm_specs: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]] = []
        arm_specs.append(
            (
                arm_names[0],
                lv.train_emb,
                lv.eval_emb,
                lv.centers,
                int(v3_module._choose_ds_like_by_prior(lv.train_labels)),
            )
        )
        proj_centers = _fit_kmeans(train_proj, 2, int(args.seed))
        proj_labels = v3_module._kmeans_predict(train_proj, proj_centers)
        arm_specs.append(
            (
                arm_names[1],
                train_proj,
                eval_proj,
                proj_centers,
                int(v3_module._choose_ds_like_by_prior(proj_labels)),
            )
        )
        if len(arm_names) == 3:
            scale_centers = _fit_kmeans(train_proj_scale, 2, int(args.seed))
            scale_labels = v3_module._kmeans_predict(train_proj_scale, scale_centers)
            arm_specs.append(
                (
                    arm_names[2],
                    train_proj_scale,
                    eval_proj_scale,
                    scale_centers,
                    int(v3_module._choose_ds_like_by_prior(scale_labels)),
                )
            )

        for arm_name, train_arm, eval_arm, centers, ds_proto in arm_specs:
            sample_df, trial_df, _meta = _variant_output(
                post_module=post_module,
                arm_name=arm_name,
                eval_samples=eval_samples,
                eval_emb=eval_arm,
                train_emb=train_arm,
                centers=centers,
                ds_proto=ds_proto,
            )
            all_sample_frames.append(sample_df)
            all_trial_frames.append(trial_df)
            if arm_name in MAIN_ARMS:
                headline_rows.extend(_headline_rows(trial_df, arm_name))
            profile_df, trial_phase_metrics, agg = post_module._phase_alignment_rows(sample_df, arm_name)
            phase_alignment_rows.append(profile_df)
            coverage_df, _shares = post_module._coverage_shift_rows(trial_phase_metrics)
            coverage_rows.append(coverage_df)
            phase_agg[arm_name] = agg
            continuous_rows.extend(post_module._continuous_rows(sample_df, trial_df, arm_name))
            plot_bland_altman(
                trial_df[f"{arm_name}_double_support_time_sec"],
                trial_df["gold_double_support_time_sec"],
                ba_dir / f"{arm_name}_double_support_time_sec.png",
                title=f"{arm_name}: double_support_time_sec",
                ylabel="Prediction - gold",
            )
            plot_bland_altman(
                trial_df[f"{arm_name}_single_support_time_sec"],
                trial_df["gold_single_support_time_sec"],
                ba_dir / f"{arm_name}_single_support_time_sec.png",
                title=f"{arm_name}: single_support_time_sec",
                ylabel="Prediction - gold",
            )

    headline_df = pd.DataFrame(headline_rows)
    all_trial_df = None
    for df in all_trial_frames:
        key_cols = ["record_id", "gold_double_support_time_sec", "gold_single_support_time_sec", "gold_ds_fraction", "candidate_stride_time_sec"]
        cur = df.copy()
        variant_cols = [c for c in cur.columns if c not in key_cols and c.startswith(tuple(ALL_ARMS))]
        keep = key_cols + variant_cols
        cur = cur[keep]
        if all_trial_df is None:
            all_trial_df = cur
        else:
            all_trial_df = all_trial_df.merge(cur, on=key_cols, how="outer")
    if all_trial_df is None:
        raise RuntimeError("No bridge trial outputs produced.")

    all_sample_df = pd.concat(all_sample_frames, ignore_index=True)
    nuisance_df = pd.DataFrame(nuisance_rows)
    latent_df = pd.DataFrame(latent_rows)
    phase_alignment_df = pd.concat(phase_alignment_rows, ignore_index=True)
    coverage_df = pd.concat(coverage_rows, ignore_index=True)
    continuous_df = pd.DataFrame(continuous_rows)
    decision, decision_meta = _decision(headline_df, continuous_df, phase_agg)

    headline_df.to_csv(out_dir / "headline_agreement_summary.csv", index=False)
    all_trial_df.to_csv(out_dir / "eval_per_trial_results.csv", index=False)
    all_sample_df.to_csv(out_dir / "eval_sample_state_summary.csv", index=False)
    nuisance_df.to_csv(out_dir / "walkrec_nuisance_probe_summary.csv", index=False)
    latent_df.to_csv(out_dir / "latent_bridge_summary.csv", index=False)
    phase_alignment_df.to_csv(out_dir / "phase_alignment_summary.csv", index=False)
    coverage_df.to_csv(out_dir / "coverage_shift_summary.csv", index=False)
    continuous_df.to_csv(out_dir / "continuous_occupancy_summary.csv", index=False)

    aggregate = {
        "decision": decision,
        "decision_meta": decision_meta,
        "main_headline": headline_df.to_dict(orient="records"),
        "nuisance_probe": nuisance_df.to_dict(orient="records"),
        "latent_bridge": latent_df.to_dict(orient="records"),
        "eval_qa": eval_qa,
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, decision, decision_meta, nuisance_df, headline_df, continuous_df, phase_agg)


if __name__ == "__main__":
    main()
