#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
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

from src.phase3_eval_utils import safe_corr  # noqa: E402


TEMPORAL_VARIANT = "raw_cycle_temporal_cooccurrence_v3"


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


def _build_model(v3_module: Any, cfg: Dict[str, Any]) -> Any:
    return v3_module.ContrastiveModel(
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


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg
        i = j
    return ranks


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
    return float((rank_sum_pos - (pos * (pos + 1) / 2.0)) / float(pos * neg))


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
    return float(np.sum((recall - recall_prev) * precision))


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return float("nan")
    return safe_corr(_rankdata_average(x[mask]), _rankdata_average(y[mask]))


def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x_shift = x - np.nanmax(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)


def _fit_phase_centroids(emb: np.ndarray, phase_index: np.ndarray, n_phase_bins: int) -> np.ndarray:
    centroids = np.zeros((n_phase_bins, emb.shape[1]), dtype=float)
    for p in range(n_phase_bins):
        mask = phase_index == p
        if np.any(mask):
            centroids[p] = np.mean(emb[mask], axis=0)
    return centroids


def _pca_basis(x: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    xc = x - mu
    _u, _s, vh = np.linalg.svd(xc, full_matrices=False)
    basis = vh[:rank].T.copy()
    return mu, basis


def _score_rows(
    sample_df: pd.DataFrame,
    score: np.ndarray,
    latent_source: str,
    score_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    y = sample_df["gold_ds_label"].to_numpy(dtype=int)
    phase = sample_df["phase"].to_numpy(dtype=float)
    per_trial = (
        pd.DataFrame(
            {
                "record_id": sample_df["record_id"].to_numpy(),
                "score": np.asarray(score, dtype=float),
                "gold_ds_label": y,
            }
        )
        .groupby("record_id", observed=False)
        .agg(mean_score=("score", "mean"), gold_ds_fraction=("gold_ds_label", "mean"))
        .reset_index()
    )
    summary = {
        "latent_source": latent_source,
        "score_name": score_name,
        "sample_level_auroc": _binary_auc(y, score),
        "sample_level_average_precision": _average_precision(y, score),
        "trial_level_pearson_mean_score_vs_gold_fraction": safe_corr(
            per_trial["mean_score"].to_numpy(dtype=float),
            per_trial["gold_ds_fraction"].to_numpy(dtype=float),
        ),
        "trial_level_spearman_mean_score_vs_gold_fraction": _spearman_corr(
            per_trial["mean_score"].to_numpy(dtype=float),
            per_trial["gold_ds_fraction"].to_numpy(dtype=float),
        ),
        "mean_score": float(np.nanmean(score)),
        "std_score": float(np.nanstd(score)),
        "n_samples": int(len(score)),
        "n_records": int(per_trial["record_id"].nunique()),
    }
    cal_rows: List[Dict[str, Any]] = []
    quantiles = np.quantile(score, np.linspace(0.0, 1.0, 11))
    for i in range(10):
        lo = quantiles[i]
        hi = quantiles[i + 1]
        if i == 9:
            mask = (score >= lo) & (score <= hi)
        else:
            mask = (score >= lo) & (score < hi)
        if not np.any(mask):
            continue
        cal_rows.append(
            {
                "latent_source": latent_source,
                "score_name": score_name,
                "bin_index": int(i),
                "score_lo": float(lo),
                "score_hi": float(hi),
                "mean_score": float(np.mean(score[mask])),
                "observed_ds_rate": float(np.mean(y[mask] == 1)),
                "mean_phase": float(np.mean(phase[mask])),
                "n_samples": int(np.sum(mask)),
            }
        )
    return summary, cal_rows


def _write_summary(out_dir: Path, score_df: pd.DataFrame) -> None:
    lines = [
        "# Bottleneck 3 Continuous Support Axis",
        "",
        "## Problem",
        "",
        "- This experiment asks whether the frozen temporal latent contains a usable continuous support-aware axis.",
        "- It does not fit a new DS/SS model; it only tests unsupervised continuous score candidates.",
        "",
        "## Results",
        "",
        "| latent source | score | sample AUROC | trial Pearson | trial Spearman |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for _, row in score_df.sort_values(["latent_source", "sample_level_auroc"], ascending=[True, False]).iterrows():
        lines.append(
            f"| {row['latent_source']} | {row['score_name']} | {row['sample_level_auroc']:.3f} | {row['trial_level_pearson_mean_score_vs_gold_fraction']:.3f} | {row['trial_level_spearman_mean_score_vs_gold_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `prototype_soft_score` is the existing soft 2-state score reference.",
            "- `phase_residual_norm` asks whether support information appears as deviation from the phase manifold.",
            "- `pc1_residual_abs` and `top2_residual_norm` ask whether a simple low-dimensional continuous axis exists after removing phase-average structure.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bottleneck 3 continuous support-axis diagnostic.")
    p.add_argument(
        "--v3-dir",
        default=str(REPO_ROOT / "results" / "phase3" / "label_free_gait_representation_v3_temporal_full_20260416"),
    )
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"bottleneck3_continuous_support_axis_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    v3_module = _load_script_module(
        "phase3_label_free_gait_representation_v3_temporal_b3_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_label_free_gait_representation_v3_temporal.py",
    )
    b2_module = _load_script_module(
        "phase3_bottleneck2_bridge_b3_mod",
        REPO_ROOT / "code" / "scripts" / "phase3_bottleneck2_bridge.py",
    )

    artifacts = _json_load(Path(args.v3_dir).expanduser().resolve() / "representation_artifacts.json")
    cfg_args = SimpleNamespace(**artifacts["args"])
    variant_cfg = artifacts["variants"][TEMPORAL_VARIANT]

    records, training_audit = v3_module._discover_walkrec_records(Path(cfg_args.walkrec_root), int(cfg_args.max_walkrec_records))
    train_sample_rows: List[Dict[str, Any]] = []
    for rec in records:
        t, channels, fs = v3_module._load_walkrec_record(rec)
        _crows, srows = v3_module._cycle_rows_for_signal(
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
        train_sample_rows.extend(srows)
    train_samples = pd.DataFrame(train_sample_rows)
    _eval_trials, eval_samples, eval_qa = v3_module._load_eval_samples(Path(cfg_args.eval_ground_truth_dir), cfg_args)

    model = _build_model(v3_module, variant_cfg)
    train_emb_base = v3_module._embed(model, train_samples)
    eval_emb_base = v3_module._embed(model, eval_samples)

    placements = train_samples["placement"].to_numpy(dtype=str)
    nuisance_rank = min(max(len(pd.unique(placements)) - 1, 0), 2)
    nuisance_model = b2_module._fit_nuisance_projection(train_emb_base, placements, nuisance_rank)
    train_emb_proj = b2_module._apply_nuisance_projection(train_emb_base, nuisance_model)
    eval_emb_proj = b2_module._apply_nuisance_projection(eval_emb_base, nuisance_model)

    train_phase = train_samples["phase_index"].to_numpy(dtype=int)
    eval_phase = eval_samples["phase_index"].to_numpy(dtype=int)
    phase_bins = int(cfg_args.phase_bins)

    score_rows: List[Dict[str, Any]] = []
    calibration_rows: List[Dict[str, Any]] = []
    phase_axis_rows: List[Dict[str, Any]] = []

    for latent_source, train_emb, eval_emb in [
        ("temporal_baseline", train_emb_base, eval_emb_base),
        ("temporal_nuisance_projected", train_emb_proj, eval_emb_proj),
    ]:
        centers = b2_module._fit_kmeans(train_emb, 2, int(getattr(cfg_args, "seed", 0)))
        train_labels = v3_module._kmeans_predict(train_emb, centers)
        ds_proto = int(v3_module._choose_ds_like_by_prior(train_labels))
        eval_dist = np.sum((eval_emb[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        eval_probs = _softmax(-eval_dist, axis=1)
        score_summ, cal_rows = _score_rows(eval_samples, eval_probs[:, ds_proto], latent_source, "prototype_soft_score")
        score_rows.append(score_summ)
        calibration_rows.extend(cal_rows)

        phase_centroids = _fit_phase_centroids(train_emb, train_phase, phase_bins)
        train_resid = train_emb - phase_centroids[train_phase]
        eval_resid = eval_emb - phase_centroids[eval_phase]
        resid_norm = np.linalg.norm(eval_resid, axis=1)
        score_summ, cal_rows = _score_rows(eval_samples, resid_norm, latent_source, "phase_residual_norm")
        score_rows.append(score_summ)
        calibration_rows.extend(cal_rows)

        mu, basis = _pca_basis(train_resid, rank=2)
        pc1_abs = np.abs((eval_resid - mu) @ basis[:, 0])
        score_summ, cal_rows = _score_rows(eval_samples, pc1_abs, latent_source, "pc1_residual_abs")
        score_rows.append(score_summ)
        calibration_rows.extend(cal_rows)

        top2_norm = np.linalg.norm((eval_resid - mu) @ basis, axis=1)
        score_summ, cal_rows = _score_rows(eval_samples, top2_norm, latent_source, "top2_residual_norm")
        score_rows.append(score_summ)
        calibration_rows.extend(cal_rows)

        phase_axis_rows.extend(
            [
                {
                    "latent_source": latent_source,
                    "metric": "mean_train_residual_norm",
                    "value": float(np.mean(np.linalg.norm(train_resid, axis=1))),
                },
                {
                    "latent_source": latent_source,
                    "metric": "mean_eval_residual_norm",
                    "value": float(np.mean(np.linalg.norm(eval_resid, axis=1))),
                },
                {
                    "latent_source": latent_source,
                    "metric": "phase_centroid_variance",
                    "value": float(np.mean(np.var(phase_centroids, axis=0))),
                },
            ]
        )

    score_df = pd.DataFrame(score_rows)
    calibration_df = pd.DataFrame(calibration_rows)
    axis_df = pd.DataFrame(phase_axis_rows)
    score_df.to_csv(out_dir / "score_summary.csv", index=False)
    calibration_df.to_csv(out_dir / "score_calibration.csv", index=False)
    axis_df.to_csv(out_dir / "phase_axis_summary.csv", index=False)
    (out_dir / "training_data_audit.json").write_text(json.dumps(training_audit, indent=2), encoding="utf-8")
    aggregate = {
        "eval_qa": eval_qa,
        "score_summary": score_df.to_dict(orient="records"),
        "phase_axis_summary": axis_df.to_dict(orient="records"),
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, score_df)


if __name__ == "__main__":
    main()
