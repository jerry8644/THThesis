#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    assess_time_series_quality,
    error_metrics,
    plot_bland_altman,
    summarize_qa,
)
from src.phase3_event_proxies import bandpass, demean_and_scale, proxy_derivative_phase_events  # noqa: E402
from src.support_search_common import (  # noqa: E402
    finite_sorted_times,
    interval_overlap_duration,
    interval_union_duration,
    reconstruct_support_events,
    stride_windows_from_events,
    support_flags_on_grid,
    support_stats_for_windows,
)


FORBIDDEN_TRAIN_PATTERNS = ["@GT", "@GTBinary", "@main_GT", "leftFoot", "rightFoot"]
LEGACY_VARIANTS = [
    "legacy_raw_cycle_contrastive_2state",
    "legacy_candidate1_assisted_contrastive_2state",
]
HEADLINE_VARIANTS = LEGACY_VARIANTS + ["raw_cycle_contrastive_4state_constrained"]
STATE_NAMES = ["state_0", "state_1", "state_2", "state_3"]
STATE_DS_LIKE = {0, 2}


@dataclass(frozen=True)
class WalkRecRecord:
    record_id: str
    placement: str
    acc_csv: Path
    gyro_csv: Path
    subject: str


@dataclass
class ContrastiveModel:
    feature_cols: List[str]
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    wp: np.ndarray
    bp: np.ndarray


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _contains_forbidden_train_path(path: Path) -> bool:
    return any(pat in str(path) for pat in FORBIDDEN_TRAIN_PATTERNS)


def _placement_from_walkrec_path(path: Path) -> str:
    parts = path.parts
    if "mobile_in_pocket" in parts:
        return "mobile_in_pocket"
    if "mobile_in_hand" in parts:
        return "mobile_in_hand"
    if "hybrid_tests" in parts:
        return "hybrid_tests"
    return "unknown"


def _discover_walkrec_records(root: Path, max_records: int) -> Tuple[List[WalkRecRecord], Dict[str, Any]]:
    opened: List[str] = []
    skipped_missing_gyro = 0
    forbidden_candidates = 0
    records: List[WalkRecRecord] = []
    for acc_csv in sorted(root.rglob("*@main_ACC.csv")):
        gyro_csv = acc_csv.with_name(acc_csv.name.replace("@main_ACC.csv", "@main_GYRO.csv"))
        if _contains_forbidden_train_path(acc_csv) or _contains_forbidden_train_path(gyro_csv):
            forbidden_candidates += 1
            continue
        if not gyro_csv.is_file():
            skipped_missing_gyro += 1
            continue
        opened.extend([str(acc_csv), str(gyro_csv)])
        parts = acc_csv.parts
        subject = next((p for p in parts if p.startswith("user")), "unknown_subject")
        records.append(
            WalkRecRecord(
                record_id=str(acc_csv.parent),
                placement=_placement_from_walkrec_path(acc_csv),
                acc_csv=acc_csv,
                gyro_csv=gyro_csv,
                subject=subject,
            )
        )
        if max_records > 0 and len(records) >= max_records:
            break
    audit = {
        "training_source": "walkrec_main_phone_only",
        "n_training_records": len(records),
        "opened_training_files": opened,
        "n_opened_training_files": len(opened),
        "forbidden_patterns": FORBIDDEN_TRAIN_PATTERNS,
        "n_forbidden_training_files_opened": int(sum(_contains_forbidden_train_path(Path(p)) for p in opened)),
        "skipped_missing_gyro": int(skipped_missing_gyro),
        "forbidden_candidates_skipped": int(forbidden_candidates),
    }
    return records, audit


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _relative_time_from_local_timestamp(df: pd.DataFrame) -> np.ndarray:
    local = pd.to_numeric(df["local_timestamp"], errors="coerce").to_numpy(dtype=float)
    local = local - float(local[np.isfinite(local)][0])
    t = local / 1e9
    dt = np.diff(t[np.isfinite(t)])
    if dt.size and 0.001 <= float(np.nanmedian(dt)) <= 0.2:
        return t.astype(float)
    return local.astype(float)


def _load_walkrec_record(record: WalkRecRecord) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    acc = _strip_columns(pd.read_csv(record.acc_csv))
    gyro = _strip_columns(pd.read_csv(record.gyro_csv))
    t_acc = _relative_time_from_local_timestamp(acc)
    t_gyro = _relative_time_from_local_timestamp(gyro)

    ax = pd.to_numeric(acc["acc_x"], errors="coerce").to_numpy(dtype=float)
    ay = pd.to_numeric(acc["acc_y"], errors="coerce").to_numpy(dtype=float)
    az = pd.to_numeric(acc["acc_z"], errors="coerce").to_numpy(dtype=float)
    amag = pd.to_numeric(acc["acc_module"], errors="coerce").to_numpy(dtype=float)
    gmag_raw = pd.to_numeric(gyro["gyro_module"], errors="coerce").to_numpy(dtype=float)

    mask = np.isfinite(t_acc) & np.isfinite(ax) & np.isfinite(ay) & np.isfinite(az) & np.isfinite(amag)
    t_acc = t_acc[mask]
    ax = ax[mask]
    ay = ay[mask]
    az = az[mask]
    amag = amag[mask]
    gmask = np.isfinite(t_gyro) & np.isfinite(gmag_raw)
    gyro_mag = np.interp(t_acc, t_gyro[gmask], gmag_raw[gmask]) if np.sum(gmask) >= 2 else np.zeros_like(t_acc)

    dt = np.diff(t_acc)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    fs = float(1.0 / np.median(dt)) if dt.size else float("nan")
    return t_acc, {"acc_x": ax, "acc_y": ay, "acc_z": az, "acc_mag": amag, "gyro_mag": gyro_mag}, fs


def _load_eval_signal(raw_csv: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    df = _strip_columns(pd.read_csv(raw_csv))
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
    ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
    az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
    amag = (
        df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
        if "Absolute acceleration (m/s^2)" in df.columns
        else np.sqrt(ax**2 + ay**2 + az**2)
    )
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    fs = float(1.0 / np.median(dt)) if dt.size else float("nan")
    return t, {"acc_x": ax, "acc_y": ay, "acc_z": az, "acc_mag": amag, "gyro_mag": np.zeros_like(t)}, fs


def _feature_signals(t: np.ndarray, channels: Dict[str, np.ndarray], fs: float, band_low: float, band_high: float) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, sig in channels.items():
        x = demean_and_scale(np.asarray(sig, dtype=float))
        if np.isfinite(fs) and fs > 2 * band_high:
            try:
                x = bandpass(x, fs, band_low, band_high)
            except Exception:
                pass
        out[key] = x.astype(float)
    return out


def _candidate_windows(t: np.ndarray, acc_mag: np.ndarray, fs: float, min_sep_sec: float) -> List[Tuple[int, float, float]]:
    if not np.isfinite(fs) or fs <= 0:
        return []
    try:
        idxs = proxy_derivative_phase_events(t, acc_mag, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=min_sep_sec)
    except Exception:
        return []
    times = finite_sorted_times(t[np.asarray(idxs, dtype=int)])
    return stride_windows_from_events(times, window_mode="sliding")


def _cycle_rows_for_signal(
    *,
    record_id: str,
    placement: str,
    subject: str,
    t: np.ndarray,
    channels: Dict[str, np.ndarray],
    fs: float,
    phase_bins: int,
    min_sep_sec: float,
    band_low: float,
    band_high: float,
    max_cycles_per_record: int,
    left_stance: List[Tuple[float, float]] | None = None,
    right_stance: List[Tuple[float, float]] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sigs = _feature_signals(t, channels, fs, band_low, band_high)
    windows = _candidate_windows(t, sigs["acc_mag"], fs, min_sep_sec)
    if max_cycles_per_record > 0:
        windows = windows[:max_cycles_per_record]
    phase = np.linspace(0.0, 1.0, int(phase_bins), dtype=float)
    cycle_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    for cycle_idx, (_start_idx, start, end) in enumerate(windows):
        dur = float(end - start)
        if not np.isfinite(dur) or dur < 0.45 or dur > 2.8:
            continue
        grid_t = float(start) + phase * dur
        values = {k: np.interp(grid_t, t, v).astype(float) for k, v in sigs.items()}
        deriv_acc = np.gradient(values["acc_mag"], phase)
        rms = float(np.sqrt(np.mean(np.square(values["acc_mag"]))))
        cycle_rows.append(
            {
                "record_id": record_id,
                "placement": placement,
                "subject": subject,
                "cycle_index": int(cycle_idx),
                "cycle_start_sec": float(start),
                "cycle_end_sec": float(end),
                "cycle_duration_sec": dur,
                "cycle_rms": rms,
            }
        )
        left_on = right_on = ds_label = ss_label = np.full(len(phase), -1, dtype=int)
        ds_time = ss_time = float("nan")
        if left_stance is not None and right_stance is not None:
            left_on, right_on, ds_label, ss_label = support_flags_on_grid(grid_t, left_stance, right_stance)
            left = interval_union_duration(left_stance, start, end)
            right = interval_union_duration(right_stance, start, end)
            ds_time = interval_overlap_duration(left_stance, right_stance, start, end)
            ss_time = max(0.0, left + right - 2.0 * ds_time)
        for i, ph in enumerate(phase):
            sample_rows.append(
                {
                    "record_id": record_id,
                    "placement": placement,
                    "subject": subject,
                    "cycle_index": int(cycle_idx),
                    "phase_index": int(i),
                    "phase": float(ph),
                    "sin1": float(np.sin(2 * np.pi * ph)),
                    "cos1": float(np.cos(2 * np.pi * ph)),
                    "sin2": float(np.sin(4 * np.pi * ph)),
                    "cos2": float(np.cos(4 * np.pi * ph)),
                    "cycle_duration_sec": dur,
                    "cycle_rms": rms,
                    "acc_mag": float(values["acc_mag"][i]),
                    "acc_x": float(values["acc_x"][i]),
                    "acc_y": float(values["acc_y"][i]),
                    "acc_z": float(values["acc_z"][i]),
                    "gyro_mag": float(values["gyro_mag"][i]),
                    "acc_mag_deriv": float(deriv_acc[i]),
                    "gold_left_on": int(left_on[i]),
                    "gold_right_on": int(right_on[i]),
                    "gold_ds_label": int(ds_label[i]),
                    "gold_ss_label": int(ss_label[i]),
                    "gold_cycle_double_support_time_sec": ds_time,
                    "gold_cycle_single_support_time_sec": ss_time,
                }
            )
    return cycle_rows, sample_rows


def _feature_columns(variant: str) -> List[str]:
    timing = ["phase", "sin1", "cos1", "sin2", "cos2", "cycle_duration_sec", "cycle_rms"]
    raw = ["acc_mag", "acc_x", "acc_y", "acc_z", "gyro_mag", "acc_mag_deriv"]
    if variant == "legacy_raw_cycle_contrastive_2state":
        return raw
    if variant == "legacy_candidate1_assisted_contrastive_2state":
        return timing + raw
    raise ValueError(f"Unsupported variant: {variant}")


def _standardize_fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean.astype(float), std.astype(float)


def _standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def _augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x.astype(float).copy()
    out *= rng.normal(1.0, 0.04, size=(len(out), 1))
    out += rng.normal(0.0, 0.03, size=out.shape)
    if out.shape[1] > 4:
        mask = rng.random(out.shape) < 0.04
        out[mask] = 0.0
    return out


def _init_model(dim: int, hidden: int, embed: int, proj: int, rng: np.random.Generator) -> ContrastiveModel:
    w1 = rng.normal(0.0, math.sqrt(2.0 / max(dim, 1)), size=(dim, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, math.sqrt(2.0 / max(hidden, 1)), size=(hidden, embed))
    b2 = np.zeros(embed)
    wp = rng.normal(0.0, math.sqrt(2.0 / max(embed, 1)), size=(embed, proj))
    bp = np.zeros(proj)
    return ContrastiveModel([], np.array([]), np.array([]), w1, b1, w2, b2, wp, bp)


def _forward_model(model: ContrastiveModel, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    z1 = x @ model.w1 + model.b1
    h1 = np.maximum(z1, 0.0)
    emb = h1 @ model.w2 + model.b2
    proj = emb @ model.wp + model.bp
    return emb, proj, {"x": x, "z1": z1, "h1": h1, "emb": emb, "proj": proj}


def _nt_xent_loss_and_grad(proj: np.ndarray, temperature: float) -> Tuple[float, np.ndarray]:
    n = proj.shape[0]
    if n % 2 != 0:
        raise ValueError("NT-Xent batch must contain 2N views.")
    half = n // 2
    norm = np.linalg.norm(proj, axis=1, keepdims=True) + 1e-12
    q = proj / norm
    logits = (q @ q.T) / float(temperature)
    np.fill_diagonal(logits, -1e9)
    pos = np.arange(n)
    pos[:half] += half
    pos[half:] -= half
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    exp_logits[np.arange(n), np.arange(n)] = 0.0
    probs = exp_logits / (np.sum(exp_logits, axis=1, keepdims=True) + 1e-12)
    loss = float(-np.mean(np.log(probs[np.arange(n), pos] + 1e-12)))
    dlogits = probs
    dlogits[np.arange(n), pos] -= 1.0
    dlogits /= float(n)
    dq = (dlogits + dlogits.T) @ q / float(temperature)
    dot = np.sum(dq * q, axis=1, keepdims=True)
    dproj = (dq - q * dot) / norm
    return loss, dproj


def _train_contrastive(
    features: pd.DataFrame,
    feature_cols: List[str],
    *,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    embed_dim: int,
    proj_dim: int,
    lr: float,
    temperature: float,
    seed: int,
    max_train_samples: int,
) -> Tuple[ContrastiveModel, List[float]]:
    rng = np.random.default_rng(seed)
    x_all = features[feature_cols].to_numpy(dtype=float)
    mean, std = _standardize_fit(x_all)
    x_all = _standardize_apply(x_all, mean, std)
    if max_train_samples > 0 and len(x_all) > max_train_samples:
        idx = rng.choice(len(x_all), size=max_train_samples, replace=False)
        x_all = x_all[idx]
    model = _init_model(x_all.shape[1], hidden_dim, embed_dim, proj_dim, rng)
    losses: List[float] = []
    bs = max(4, int(batch_size))
    for _epoch in range(int(epochs)):
        order = rng.permutation(len(x_all))
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            if len(idx) < 4:
                continue
            xb = x_all[idx]
            views = np.vstack([_augment(xb, rng), _augment(xb, rng)])
            _emb, proj, cache = _forward_model(model, views)
            loss, dproj = _nt_xent_loss_and_grad(proj, temperature)
            losses.append(loss)
            emb = cache["emb"]
            h1 = cache["h1"]
            z1 = cache["z1"]
            x = cache["x"]
            dwp = emb.T @ dproj
            dbp = np.sum(dproj, axis=0)
            demb = dproj @ model.wp.T
            dw2 = h1.T @ demb
            db2 = np.sum(demb, axis=0)
            dh1 = demb @ model.w2.T
            dz1 = dh1 * (z1 > 0)
            dw1 = x.T @ dz1
            db1 = np.sum(dz1, axis=0)
            scale = 1.0 / float(len(views))
            model.wp -= lr * dwp * scale
            model.bp -= lr * dbp * scale
            model.w2 -= lr * dw2 * scale
            model.b2 -= lr * db2 * scale
            model.w1 -= lr * dw1 * scale
            model.b1 -= lr * db1 * scale
    model.feature_cols = list(feature_cols)
    model.mean = mean
    model.std = std
    return model, losses


def _embed(model: ContrastiveModel, df: pd.DataFrame) -> np.ndarray:
    x = _standardize_apply(df[model.feature_cols].to_numpy(dtype=float), model.mean, model.std)
    emb, _proj, _cache = _forward_model(model, x)
    return emb.astype(float)


def _kmeans_fit(x: np.ndarray, k: int, seed: int, max_iter: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(x) < k:
        raise RuntimeError("Not enough rows for k-means.")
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


def _kmeans_predict(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dist, axis=1).astype(int)


def _cosine_similarity_matrix(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    c_norm = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)
    return x_norm @ c_norm.T


def _circular_phase_centroid(phases: np.ndarray) -> float:
    theta = 2.0 * np.pi * np.asarray(phases, dtype=float)
    s = float(np.mean(np.sin(theta)))
    c = float(np.mean(np.cos(theta)))
    ang = math.atan2(s, c)
    if ang < 0:
        ang += 2.0 * np.pi
    return float(ang / (2.0 * np.pi))


def _placement_entropy(groups: Sequence[str]) -> Tuple[float, str]:
    vals, counts = np.unique(np.asarray(list(groups), dtype=object), return_counts=True)
    probs = counts / max(1, np.sum(counts))
    entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
    counts_json = json.dumps(dict(zip(vals.tolist(), counts.astype(int).tolist())))
    return entropy, counts_json


def _prototype_summary(labels: np.ndarray, phases: np.ndarray, placements: Sequence[str], centers: np.ndarray) -> Tuple[pd.DataFrame, Dict[int, int], np.ndarray]:
    rows: List[Dict[str, Any]] = []
    proto_info: List[Tuple[int, float]] = []
    for proto in range(len(centers)):
        mask = labels == proto
        centroid = _circular_phase_centroid(phases[mask]) if np.any(mask) else float("nan")
        proto_info.append((int(proto), float(centroid)))
    ordered = [proto for proto, _ in sorted(proto_info, key=lambda x: x[1])]
    remap = {old: new for new, old in enumerate(ordered)}
    ordered_centers = centers[np.asarray(ordered, dtype=int)]
    for old_proto, centroid in proto_info:
        mask = labels == old_proto
        entropy, counts_json = _placement_entropy(np.asarray(list(placements), dtype=object)[mask]) if np.any(mask) else (float("nan"), "{}")
        state_idx = remap[old_proto]
        rows.append(
            {
                "original_prototype": int(old_proto),
                "ordered_state_index": int(state_idx),
                "ordered_state_name": STATE_NAMES[state_idx],
                "ds_like_by_topology": bool(state_idx in STATE_DS_LIKE),
                "phase_centroid": float(centroid),
                "n_samples": int(np.sum(mask)),
                "placement_entropy": float(entropy),
                "placement_counts": counts_json,
            }
        )
    summary = pd.DataFrame(rows).sort_values("ordered_state_index").reset_index(drop=True)
    return summary, remap, ordered_centers


def _remap_labels(labels: np.ndarray, remap: Dict[int, int]) -> np.ndarray:
    return np.asarray([int(remap[int(x)]) for x in labels], dtype=int)


def _choose_ds_like_by_prior(train_labels: np.ndarray) -> int:
    vals, counts = np.unique(train_labels, return_counts=True)
    return int(vals[int(np.argmin(counts))])


def _aggregate_metrics(df: pd.DataFrame, pred_prefix: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric, name in [("double_support_time_sec", "double_support"), ("single_support_time_sec", "single_support")]:
        out[name] = aggregate_metric_pair(df, f"{pred_prefix}{metric}", f"gold_{metric}", f"{pred_prefix}{metric}")
    return out


def _add_error_columns(df: pd.DataFrame, pred_prefix: str) -> pd.DataFrame:
    out = df.copy()
    for metric in ["double_support_time_sec", "single_support_time_sec"]:
        rows = [error_metrics(p, r) for p, r in zip(out[f"{pred_prefix}{metric}"], out[f"gold_{metric}"], strict=False)]
        for key in ["signed_error", "abs_error", "rel_error_pct", "abs_rel_error_pct"]:
            out[f"{pred_prefix}{metric}_{key}"] = [row[key] for row in rows]
    return out


def _legacy_trial_predictions(eval_samples: pd.DataFrame, labels: np.ndarray, ds_proto: int, variant: str) -> pd.DataFrame:
    work = eval_samples.copy()
    work[f"{variant}_prototype"] = labels.astype(int)
    work[f"{variant}_ds_like"] = (labels.astype(int) == int(ds_proto)).astype(int)
    rows: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in work.groupby(["record_id", "cycle_index"], observed=False):
        dur = float(sdf["cycle_duration_sec"].iloc[0])
        pred_ds = float(sdf[f"{variant}_ds_like"].mean() * dur)
        pred_ss = float((1.0 - sdf[f"{variant}_ds_like"].mean()) * dur)
        rows.append(
            {
                "record_id": record_id,
                "cycle_index": int(cycle_index),
                f"{variant}_double_support_time_sec": pred_ds,
                f"{variant}_single_support_time_sec": pred_ss,
                "gold_double_support_time_sec": float(sdf["gold_cycle_double_support_time_sec"].iloc[0]),
                "gold_single_support_time_sec": float(sdf["gold_cycle_single_support_time_sec"].iloc[0]),
            }
        )
    return pd.DataFrame(rows).groupby("record_id", observed=False).mean(numeric_only=True).reset_index()


def _ordered_state_subsets() -> List[Tuple[int, ...]]:
    return [tuple(x) for x in itertools.combinations(range(4), 2)]


def _decode_constrained_cycle(sim: np.ndarray, min_lengths: Sequence[int]) -> Dict[str, Any] | None:
    n_bins, n_states = sim.shape
    if n_states != 4:
        raise ValueError("Expected 4 ordered states.")
    min_lengths = [int(x) for x in min_lengths]
    if n_bins < sum(min_lengths):
        return None
    prefix = np.vstack([np.zeros((1, n_states), dtype=float), np.cumsum(sim, axis=0)])
    dp_prev = np.full(n_bins + 1, -np.inf, dtype=float)
    back_refs: List[np.ndarray] = [np.full(n_bins + 1, -1, dtype=int)]

    rem_after0 = sum(min_lengths[1:])
    for b in range(min_lengths[0], n_bins - rem_after0 + 1):
        dp_prev[b] = prefix[b, 0]

    for s in range(1, n_states):
        dp = np.full(n_bins + 1, -np.inf, dtype=float)
        back = np.full(n_bins + 1, -1, dtype=int)
        low_b = sum(min_lengths[: s + 1])
        high_b = n_bins - sum(min_lengths[s + 1 :])
        best_val = -np.inf
        best_idx = -1
        min_prev = sum(min_lengths[:s])
        for b in range(low_b, high_b + 1):
            a = b - min_lengths[s]
            if a >= min_prev and np.isfinite(dp_prev[a]):
                candidate = dp_prev[a] - prefix[a, s]
                if candidate > best_val:
                    best_val = candidate
                    best_idx = a
            if np.isfinite(best_val):
                dp[b] = best_val + prefix[b, s]
                back[b] = best_idx
        dp_prev = dp
        back_refs.append(back)

    if not np.isfinite(dp_prev[n_bins]):
        return None

    cut3 = int(back_refs[3][n_bins])
    cut2 = int(back_refs[2][cut3])
    cut1 = int(back_refs[1][cut2])
    cuts = [cut1, cut2, cut3]
    bounds = [0, cut1, cut2, cut3, n_bins]
    lengths = [bounds[i + 1] - bounds[i] for i in range(4)]
    if any(lengths[i] < min_lengths[i] for i in range(4)):
        return None
    scores = [
        float(prefix[bounds[i + 1], i] - prefix[bounds[i], i])
        for i in range(4)
    ]
    fractions = [float(length / n_bins) for length in lengths]
    return {
        "cut_1": cut1,
        "cut_2": cut2,
        "cut_3": cut3,
        "state_lengths_bins": lengths,
        "state_fractions": fractions,
        "state_scores": scores,
        "objective_score": float(dp_prev[n_bins]),
    }


def _decode_cycles_with_ordered_states(
    sample_df: pd.DataFrame,
    embeddings: np.ndarray,
    ordered_centers: np.ndarray,
    *,
    min_ds_bins: int,
    min_ss_bins: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    work = sample_df.copy()
    work["_row_index"] = np.arange(len(work), dtype=int)
    min_lengths = [int(min_ds_bins), int(min_ss_bins), int(min_ds_bins), int(min_ss_bins)]
    cycle_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    for (record_id, cycle_index), sdf in work.groupby(["record_id", "cycle_index"], observed=False):
        sdf = sdf.sort_values("phase_index")
        idx = sdf["_row_index"].to_numpy(dtype=int)
        emb_cycle = embeddings[idx]
        sim = _cosine_similarity_matrix(emb_cycle, ordered_centers)
        decoded = _decode_constrained_cycle(sim, min_lengths)
        if decoded is None:
            continue
        bounds = [0, decoded["cut_1"], decoded["cut_2"], decoded["cut_3"], len(sdf)]
        ordered_states = np.full(len(sdf), -1, dtype=int)
        for s in range(4):
            ordered_states[bounds[s] : bounds[s + 1]] = s
        dur = float(sdf["cycle_duration_sec"].iloc[0])
        ds_frac = float(decoded["state_fractions"][0] + decoded["state_fractions"][2])
        ss_frac = float(1.0 - ds_frac)
        row = {
            "record_id": record_id,
            "cycle_index": int(cycle_index),
            "cycle_duration_sec": dur,
            "pred_cycle_ds_fraction": ds_frac,
            "pred_cycle_ss_fraction": ss_frac,
            "pred_cycle_ds_time_sec": float(ds_frac * dur),
            "pred_cycle_ss_time_sec": float(ss_frac * dur),
            "gold_cycle_double_support_time_sec": float(sdf["gold_cycle_double_support_time_sec"].iloc[0]) if "gold_cycle_double_support_time_sec" in sdf.columns else float("nan"),
            "gold_cycle_single_support_time_sec": float(sdf["gold_cycle_single_support_time_sec"].iloc[0]) if "gold_cycle_single_support_time_sec" in sdf.columns else float("nan"),
            "objective_score": float(decoded["objective_score"]),
            "cut_1": int(decoded["cut_1"]),
            "cut_2": int(decoded["cut_2"]),
            "cut_3": int(decoded["cut_3"]),
        }
        for s in range(4):
            row[f"{STATE_NAMES[s]}_length_bins"] = int(decoded["state_lengths_bins"][s])
            row[f"{STATE_NAMES[s]}_fraction"] = float(decoded["state_fractions"][s])
            row[f"{STATE_NAMES[s]}_score"] = float(decoded["state_scores"][s])
        cycle_rows.append(row)
        for local_idx, (_, samp) in enumerate(sdf.iterrows()):
            sample_row = samp.to_dict()
            sample_row["decoded_state_index"] = int(ordered_states[local_idx])
            sample_row["decoded_state_name"] = STATE_NAMES[int(ordered_states[local_idx])]
            sample_row["decoded_ds_like"] = bool(int(ordered_states[local_idx]) in STATE_DS_LIKE)
            sample_rows.append(sample_row)
    return pd.DataFrame(cycle_rows), pd.DataFrame(sample_rows)


def _trial_predictions_from_cycle_df(cycle_df: pd.DataFrame, pred_ds_col: str, pred_ss_col: str, variant: str) -> pd.DataFrame:
    per_trial = (
        cycle_df.groupby("record_id", observed=False)
        .agg(
            **{
                f"{variant}_double_support_time_sec": (pred_ds_col, "mean"),
                f"{variant}_single_support_time_sec": (pred_ss_col, "mean"),
                "gold_double_support_time_sec": ("gold_cycle_double_support_time_sec", "mean"),
                "gold_single_support_time_sec": ("gold_cycle_single_support_time_sec", "mean"),
            }
        )
        .reset_index()
    )
    return per_trial


def _diagnostic_oracle_state_permutations(cycle_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds_states in _ordered_state_subsets():
        pred_ds = np.zeros(len(cycle_df), dtype=float)
        for s in ds_states:
            pred_ds += cycle_df[f"{STATE_NAMES[s]}_fraction"].to_numpy(dtype=float)
        pred_ss = 1.0 - pred_ds
        tmp = cycle_df.copy()
        tmp["oracle_pred_ds_time_sec"] = pred_ds * tmp["cycle_duration_sec"].to_numpy(dtype=float)
        tmp["oracle_pred_ss_time_sec"] = pred_ss * tmp["cycle_duration_sec"].to_numpy(dtype=float)
        trial_df = _trial_predictions_from_cycle_df(tmp, "oracle_pred_ds_time_sec", "oracle_pred_ss_time_sec", "oracle")
        trial_df = _add_error_columns(trial_df, "oracle_")
        bundle = _aggregate_metrics(trial_df, "oracle_")
        for metric, stats in bundle.items():
            rows.append(
                {
                    "ds_state_set": "+".join(str(x) for x in ds_states),
                    "metric": metric,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def _clinical_eval_records(gt_dir: Path, max_records: int) -> List[Tuple[str, Path, Path]]:
    out: List[Tuple[str, Path, Path]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        gt_json = trial_dir / "ground_truth.json"
        if raw_csv.is_file() and gt_json.is_file():
            out.append((trial_dir.name, raw_csv, gt_json))
        if max_records > 0 and len(out) >= max_records:
            break
    return out


def _load_eval_samples(gt_dir: Path, args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    trial_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    for record_id, raw_csv, gt_json in _clinical_eval_records(gt_dir, int(args.max_eval_records)):
        t, channels, fs = _load_eval_signal(raw_csv)
        qa = assess_time_series_quality(
            t,
            channels["acc_mag"],
            min_duration_sec=float(args.qa_min_duration_sec),
            max_missing_ratio=float(args.qa_max_missing_ratio),
            max_gap_sec=float(args.qa_max_gap_sec),
            resample_sampling_cv=float(args.qa_resample_sampling_cv),
            max_sampling_cv=float(args.qa_max_sampling_cv),
            max_abnormal_ratio=float(args.qa_max_abnormal_ratio),
        )
        with open(gt_json, "r", encoding="utf-8") as f:
            gt = json.load(f)
        left = reconstruct_support_events(t, gt.get("left_hs_indices", []), gt.get("left_to_indices", []))
        right = reconstruct_support_events(t, gt.get("right_hs_indices", []), gt.get("right_to_indices", []))
        cycle_rows, rows = _cycle_rows_for_signal(
            record_id=record_id,
            placement="clinical_eval",
            subject=record_id.split("_")[1] if "_" in record_id else record_id,
            t=t,
            channels=channels,
            fs=fs,
            phase_bins=int(args.phase_bins),
            min_sep_sec=float(args.min_sep_sec),
            band_low=float(args.band_low),
            band_high=float(args.band_high),
            max_cycles_per_record=int(args.max_cycles_per_record),
            left_stance=left["stance_intervals"],
            right_stance=right["stance_intervals"],
        )
        stats = support_stats_for_windows(
            stride_windows_from_events(finite_sorted_times(list(left["hs_times"]) + list(right["hs_times"])), window_mode="sliding"),
            left["stance_intervals"],
            right["stance_intervals"],
        )
        trial_rows.append(
            {
                "record_id": record_id,
                "qa_status": qa.status,
                "qa_reason": qa.reason,
                "n_candidate_cycles": len(cycle_rows),
                "canonical_double_support_time_sec": stats["double_support_time_sec"],
                "canonical_single_support_time_sec": stats["single_support_time_sec"],
            }
        )
        if qa.status == "pass":
            sample_rows.extend(rows)
    qa_summary = summarize_qa([{"qa_status": row["qa_status"], "qa_reason": row["qa_reason"]} for row in trial_rows])
    return pd.DataFrame(trial_rows), pd.DataFrame(sample_rows), qa_summary


def _distribution_rows(per_trial: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    gold_frac = per_trial["gold_double_support_time_sec"] / (
        per_trial["gold_double_support_time_sec"] + per_trial["gold_single_support_time_sec"]
    )
    rows.append(
        {
            "variant": "gold_reference",
            "mean_ds_fraction": float(np.nanmean(gold_frac)),
            "std_ds_fraction": float(np.nanstd(gold_frac)),
            "median_ds_fraction": float(np.nanmedian(gold_frac)),
        }
    )
    for variant in HEADLINE_VARIANTS:
        frac = per_trial[f"{variant}_double_support_time_sec"] / (
            per_trial[f"{variant}_double_support_time_sec"] + per_trial[f"{variant}_single_support_time_sec"]
        )
        rows.append(
            {
                "variant": variant,
                "mean_ds_fraction": float(np.nanmean(frac)),
                "std_ds_fraction": float(np.nanstd(frac)),
                "median_ds_fraction": float(np.nanmedian(frac)),
            }
        )
    return pd.DataFrame(rows)


def _write_summary(out_dir: Path, aggregate: Dict[str, Any]) -> None:
    lines = [
        "# Zero-GT Support-Phase V2",
        "",
        "## Claim Boundary",
        "",
        "- Training uses only WalkRec main-phone ACC/GYRO.",
        "- Candidate 1 is used only for cycle anchoring and phase normalization.",
        "- DS/SS gold is loaded only for final evaluation on the clinical gait dataset.",
        "- This is a zero-GT support-phase decoder experiment, not DS/SS estimator training.",
        "",
        "## Why 4-State Decoder",
        "",
        "- The prior zero-GT run showed weak raw-latent DS variation but failure under 2-state prototype collapse.",
        "- This v2 keeps the same raw contrastive encoder and replaces only the decoder with ordered 4-state cycle segmentation.",
        "",
        "## Headline Comparison",
        "",
        "| variant | DS median abs rel err | DS ICC | SS median abs rel err | SS ICC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant in HEADLINE_VARIANTS:
        ds = aggregate["headline"][variant]["double_support"]
        ss = aggregate["headline"][variant]["single_support"]
        lines.append(
            f"| {variant} | {ds['median_abs_rel_error_pct']:.2f}% | {ds['icc_2_1']:.3f} | {ss['median_abs_rel_error_pct']:.2f}% | {ss['icc_2_1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## State Topology Diagnostics",
            "",
            f"- ordered DS-like states: `{sorted(list(STATE_DS_LIKE))}`",
            f"- eval retained trials: `{aggregate['eval_qa_summary']['n_retained_tests']}` / `{aggregate['eval_qa_summary']['n_total_tests']}`",
            f"- v2 predicted DS fraction std: `{aggregate['distribution_summary']['raw_cycle_contrastive_4state_constrained']['std_ds_fraction']:.4f}`",
            f"- gold DS fraction std: `{aggregate['distribution_summary']['gold_reference']['std_ds_fraction']:.4f}`",
            "",
            "## Interpretation",
            "",
        ]
    )
    if aggregate["verdict"]["v2_improves_ds"]:
        lines.append("- The ordered 4-state decoder improved DS against the legacy raw 2-state baseline, which supports decoder bottleneck as the main prior failure mode.")
    else:
        lines.append("- The ordered 4-state decoder did not materially improve DS against the legacy raw 2-state baseline, which supports a representation ceiling rather than a simple naming failure.")
    if aggregate["verdict"]["ss_regressed"]:
        lines.append("- SS regressed versus the legacy raw baseline, so any DS gain must be interpreted cautiously.")
    else:
        lines.append("- SS did not materially regress versus the legacy raw baseline.")
    lines.extend(
        [
            "",
            "## Not Evaluated",
            "",
            "- stance time",
            "- swing time",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-GT support-phase v2 with raw contrastive 4-state constrained decoding.")
    p.add_argument("--walkrec-root", default=str(REPO_ROOT / "data/public_datasets/walkrec/DATA"))
    p.add_argument("--eval-ground-truth-dir", default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"))
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-walkrec-records", type=int, default=0)
    p.add_argument("--max-eval-records", type=int, default=0)
    p.add_argument("--max-cycles-per-record", type=int, default=0)
    p.add_argument("--max-train-samples", type=int, default=100000)
    p.add_argument("--phase-bins", type=int, default=101)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--band-low", type=float, default=0.6)
    p.add_argument("--band-high", type=float, default=3.0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--proj-dim", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--min-ds-bins", type=int, default=4)
    p.add_argument("--min-ss-bins", type=int, default=10)
    p.add_argument("--qa-min-duration-sec", type=float, default=10.0)
    p.add_argument("--qa-max-missing-ratio", type=float, default=0.02)
    p.add_argument("--qa-max-gap-sec", type=float, default=0.50)
    p.add_argument("--qa-resample-sampling-cv", type=float, default=0.05)
    p.add_argument("--qa-max-sampling-cv", type=float, default=0.10)
    p.add_argument("--qa-max-abnormal-ratio", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"label_free_gait_state_decoder_v2_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records, audit = _discover_walkrec_records(Path(args.walkrec_root).expanduser().resolve(), int(args.max_walkrec_records))
    if audit["n_forbidden_training_files_opened"] != 0:
        raise RuntimeError("Forbidden GT/foot files were opened in WalkRec discovery.")
    (out_dir / "training_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    train_cycle_rows: List[Dict[str, Any]] = []
    train_sample_rows: List[Dict[str, Any]] = []
    for rec in records:
        t, channels, fs = _load_walkrec_record(rec)
        crows, srows = _cycle_rows_for_signal(
            record_id=rec.record_id,
            placement=rec.placement,
            subject=rec.subject,
            t=t,
            channels=channels,
            fs=fs,
            phase_bins=int(args.phase_bins),
            min_sep_sec=float(args.min_sep_sec),
            band_low=float(args.band_low),
            band_high=float(args.band_high),
            max_cycles_per_record=int(args.max_cycles_per_record),
        )
        train_cycle_rows.extend(crows)
        train_sample_rows.extend(srows)

    train_cycles = pd.DataFrame(train_cycle_rows)
    train_samples = pd.DataFrame(train_sample_rows)
    if train_cycles.empty or train_samples.empty:
        raise RuntimeError("No WalkRec training cycles were built.")
    train_cycles.to_csv(out_dir / "walkrec_cycle_manifest.csv", index=False)

    models: Dict[str, Any] = {}
    train_labels_2state: Dict[str, np.ndarray] = {}
    train_embeddings: Dict[str, np.ndarray] = {}

    for variant in LEGACY_VARIANTS:
        cols = _feature_columns(variant)
        model, losses = _train_contrastive(
            train_samples,
            cols,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            hidden_dim=int(args.hidden_dim),
            embed_dim=int(args.embed_dim),
            proj_dim=int(args.proj_dim),
            lr=float(args.lr),
            temperature=float(args.temperature),
            seed=int(args.seed),
            max_train_samples=int(args.max_train_samples),
        )
        emb = _embed(model, train_samples)
        centers2 = _kmeans_fit(emb, 2, int(args.seed))
        labels2 = _kmeans_predict(emb, centers2)
        models[variant] = {
            "feature_cols": cols,
            "mean": model.mean.tolist(),
            "std": model.std.tolist(),
            "w1": model.w1.tolist(),
            "b1": model.b1.tolist(),
            "w2": model.w2.tolist(),
            "b2": model.b2.tolist(),
            "wp": model.wp.tolist(),
            "bp": model.bp.tolist(),
            "centers2": centers2.tolist(),
            "loss_tail_mean": float(np.mean(losses[-50:])) if losses else float("nan"),
        }
        train_embeddings[variant] = emb
        train_labels_2state[variant] = labels2

    raw_emb_train = train_embeddings["legacy_raw_cycle_contrastive_2state"]
    raw_centers4 = _kmeans_fit(raw_emb_train, 4, int(args.seed))
    raw_labels4 = _kmeans_predict(raw_emb_train, raw_centers4)
    state_summary, state_remap, ordered_centers = _prototype_summary(
        raw_labels4,
        train_samples["phase"].to_numpy(dtype=float),
        train_samples["placement"].tolist(),
        raw_centers4,
    )
    state_summary.to_csv(out_dir / "state_prototype_summary.csv", index=False)

    train_cycle_state_df, train_sample_state_df = _decode_cycles_with_ordered_states(
        train_samples,
        raw_emb_train,
        ordered_centers,
        min_ds_bins=int(args.min_ds_bins),
        min_ss_bins=int(args.min_ss_bins),
    )
    if train_cycle_state_df.empty:
        raise RuntimeError("4-state constrained decoder failed on WalkRec training cycles.")
    walkrec_topology_summary = (
        train_cycle_state_df.assign(placement=train_cycle_state_df["record_id"].map(dict(zip(train_cycles["record_id"], train_cycles["placement"], strict=False))))
        .groupby("placement", observed=False)
        .agg(
            n_cycles=("record_id", "size"),
            mean_ds_fraction=("pred_cycle_ds_fraction", "mean"),
            mean_ss_fraction=("pred_cycle_ss_fraction", "mean"),
            state_0_mean_fraction=("state_0_fraction", "mean"),
            state_1_mean_fraction=("state_1_fraction", "mean"),
            state_2_mean_fraction=("state_2_fraction", "mean"),
            state_3_mean_fraction=("state_3_fraction", "mean"),
        )
        .reset_index()
    )
    walkrec_topology_summary.to_csv(out_dir / "walkrec_state_topology_summary.csv", index=False)

    representation_artifacts = {
        "frozen_before_eval_gold_loaded": True,
        "legacy_models": models,
        "ordered_state_summary": state_summary.to_dict(orient="records"),
        "args": vars(args),
    }
    (out_dir / "representation_artifacts.json").write_text(json.dumps(representation_artifacts), encoding="utf-8")

    eval_trials, eval_samples, eval_qa = _load_eval_samples(Path(args.eval_ground_truth_dir).expanduser().resolve(), args)
    if eval_samples.empty:
        raise RuntimeError("No evaluation samples were built.")

    per_trial_frames: List[pd.DataFrame] = []
    headline_stats: Dict[str, Any] = {}

    for variant in LEGACY_VARIANTS:
        m = models[variant]
        model = ContrastiveModel(
            feature_cols=list(m["feature_cols"]),
            mean=np.asarray(m["mean"], dtype=float),
            std=np.asarray(m["std"], dtype=float),
            w1=np.asarray(m["w1"], dtype=float),
            b1=np.asarray(m["b1"], dtype=float),
            w2=np.asarray(m["w2"], dtype=float),
            b2=np.asarray(m["b2"], dtype=float),
            wp=np.asarray(m["wp"], dtype=float),
            bp=np.asarray(m["bp"], dtype=float),
        )
        emb_eval = _embed(model, eval_samples)
        centers2 = np.asarray(m["centers2"], dtype=float)
        labels_eval = _kmeans_predict(emb_eval, centers2)
        ds_proto = _choose_ds_like_by_prior(train_labels_2state[variant])
        per_trial = _legacy_trial_predictions(eval_samples, labels_eval, ds_proto, variant)
        per_trial = _add_error_columns(per_trial, f"{variant}_")
        per_trial_frames.append(per_trial)
        headline_stats[variant] = _aggregate_metrics(per_trial, f"{variant}_")
        if variant == "legacy_raw_cycle_contrastive_2state":
            raw_eval_embeddings = emb_eval

    eval_cycle_state_df, eval_sample_state_df = _decode_cycles_with_ordered_states(
        eval_samples,
        raw_eval_embeddings,
        ordered_centers,
        min_ds_bins=int(args.min_ds_bins),
        min_ss_bins=int(args.min_ss_bins),
    )
    if eval_cycle_state_df.empty:
        raise RuntimeError("4-state constrained decoder produced no evaluation cycles.")
    eval_cycle_state_df.to_csv(out_dir / "eval_per_cycle_state_sequences.csv", index=False)

    v2_per_trial = _trial_predictions_from_cycle_df(
        eval_cycle_state_df,
        "pred_cycle_ds_time_sec",
        "pred_cycle_ss_time_sec",
        "raw_cycle_contrastive_4state_constrained",
    )
    v2_per_trial = _add_error_columns(v2_per_trial, "raw_cycle_contrastive_4state_constrained_")
    per_trial_frames.append(v2_per_trial)
    headline_stats["raw_cycle_contrastive_4state_constrained"] = _aggregate_metrics(
        v2_per_trial,
        "raw_cycle_contrastive_4state_constrained_",
    )

    merged = None
    for frame in per_trial_frames:
        if merged is None:
            merged = frame.copy()
        else:
            merged = merged.merge(frame, on=["record_id", "gold_double_support_time_sec", "gold_single_support_time_sec"], how="outer")
    if merged is None:
        raise RuntimeError("Failed to assemble per-trial results.")
    merged.to_csv(out_dir / "eval_per_trial_results.csv", index=False)

    agreement_rows: List[Dict[str, Any]] = []
    for variant in HEADLINE_VARIANTS:
        for metric, stats in headline_stats[variant].items():
            agreement_rows.append({"variant": variant, "metric": metric, **stats})
    pd.DataFrame(agreement_rows).to_csv(out_dir / "headline_agreement_summary.csv", index=False)

    oracle_df = _diagnostic_oracle_state_permutations(eval_cycle_state_df)
    oracle_df.to_csv(out_dir / "diagnostic_oracle_state_permutation.csv", index=False)

    dist_df = _distribution_rows(merged)
    distribution_summary = {row["variant"]: {k: row[k] for k in row.index if k != "variant"} for _, row in dist_df.iterrows()}

    ba_dir = out_dir / "bland_altman_figures"
    ba_dir.mkdir(exist_ok=True)
    for variant in HEADLINE_VARIANTS:
        sdf = merged[["gold_double_support_time_sec", "gold_single_support_time_sec", f"{variant}_double_support_time_sec", f"{variant}_single_support_time_sec"]].copy()
        plot_bland_altman(
            sdf[f"{variant}_double_support_time_sec"],
            sdf["gold_double_support_time_sec"],
            ba_dir / f"{variant}_double_support_time_sec.png",
            title=f"{variant}: double_support_time_sec",
            ylabel="Prediction - gold",
        )
        plot_bland_altman(
            sdf[f"{variant}_single_support_time_sec"],
            sdf["gold_single_support_time_sec"],
            ba_dir / f"{variant}_single_support_time_sec.png",
            title=f"{variant}: single_support_time_sec",
            ylabel="Prediction - gold",
        )

    legacy_raw = headline_stats["legacy_raw_cycle_contrastive_2state"]
    v2 = headline_stats["raw_cycle_contrastive_4state_constrained"]
    verdict = {
        "v2_improves_ds": bool(
            v2["double_support"]["median_abs_rel_error_pct"] < legacy_raw["double_support"]["median_abs_rel_error_pct"]
            and v2["double_support"]["icc_2_1"] > legacy_raw["double_support"]["icc_2_1"]
        ),
        "ss_regressed": bool(
            v2["single_support"]["median_abs_rel_error_pct"] > legacy_raw["single_support"]["median_abs_rel_error_pct"]
            and v2["single_support"]["icc_2_1"] < legacy_raw["single_support"]["icc_2_1"]
        ),
        "best_variant": min(
            HEADLINE_VARIANTS,
            key=lambda name: (
                headline_stats[name]["double_support"]["median_abs_rel_error_pct"],
                -headline_stats[name]["double_support"]["icc_2_1"],
            ),
        ),
    }

    aggregate = {
        "claim_boundary": "training, model selection, and state naming are zero-GT; DS/SS appears only in final evaluation",
        "training_data_audit": audit,
        "eval_qa_summary": eval_qa,
        "headline": headline_stats,
        "distribution_summary": distribution_summary,
        "verdict": verdict,
        "ordered_ds_like_states": sorted(list(STATE_DS_LIKE)),
    }
    (out_dir / "aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    _write_summary(out_dir, aggregate)
    print(out_dir)


if __name__ == "__main__":
    main()
