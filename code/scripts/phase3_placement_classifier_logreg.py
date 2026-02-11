#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _dataset_key_from_folder_name(folder_name: str) -> str:
    return folder_name.replace("__", "/")


def _placement_from_dataset_key(dataset_key: str) -> str:
    if dataset_key.startswith("iphone_walk_left_pocket_"):
        return "left_pocket"
    if dataset_key.startswith("iphone_walk_handheld_"):
        return "handheld"
    if dataset_key.startswith("iphone_walk_bag_"):
        return "bag"
    if dataset_key.startswith("iphone_walk_"):
        return "right_pocket"
    return "unknown"


def _split_by_data_id(dataset_key: str) -> str:
    # dataset key ends with "Data 1/2/3"
    if dataset_key.endswith("Data 3"):
        return "test"
    return "train"


def _window_at_time(
    t: np.ndarray,
    sig: np.ndarray,
    *,
    fs: float,
    center_sec: float,
    half_window_sec: float,
) -> np.ndarray:
    half = int(round(float(half_window_sec) * float(fs)))
    if half < 2:
        return np.array([], dtype=float)
    idx = int(np.argmin(np.abs(t - float(center_sec))))
    start = idx - half
    end = idx + half + 1
    if start < 0 or end > len(sig):
        return np.array([], dtype=float)
    x = sig[start:end].astype(float)
    x = x - float(np.mean(x))
    return x


def _window_xyz_at_time(
    t: np.ndarray,
    sig_x: np.ndarray,
    sig_y: np.ndarray,
    sig_z: np.ndarray,
    *,
    fs: float,
    center_sec: float,
    half_window_sec: float,
) -> np.ndarray:
    wx = _window_at_time(t, sig_x, fs=fs, center_sec=center_sec, half_window_sec=half_window_sec)
    wy = _window_at_time(t, sig_y, fs=fs, center_sec=center_sec, half_window_sec=half_window_sec)
    wz = _window_at_time(t, sig_z, fs=fs, center_sec=center_sec, half_window_sec=half_window_sec)
    if len(wx) == 0 or len(wy) == 0 or len(wz) == 0:
        return np.array([], dtype=float)
    return np.concatenate([wx, wy, wz]).astype(float)


def _rms(x: np.ndarray) -> float:
    x = x[np.isfinite(x)].astype(float)
    if len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(x))))


def _robust_mad(x: np.ndarray) -> float:
    x = x[np.isfinite(x)].astype(float)
    if len(x) == 0:
        return float("nan")
    med = float(np.median(x))
    return float(np.median(np.abs(x - med)))


def _safe_skew_kurt(x: np.ndarray) -> Tuple[float, float]:
    x = x[np.isfinite(x)].astype(float)
    if len(x) < 8:
        return float("nan"), float("nan")
    sd = float(np.std(x))
    if sd == 0:
        return float("nan"), float("nan")
    z = (x - float(np.mean(x))) / sd
    skew = float(np.mean(np.power(z, 3)))
    kurt = float(np.mean(np.power(z, 4)))  # not excess kurtosis; ok for comparisons
    return skew, kurt


def _fft_power_features(x: np.ndarray, *, fs: float) -> Dict[str, float]:
    x = x[np.isfinite(x)].astype(float)
    n = len(x)
    if n < 16 or not np.isfinite(fs) or fs <= 0:
        return {
            "spec_entropy": float("nan"),
            "spec_centroid_hz": float("nan"),
            "p_low_0p5_2": float("nan"),
            "p_mid_2_5": float("nan"),
            "p_high_5_10": float("nan"),
            "high_over_low": float("nan"),
        }

    w = np.hanning(n).astype(float)
    X = np.fft.rfft(x * w)
    P = np.square(np.abs(X)).astype(float)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs)).astype(float)
    if len(P) > 0:
        P[0] = 0.0  # suppress DC

    psum = float(np.sum(P))
    if psum <= 0:
        return {
            "spec_entropy": float("nan"),
            "spec_centroid_hz": float("nan"),
            "p_low_0p5_2": 0.0,
            "p_mid_2_5": 0.0,
            "p_high_5_10": 0.0,
            "high_over_low": float("inf"),
        }

    p_norm = P / psum
    eps = 1e-12
    spec_entropy = float(-np.sum(p_norm * np.log(p_norm + eps)))
    spec_centroid = float(np.sum(freqs * P) / psum)

    def band_power(lo: float, hi: float) -> float:
        m = (freqs >= float(lo)) & (freqs < float(hi))
        return float(np.sum(P[m]))

    p_low = band_power(0.5, 2.0)
    p_mid = band_power(2.0, 5.0)
    p_high = band_power(5.0, 10.0)
    high_over_low = float(p_high / max(eps, p_low))
    return {
        "spec_entropy": spec_entropy,
        "spec_centroid_hz": spec_centroid,
        "p_low_0p5_2": p_low,
        "p_mid_2_5": p_mid,
        "p_high_5_10": p_high,
        "high_over_low": high_over_low,
    }


def _engineered_1d_features(x: np.ndarray, *, fs: float) -> np.ndarray:
    x = x[np.isfinite(x)].astype(float)
    if len(x) == 0:
        return np.array([], dtype=float)
    rms = _rms(x)
    mad = _robust_mad(x)
    sd = float(np.std(x)) if len(x) else float("nan")
    p95 = float(np.quantile(np.abs(x), 0.95)) if len(x) else float("nan")
    p99 = float(np.quantile(np.abs(x), 0.99)) if len(x) else float("nan")
    crest = float(p99 / max(1e-12, rms)) if np.isfinite(rms) else float("nan")
    zcr = float(np.mean((x[1:] * x[:-1]) < 0.0)) if len(x) > 1 else float("nan")
    skew, kurt = _safe_skew_kurt(x)
    fftf = _fft_power_features(x, fs=fs)

    # Normalize band powers (relative distribution)
    p_total = float(fftf["p_low_0p5_2"] + fftf["p_mid_2_5"] + fftf["p_high_5_10"])
    if not np.isfinite(p_total) or p_total <= 0:
        p_total = float("nan")
    p_low_r = float(fftf["p_low_0p5_2"] / p_total) if np.isfinite(p_total) else float("nan")
    p_mid_r = float(fftf["p_mid_2_5"] / p_total) if np.isfinite(p_total) else float("nan")
    p_high_r = float(fftf["p_high_5_10"] / p_total) if np.isfinite(p_total) else float("nan")

    return np.array(
        [
            rms,
            mad,
            sd,
            p95,
            p99,
            crest,
            zcr,
            skew,
            kurt,
            fftf["spec_entropy"],
            fftf["spec_centroid_hz"],
            p_low_r,
            p_mid_r,
            p_high_r,
            fftf["high_over_low"],
        ],
        dtype=float,
    )


def _engineered_xyz_features(xyz: np.ndarray, *, fs: float) -> np.ndarray:
    xyz = xyz[np.isfinite(xyz)].astype(float)
    if len(xyz) == 0 or len(xyz) % 3 != 0:
        return np.array([], dtype=float)
    n = len(xyz) // 3
    x = xyz[:n]
    y = xyz[n : 2 * n]
    z = xyz[2 * n :]
    if len(x) < 8 or len(y) < 8 or len(z) < 8:
        return np.array([], dtype=float)

    fx = _engineered_1d_features(x, fs=fs)
    fy = _engineered_1d_features(y, fs=fs)
    fz = _engineered_1d_features(z, fs=fs)

    def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) != len(b) or len(a) < 8:
            return float("nan")
        if float(np.std(a)) == 0 or float(np.std(b)) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    c_xy = safe_corr(x, y)
    c_xz = safe_corr(x, z)
    c_yz = safe_corr(y, z)

    mag = np.sqrt(np.square(x) + np.square(y) + np.square(z)).astype(float)
    mag = mag - float(np.mean(mag))
    fmag = _engineered_1d_features(mag, fs=fs)

    return np.concatenate([fx, fy, fz, fmag, np.array([c_xy, c_xz, c_yz], dtype=float)]).astype(float)


def _engineered_1d_feature_names(prefix: str = "") -> List[str]:
    p = f"{prefix}_" if prefix else ""
    return [
        f"{p}rms",
        f"{p}mad",
        f"{p}std",
        f"{p}abs_p95",
        f"{p}abs_p99",
        f"{p}crest_p99_over_rms",
        f"{p}zcr",
        f"{p}skew",
        f"{p}kurt",
        f"{p}spec_entropy",
        f"{p}spec_centroid_hz",
        f"{p}p_low_0p5_2_ratio",
        f"{p}p_mid_2_5_ratio",
        f"{p}p_high_5_10_ratio",
        f"{p}high_over_low",
    ]


def _engineered_xyz_feature_names() -> List[str]:
    names: List[str] = []
    names.extend(_engineered_1d_feature_names("x"))
    names.extend(_engineered_1d_feature_names("y"))
    names.extend(_engineered_1d_feature_names("z"))
    names.extend(_engineered_1d_feature_names("mag"))
    names.extend(["corr_xy", "corr_xz", "corr_yz"])
    return names


def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -50.0, 50.0))
    return ez / np.sum(ez, axis=1, keepdims=True)


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(y), k), dtype=float)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def _fit_softmax_regression(
    X: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    lr: float = 0.2,
    l2: float = 1e-2,
    epochs: int = 200,
    batch: int = 2048,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    n, d = X.shape
    W = np.zeros((d, num_classes), dtype=float)
    b = np.zeros((1, num_classes), dtype=float)

    idx = np.arange(n)
    Y = _one_hot(y, num_classes)
    for _ in range(int(epochs)):
        rng.shuffle(idx)
        for start in range(0, n, int(batch)):
            j = idx[start : start + int(batch)]
            Xb = X[j]
            Yb = Y[j]
            P = _softmax(Xb @ W + b)
            # gradients
            G = (P - Yb) / max(1, len(j))
            gW = Xb.T @ G + float(l2) * W
            gb = np.sum(G, axis=0, keepdims=True)
            W -= float(lr) * gW
            b -= float(lr) * gb
    return W, b.reshape(-1)


def _predict_proba(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    b2 = b.reshape(1, -1)
    return _softmax(X @ W + b2)


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(y_true.astype(int) == y_pred.astype(int)))


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> pd.DataFrame:
    k = len(labels)
    m = np.zeros((k, k), dtype=int)
    for yt, yp in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= yt < k and 0 <= yp < k:
            m[int(yt), int(yp)] += 1
    df = pd.DataFrame(m, index=[f"true:{x}" for x in labels], columns=[f"pred:{x}" for x in labels])
    return df


@dataclass(frozen=True)
class Sample:
    dataset: str
    placement: str
    speed: str
    split: str
    event_time_sec: float
    x: np.ndarray


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a simple placement classifier on step-synchronous windows (Phase3 outputs).")
    p.add_argument(
        "--refined-run",
        required=True,
        help="Refined output dir containing per_dataset/*/events.csv (used to define step anchors).",
    )
    p.add_argument(
        "--features",
        default="xyz",
        choices=["magnitude", "xyz", "engineered_mag", "engineered_xyz"],
        help=(
            "Feature source. "
            "'xyz' concatenates axis windows (more informative for placement); "
            "'magnitude' is weaker but orientation-robust. "
            "'engineered_*' uses a compact feature vector (RMS/MAD/peaks/crest/ZCR + spectral energy ratios), "
            "which tends to be more robust to sampling-rate differences and helps separate bag vs others."
        ),
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--l2", type=float, default=1e-2)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument(
        "--placements",
        default="right_pocket,left_pocket,handheld",
        help="Comma-separated placements to include (default: right_pocket,left_pocket,handheld).",
    )
    p.add_argument(
        "--label-mode",
        default="multiclass",
        choices=["multiclass", "bag_vs_rest"],
        help=(
            "How to form labels. "
            "'multiclass' predicts the raw placements; "
            "'bag_vs_rest' collapses all non-bag placements into one class (useful for deployment safety gating)."
        ),
    )
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_placement_classifier_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    per_dataset = refined_run / "per_dataset"
    if not per_dataset.exists():
        raise FileNotFoundError(f"Missing per_dataset in {refined_run}")

    allowed_placements = [x.strip() for x in str(args.placements).split(",") if x.strip()]
    if not allowed_placements:
        raise ValueError("--placements must be non-empty")

    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_placement_classifier_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    label_mode = str(args.label_mode)

    def _label_from_placement(placement: str) -> str:
        if label_mode == "bag_vs_rest":
            return "bag" if placement == "bag" else "non_bag"
        return placement

    samples: List[Sample] = []
    expected_raw_len: int | None = None  # track window length for consistency with CNN
    dataset_keys_used: set[str] = set()

    # Drop-report counters (window-level).
    n_total_candidate_windows = 0
    n_used_windows = 0
    n_dropped_mismatch_len = 0
    n_dropped_missing_speed = 0
    n_dropped_empty_window = 0
    n_dropped_missing_files = 0

    for ds_dir in sorted(per_dataset.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset_key = _dataset_key_from_folder_name(ds_dir.name)
        if "static" in dataset_key:
            continue
        placement = _placement_from_dataset_key(dataset_key)
        if placement not in allowed_placements:
            continue
        split = _split_by_data_id(dataset_key)
        label = _label_from_placement(placement)

        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        events_csv = ds_dir / "events.csv"
        if not events_csv.exists():
            continue
        ev = pd.read_csv(events_csv)
        if "event_time_sec" not in ev.columns:
            continue
        event_times = ev["event_time_sec"].to_numpy().astype(float)
        n_total_candidate_windows += int(len(event_times))

        speed = _speed_from_dataset(dataset_key)
        if speed == "unknown":
            n_dropped_missing_speed += int(len(event_times))
            continue

        if not csv_path.exists():
            n_dropped_missing_files += int(len(event_times))
            continue

        # Load signal(s)
        t, sig_mag = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        if str(args.features) in ("xyz", "engineered_xyz"):
            _, sx = _load_signal(csv_path, "axis:x")
            _, sy = _load_signal(csv_path, "axis:y")
            _, sz = _load_signal(csv_path, "axis:z")
        for event_time in event_times:
            feats = str(args.features)
            if feats in ("xyz", "engineered_xyz"):
                w = _window_xyz_at_time(
                    t,
                    sx,
                    sy,
                    sz,
                    fs=fs,
                    center_sec=float(event_time),
                    half_window_sec=float(args.half_window_sec),
                )
                # Filter mismatched-length windows for fair comparison with CNN
                if len(w) > 0:
                    raw_len = len(w) // 3  # xyz concatenated
                    if expected_raw_len is None:
                        expected_raw_len = raw_len
                    elif raw_len != expected_raw_len:
                        n_dropped_mismatch_len += 1
                        continue  # skip mismatched window length
                x = _engineered_xyz_features(w, fs=fs) if feats == "engineered_xyz" else w
            else:
                w = _window_at_time(
                    t,
                    sig_mag,
                    fs=fs,
                    center_sec=float(event_time),
                    half_window_sec=float(args.half_window_sec),
                )
                # Filter mismatched-length windows for fair comparison with CNN
                if len(w) > 0:
                    if expected_raw_len is None:
                        expected_raw_len = len(w)
                    elif len(w) != expected_raw_len:
                        n_dropped_mismatch_len += 1
                        continue  # skip mismatched window length
                x = _engineered_1d_features(w, fs=fs) if feats == "engineered_mag" else w
            if len(x) == 0:
                n_dropped_empty_window += 1
                continue
            samples.append(
                Sample(
                    dataset=dataset_key,
                    placement=label,
                    speed=speed,
                    split=split,
                    event_time_sec=float(event_time),
                    x=x.astype(float),
                )
            )
            n_used_windows += 1
            dataset_keys_used.add(dataset_key)

    if not samples:
        raise FileNotFoundError("No samples found. Check --refined-run and data/raw CSV presence.")

    # Build matrices
    placements_sorted = sorted(list(set(s.placement for s in samples)))
    label_to_id = {p: i for i, p in enumerate(placements_sorted)}

    X = np.vstack([s.x for s in samples])
    y = np.array([label_to_id[s.placement] for s in samples], dtype=int)
    split = np.array([s.split for s in samples])

    train_idx = np.where(split == "train")[0]
    test_idx = np.where(split == "test")[0]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Need both train and test samples (Data 1/2 vs Data 3).")

    X_tr = X[train_idx]
    y_tr = y[train_idx]
    X_te = X[test_idx]
    y_te = y[test_idx]

    X_tr, mu, sd = _standardize_fit(X_tr)
    X_te = (X_te - mu) / sd

    W, b = _fit_softmax_regression(
        X_tr,
        y_tr,
        num_classes=len(placements_sorted),
        lr=float(args.lr),
        l2=float(args.l2),
        epochs=int(args.epochs),
        seed=int(args.seed),
    )

    P_te = _predict_proba(X_te, W, b)
    yhat_te = np.argmax(P_te, axis=1)

    P_tr = _predict_proba(X_tr, W, b)
    yhat_tr = np.argmax(P_tr, axis=1)

    train_acc = _accuracy(y_tr, yhat_tr)
    test_acc = _accuracy(y_te, yhat_te)

    # Per-dataset metrics on test split
    test_rows: List[Dict[str, Any]] = []
    for i, idx in enumerate(test_idx):
        s = samples[int(idx)]
        test_rows.append(
            {
                "dataset": s.dataset,
                "placement_true": s.placement,
                "speed": s.speed,
                "event_time_sec": s.event_time_sec,
                "placement_pred": placements_sorted[int(yhat_te[i])],
                **{f"p_{p}": float(P_te[i, label_to_id[p]]) for p in placements_sorted},
            }
        )
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out_root / "test_step_predictions.csv", index=False)

    conf = _confusion(y_te, yhat_te, labels=placements_sorted)
    conf.to_csv(out_root / "confusion_matrix.csv")

    feature_names: List[str] = []
    feats = str(args.features)
    if feats == "engineered_mag":
        feature_names = _engineered_1d_feature_names("mag")
    elif feats == "engineered_xyz":
        feature_names = _engineered_xyz_feature_names()

    model_meta = {
        "refined_run": str(refined_run),
        "features": str(args.features),
        "half_window_sec": float(args.half_window_sec),
        "placements": placements_sorted,
        "feature_dim": int(X.shape[1]),
        "feature_names": feature_names,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "l2": float(args.l2),
        "seed": int(args.seed),
        "drop_report": {
            "n_total_candidate_windows": int(n_total_candidate_windows),
            "n_used_windows": int(n_used_windows),
            "n_dropped_mismatch_len": int(n_dropped_mismatch_len),
            "n_dropped_missing_speed": int(n_dropped_missing_speed),
            "n_dropped_empty_window": int(n_dropped_empty_window),
            "n_dropped_missing_files": int(n_dropped_missing_files),
        },
    }
    (out_root / "result.json").write_text(json.dumps(model_meta, indent=2) + "\n", encoding="utf-8")
    np.savez(out_root / "scaler.npz", mu=mu, sd=sd)
    np.save(out_root / "weights.npy", W.astype(float))
    (out_root / "bias.json").write_text(json.dumps(b.tolist()) + "\n", encoding="utf-8")

    # Fixed-schema experiment artifacts.
    pd.DataFrame({"dataset_key": sorted(dataset_keys_used)}).to_csv(out_root / "datasets_used.csv", index=False)
    (out_root / "drop_report.json").write_text(json.dumps(model_meta["drop_report"], indent=2) + "\n", encoding="utf-8")

    # If it's binary (bag_vs_rest), export which features are most discriminative.
    if label_mode == "bag_vs_rest" and len(placements_sorted) == 2 and feature_names:
        bag_id = label_to_id.get("bag", 0)
        other_id = 1 - int(bag_id)
        w_delta = (W[:, int(bag_id)] - W[:, int(other_id)]).astype(float)
        order = np.argsort(-np.abs(w_delta))

        # mean feature values (train split) for interpretation (before standardization)
        X_tr_raw = X[train_idx].astype(float)
        y_tr_lbl = y[train_idx].astype(int)
        bag_mask = y_tr_lbl == int(bag_id)
        non_mask = y_tr_lbl != int(bag_id)
        mu_bag = np.nanmean(X_tr_raw[bag_mask], axis=0) if np.any(bag_mask) else np.full(X_tr_raw.shape[1], np.nan)
        mu_non = np.nanmean(X_tr_raw[non_mask], axis=0) if np.any(non_mask) else np.full(X_tr_raw.shape[1], np.nan)

        rows: List[Dict[str, Any]] = []
        for j in order[: min(40, len(order))]:
            rows.append(
                {
                    "feature": feature_names[int(j)],
                    "w_delta_bag_minus_nonbag": float(w_delta[int(j)]),
                    "abs_w_delta": float(abs(w_delta[int(j)])),
                    "train_mean_bag": float(mu_bag[int(j)]),
                    "train_mean_non_bag": float(mu_non[int(j)]),
                    "mean_diff_bag_minus_nonbag": float(mu_bag[int(j)] - mu_non[int(j)]),
                }
            )
        pd.DataFrame(rows).to_csv(out_root / "feature_importance.csv", index=False)

    # Summary.md
    lines: List[str] = []
    lines.append("# Phase3 placement classifier (step-window softmax)")
    lines.append("")
    lines.append("This is **not** part of the core Phase3 method; it is a deployment add-on to support:")
    lines.append("- placement switch detection")
    lines.append("- auto expert switching (if needed later)")
    lines.append("")
    lines.append(f"- refined_run: `{refined_run}`")
    lines.append(f"- features: `{args.features}`")
    lines.append(f"- half_window_sec: `{float(args.half_window_sec)}`")
    lines.append(f"- placements: `{', '.join(placements_sorted)}`")
    lines.append(f"- label_mode: `{label_mode}`")
    lines.append("")
    lines.append("## Accuracy")
    lines.append(f"- train_acc: `{train_acc:.4f}`")
    lines.append(f"- test_acc (Data3 holdout): `{test_acc:.4f}`")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- result: `{out_root / 'result.json'}`")
    lines.append(f"- confusion: `{out_root / 'confusion_matrix.csv'}`")
    lines.append(f"- test_step_predictions: `{out_root / 'test_step_predictions.csv'}`")
    lines.append(f"- datasets_used: `{out_root / 'datasets_used.csv'}`")
    lines.append(f"- drop_report: `{out_root / 'drop_report.json'}`")
    if (out_root / "feature_importance.csv").exists():
        lines.append(f"- feature_importance: `{out_root / 'feature_importance.csv'}`")
    lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
