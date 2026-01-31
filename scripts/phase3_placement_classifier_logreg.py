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
        choices=["magnitude", "xyz"],
        help="Feature source. 'xyz' concatenates axis windows (more informative for placement); 'magnitude' is weaker but orientation-robust.",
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
    p.add_argument("--output-dir", default="", help="Default: results/phase3_placement_classifier_<tag>")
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

    samples: List[Sample] = []
    for ds_dir in sorted(per_dataset.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset_key = _dataset_key_from_folder_name(ds_dir.name)
        if "static" in dataset_key:
            continue
        placement = _placement_from_dataset_key(dataset_key)
        if placement not in allowed_placements:
            continue
        speed = _speed_from_dataset(dataset_key)
        if speed == "unknown":
            continue
        split = _split_by_data_id(dataset_key)

        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        if not csv_path.exists():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.exists():
            continue
        ev = pd.read_csv(events_csv)
        if "event_time_sec" not in ev.columns:
            continue
        # Load signal(s)
        t, sig_mag = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        if str(args.features) == "xyz":
            _, sx = _load_signal(csv_path, "axis:x")
            _, sy = _load_signal(csv_path, "axis:y")
            _, sz = _load_signal(csv_path, "axis:z")
        for event_time in ev["event_time_sec"].to_numpy().astype(float):
            if str(args.features) == "xyz":
                x = _window_xyz_at_time(
                    t,
                    sx,
                    sy,
                    sz,
                    fs=fs,
                    center_sec=float(event_time),
                    half_window_sec=float(args.half_window_sec),
                )
            else:
                x = _window_at_time(
                    t,
                    sig_mag,
                    fs=fs,
                    center_sec=float(event_time),
                    half_window_sec=float(args.half_window_sec),
                )
            if len(x) == 0:
                continue
            samples.append(
                Sample(
                    dataset=dataset_key,
                    placement=placement,
                    speed=speed,
                    split=split,
                    event_time_sec=float(event_time),
                    x=x.astype(float),
                )
            )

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

    model_meta = {
        "refined_run": str(refined_run),
        "features": str(args.features),
        "half_window_sec": float(args.half_window_sec),
        "placements": placements_sorted,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "l2": float(args.l2),
        "seed": int(args.seed),
    }
    (out_root / "result.json").write_text(json.dumps(model_meta, indent=2) + "\n", encoding="utf-8")
    np.savez(out_root / "scaler.npz", mu=mu, sd=sd)
    np.save(out_root / "weights.npy", W.astype(float))
    (out_root / "bias.json").write_text(json.dumps(b.tolist()) + "\n", encoding="utf-8")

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
    lines.append("")
    lines.append("## Accuracy")
    lines.append(f"- train_acc: `{train_acc:.4f}`")
    lines.append(f"- test_acc (Data3 holdout): `{test_acc:.4f}`")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- result: `{out_root / 'result.json'}`")
    lines.append(f"- confusion: `{out_root / 'confusion_matrix.csv'}`")
    lines.append(f"- test_step_predictions: `{out_root / 'test_step_predictions.csv'}`")
    lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
