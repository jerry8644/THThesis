#!/usr/bin/env python3
"""
1D-CNN placement classifier — learns directly from raw XYZ signal windows.

Comparison baseline against the engineered-features logistic regression in
phase3_placement_classifier_logreg.py.  All numerics are pure NumPy (no
PyTorch / TensorFlow).

Architecture
------------
Input  : (batch, 3, T)         — 3 accelerometer channels, T time-steps
Conv1D : (n_filters, 3, K)     → (batch, n_filters, T-K+1)
ReLU
GAP    : global average pool   → (batch, n_filters)
FC     : (n_filters, C)        → (batch, num_classes)
Softmax + cross-entropy loss

Training: mini-batch SGD with L2 weight decay.
"""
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

# ---------------------------------------------------------------------------
# Repo / venv bootstrap (same pattern as every other script)
# ---------------------------------------------------------------------------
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

# ===================================================================
# Data helpers (shared with logreg script)
# ===================================================================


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
    """Extract a zero-mean window from *sig* centred on *center_sec*."""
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


# ===================================================================
# CNN building blocks (pure NumPy)
# ===================================================================


def _conv1d_forward(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """
    Parameters
    ----------
    X : (N, C_in, T)
    W : (C_out, C_in, K)
    b : (C_out,)

    Returns
    -------
    out : (N, C_out, T - K + 1)
    """
    N, C_in, T = X.shape
    C_out, _, K = W.shape
    T_out = T - K + 1

    # im2col: build a (N, C_in*K, T_out) matrix of sliding windows
    cols = np.empty((N, C_in * K, T_out), dtype=X.dtype)
    for j in range(T_out):
        cols[:, :, j] = X[:, :, j:j + K].reshape(N, -1)

    # W reshaped to (C_out, C_in*K)
    W_flat = W.reshape(C_out, -1)  # (C_out, C_in*K)

    # out[n, f, t] = W_flat[f] @ cols[n, :, t] + b[f]
    # Vectorised: (C_out, C_in*K) @ (N, C_in*K, T_out) -> (N, C_out, T_out)
    out = np.einsum("fk,nkt->nft", W_flat, cols) + b.reshape(1, -1, 1)
    return out


def _conv1d_backward(
    dout: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parameters
    ----------
    dout : (N, C_out, T_out)
    X    : (N, C_in, T)
    W    : (C_out, C_in, K)

    Returns
    -------
    dX : (N, C_in, T)
    dW : (C_out, C_in, K)
    db : (C_out,)
    """
    N, C_in, T = X.shape
    C_out, _, K = W.shape
    T_out = T - K + 1

    # im2col (same as forward)
    cols = np.empty((N, C_in * K, T_out), dtype=X.dtype)
    for j in range(T_out):
        cols[:, :, j] = X[:, :, j:j + K].reshape(N, -1)

    W_flat = W.reshape(C_out, -1)  # (C_out, C_in*K)

    # db: sum over batch & spatial
    db = dout.sum(axis=(0, 2))  # (C_out,)

    # dW_flat: (C_out, C_in*K)
    # dout: (N, C_out, T_out),  cols: (N, C_in*K, T_out)
    dW_flat = np.einsum("nft,nkt->fk", dout, cols)
    dW = dW_flat.reshape(W.shape)

    # dcols: (N, C_in*K, T_out) = W_flat.T @ dout (per sample)
    dcols = np.einsum("fk,nft->nkt", W_flat, dout)

    # col2im: scatter dcols back to dX
    dX = np.zeros_like(X)
    for j in range(T_out):
        dX[:, :, j:j + K] += dcols[:, :, j].reshape(N, C_in, K)

    return dX, dW, db


def _relu_forward(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_backward(dout: np.ndarray, x: np.ndarray) -> np.ndarray:
    return dout * (x > 0).astype(dout.dtype)


def _gap_forward(x: np.ndarray) -> np.ndarray:
    """Global average pool over last axis: (N, C, T) -> (N, C)."""
    return x.mean(axis=2)


def _gap_backward(dout: np.ndarray, T: int) -> np.ndarray:
    """(N, C) -> (N, C, T): uniform spread."""
    return np.repeat(dout[:, :, np.newaxis], T, axis=2) / T


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -50.0, 50.0))
    return ez / np.sum(ez, axis=1, keepdims=True)


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(y), k), dtype=float)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def _cross_entropy_loss(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    N = len(y)
    logp = np.log(probs[np.arange(N), y.astype(int)] + eps)
    return float(-np.mean(logp))


# ===================================================================
# CNN model container
# ===================================================================


@dataclass
class CNN1D:
    """2-layer 1D-CNN for classification.

    Architecture:
        Conv1D(c_in -> n_filters, K) -> ReLU ->
        Conv1D(n_filters -> n_filters2, K2) -> ReLU ->
        GlobalAveragePool -> Dropout(p) -> FC(n_filters2, num_classes) -> Softmax
    """
    W_conv1: np.ndarray   # (n_filters, C_in, K)
    b_conv1: np.ndarray   # (n_filters,)
    W_conv2: np.ndarray   # (n_filters2, n_filters, K2)
    b_conv2: np.ndarray   # (n_filters2,)
    W_fc: np.ndarray      # (n_filters2, num_classes)
    b_fc: np.ndarray      # (num_classes,)
    dropout_p: float = 0.2


def _init_cnn(
    c_in: int,
    n_filters: int,
    kernel_size: int,
    num_classes: int,
    rng: np.random.Generator,
    n_filters2: int = 0,
    kernel_size2: int = 5,
    dropout_p: float = 0.2,
) -> CNN1D:
    """Kaiming (He) init for conv layers, zero-init for biases."""
    if n_filters2 <= 0:
        n_filters2 = n_filters * 2  # default: double the filters in layer 2

    fan_in_1 = c_in * kernel_size
    std_1 = float(np.sqrt(2.0 / fan_in_1))
    W_conv1 = rng.normal(0, std_1, (n_filters, c_in, kernel_size)).astype(float)
    b_conv1 = np.zeros(n_filters, dtype=float)

    fan_in_2 = n_filters * kernel_size2
    std_2 = float(np.sqrt(2.0 / fan_in_2))
    W_conv2 = rng.normal(0, std_2, (n_filters2, n_filters, kernel_size2)).astype(float)
    b_conv2 = np.zeros(n_filters2, dtype=float)

    fan_in_fc = n_filters2
    std_fc = float(np.sqrt(2.0 / fan_in_fc))
    W_fc = rng.normal(0, std_fc, (n_filters2, num_classes)).astype(float)
    b_fc = np.zeros(num_classes, dtype=float)

    return CNN1D(
        W_conv1=W_conv1, b_conv1=b_conv1,
        W_conv2=W_conv2, b_conv2=b_conv2,
        W_fc=W_fc, b_fc=b_fc,
        dropout_p=dropout_p,
    )


def _forward(
    model: CNN1D,
    X: np.ndarray,
    training: bool = False,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full forward pass through 2-layer CNN.

    Parameters
    ----------
    X : (N, C_in, T)
    training : if True, apply dropout
    rng : random generator for dropout mask

    Returns
    -------
    probs : (N, num_classes)
    cache : intermediate activations for backprop
    """
    # --- Layer 1: Conv -> ReLU ---
    z_conv1 = _conv1d_forward(X, model.W_conv1, model.b_conv1)   # (N, F1, T')
    a_conv1 = _relu_forward(z_conv1)                              # (N, F1, T')

    # --- Layer 2: Conv -> ReLU ---
    z_conv2 = _conv1d_forward(a_conv1, model.W_conv2, model.b_conv2)  # (N, F2, T'')
    a_conv2 = _relu_forward(z_conv2)                                   # (N, F2, T'')

    # --- GAP ---
    h = _gap_forward(a_conv2)                                     # (N, F2)

    # --- Dropout (training only) ---
    if training and model.dropout_p > 0 and rng is not None:
        drop_mask = (rng.random(h.shape) >= model.dropout_p).astype(float)
        h_drop = h * drop_mask / (1.0 - model.dropout_p)
    else:
        drop_mask = np.ones_like(h)
        h_drop = h

    # --- FC ---
    logits = h_drop @ model.W_fc + model.b_fc.reshape(1, -1)     # (N, C)
    probs = _softmax(logits)                                      # (N, C)

    cache = {
        "X": X,
        "z_conv1": z_conv1, "a_conv1": a_conv1,
        "z_conv2": z_conv2, "a_conv2": a_conv2,
        "h": h, "h_drop": h_drop, "drop_mask": drop_mask,
        "logits": logits, "probs": probs,
    }
    return probs, cache


def _backward(
    model: CNN1D,
    cache: Dict[str, Any],
    y: np.ndarray,
    l2: float,
) -> Dict[str, np.ndarray]:
    """Backprop through 2-layer CNN; returns parameter gradients."""
    N = len(y)
    probs = cache["probs"]
    Y = _one_hot(y, probs.shape[1])

    # ---- FC layer ----
    d_logits = (probs - Y) / N                                        # (N, C)
    dW_fc = cache["h_drop"].T @ d_logits + l2 * model.W_fc           # (F2, C)
    db_fc = d_logits.sum(axis=0)                                       # (C,)
    dh_drop = d_logits @ model.W_fc.T                                  # (N, F2)

    # ---- Dropout ----
    dh = dh_drop * cache["drop_mask"] / max(1e-12, 1.0 - model.dropout_p)

    # ---- GAP ----
    T_out2 = cache["a_conv2"].shape[2]
    da_conv2 = _gap_backward(dh, T_out2)                               # (N, F2, T'')

    # ---- ReLU (layer 2) ----
    dz_conv2 = _relu_backward(da_conv2, cache["z_conv2"])              # (N, F2, T'')

    # ---- Conv1D (layer 2) ----
    da_conv1, dW_conv2, db_conv2 = _conv1d_backward(
        dz_conv2, cache["a_conv1"], model.W_conv2,
    )
    dW_conv2 += l2 * model.W_conv2

    # ---- ReLU (layer 1) ----
    dz_conv1 = _relu_backward(da_conv1, cache["z_conv1"])              # (N, F1, T')

    # ---- Conv1D (layer 1) ----
    _, dW_conv1, db_conv1 = _conv1d_backward(
        dz_conv1, cache["X"], model.W_conv1,
    )
    dW_conv1 += l2 * model.W_conv1

    return {
        "dW_conv1": dW_conv1, "db_conv1": db_conv1,
        "dW_conv2": dW_conv2, "db_conv2": db_conv2,
        "dW_fc": dW_fc, "db_fc": db_fc,
    }


def _sgd_step(model: CNN1D, grads: Dict[str, np.ndarray], lr: float) -> None:
    model.W_conv1 -= lr * grads["dW_conv1"]
    model.b_conv1 -= lr * grads["db_conv1"]
    model.W_conv2 -= lr * grads["dW_conv2"]
    model.b_conv2 -= lr * grads["db_conv2"]
    model.W_fc -= lr * grads["dW_fc"]
    model.b_fc -= lr * grads["db_fc"]


# ===================================================================
# Evaluation helpers
# ===================================================================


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
    return pd.DataFrame(
        m,
        index=[f"true:{x}" for x in labels],
        columns=[f"pred:{x}" for x in labels],
    )


# ===================================================================
# Data sample
# ===================================================================


@dataclass(frozen=True)
class Sample:
    dataset: str
    placement: str
    speed: str
    split: str
    event_time_sec: float
    x: np.ndarray      # shape (3, T) — raw xyz window, zero-mean per axis
    window_len: int


# ===================================================================
# Argument parsing
# ===================================================================


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train a 1D-CNN placement classifier on raw XYZ windows "
            "(comparison against engineered-feature logistic regression)."
        ),
    )
    p.add_argument(
        "--refined-run", required=True,
        help="Refined output dir containing per_dataset/*/events.csv.",
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-filters", type=int, default=32)
    p.add_argument("--kernel-size", type=int, default=7)
    p.add_argument("--n-filters2", type=int, default=64,
                   help="Number of filters in the second conv layer (default: 64).")
    p.add_argument("--kernel-size2", type=int, default=5,
                   help="Kernel size for the second conv layer (default: 5).")
    p.add_argument("--dropout", type=float, default=0.2,
                   help="Dropout probability after GAP (default: 0.2).")
    p.add_argument(
        "--placements", default="right_pocket,left_pocket,handheld",
        help="Comma-separated placements to include.",
    )
    p.add_argument(
        "--output-dir", default="",
        help="Default: results/phase3/phase3_placement_cnn_<timestamp>",
    )
    return p.parse_args()


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    per_dataset = refined_run / "per_dataset"
    if not per_dataset.exists():
        raise FileNotFoundError(f"Missing per_dataset in {refined_run}")

    allowed_placements = [x.strip() for x in str(args.placements).split(",") if x.strip()]
    if not allowed_placements:
        raise ValueError("--placements must be non-empty")

    out_root = (
        Path(args.output_dir)
        if args.output_dir
        else (REPO_ROOT / "results" / "phase3" / f"phase3_placement_cnn_{_now_tag()}")
    )
    out_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1.  Collect raw XYZ windows
    # ------------------------------------------------------------------
    samples: List[Sample] = []
    expected_len: int | None = None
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

        t, _ = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        _, sx = _load_signal(csv_path, "axis:x")
        _, sy = _load_signal(csv_path, "axis:y")
        _, sz = _load_signal(csv_path, "axis:z")

        for event_time in event_times:
            wx = _window_at_time(t, sx, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(args.half_window_sec))
            wy = _window_at_time(t, sy, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(args.half_window_sec))
            wz = _window_at_time(t, sz, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(args.half_window_sec))
            if len(wx) == 0 or len(wy) == 0 or len(wz) == 0:
                n_dropped_empty_window += 1
                continue
            wlen = len(wx)
            if expected_len is None:
                expected_len = wlen
            if wlen != expected_len:
                n_dropped_mismatch_len += 1
                continue  # skip windows of mismatched length (variable fs)

            xyz = np.stack([wx, wy, wz], axis=0)  # (3, T)
            samples.append(
                Sample(
                    dataset=dataset_key,
                    placement=placement,
                    speed=speed,
                    split=split,
                    event_time_sec=float(event_time),
                    x=xyz.astype(float),
                    window_len=wlen,
                ),
            )
            n_used_windows += 1
            dataset_keys_used.add(dataset_key)

    if not samples:
        raise FileNotFoundError(
            "No samples found. Check --refined-run and data/raw CSV presence."
        )

    window_len = samples[0].window_len
    print(
        f"[CNN] Collected {len(samples)} samples  |  "
        f"window_len={window_len}  |  shape per sample: (3, {window_len})"
    )

    # ------------------------------------------------------------------
    # 2.  Build train / test arrays
    # ------------------------------------------------------------------
    placements_sorted = sorted(set(s.placement for s in samples))
    label_to_id = {p: i for i, p in enumerate(placements_sorted)}
    num_classes = len(placements_sorted)

    X_all = np.stack([s.x for s in samples])   # (N, 3, T)
    y_all = np.array([label_to_id[s.placement] for s in samples], dtype=int)
    split_arr = np.array([s.split for s in samples])

    train_idx = np.where(split_arr == "train")[0]
    test_idx = np.where(split_arr == "test")[0]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Need both train and test samples (Data 1/2 vs Data 3).")

    X_tr = X_all[train_idx].astype(float)
    y_tr = y_all[train_idx]
    X_te = X_all[test_idx].astype(float)
    y_te = y_all[test_idx]

    # Per-channel standardisation (fit on train, apply to test)
    # Compute mean/std per channel across all train samples & time-steps
    tr_mean = X_tr.mean(axis=(0, 2), keepdims=True)  # (1, 3, 1)
    tr_std = X_tr.std(axis=(0, 2), keepdims=True)
    tr_std[tr_std == 0] = 1.0
    X_tr = (X_tr - tr_mean) / tr_std
    X_te = (X_te - tr_mean) / tr_std

    print(
        f"[CNN] Train: {len(X_tr)}  Test: {len(X_te)}  "
        f"Classes: {placements_sorted}"
    )

    # ------------------------------------------------------------------
    # 3.  Initialise & train CNN
    # ------------------------------------------------------------------
    rng = np.random.default_rng(int(args.seed))
    model = _init_cnn(
        c_in=3,
        n_filters=int(args.n_filters),
        kernel_size=int(args.kernel_size),
        num_classes=num_classes,
        rng=rng,
        n_filters2=int(args.n_filters2),
        kernel_size2=int(args.kernel_size2),
        dropout_p=float(args.dropout),
    )

    n_train = len(X_tr)
    batch_size = int(args.batch_size)
    lr = float(args.lr)
    l2 = float(args.l2)
    epochs = int(args.epochs)

    idx = np.arange(n_train)
    loss_history: List[float] = []

    for epoch in range(epochs):
        rng.shuffle(idx)
        epoch_losses: List[float] = []
        for start in range(0, n_train, batch_size):
            j = idx[start : start + batch_size]
            Xb = X_tr[j]
            yb = y_tr[j]

            probs, cache = _forward(model, Xb, training=True, rng=rng)
            loss = _cross_entropy_loss(probs, yb)
            epoch_losses.append(loss)

            grads = _backward(model, cache, yb, l2)
            _sgd_step(model, grads, lr)

        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            # Quick train accuracy (no dropout)
            P_tr, _ = _forward(model, X_tr, training=False)
            tr_acc = _accuracy(y_tr, np.argmax(P_tr, axis=1))
            print(
                f"  epoch {epoch + 1:4d}/{epochs}  "
                f"loss={avg_loss:.4f}  train_acc={tr_acc:.4f}"
            )

    # ------------------------------------------------------------------
    # 4.  Evaluate
    # ------------------------------------------------------------------
    P_tr, _ = _forward(model, X_tr, training=False)
    yhat_tr = np.argmax(P_tr, axis=1)
    train_acc = _accuracy(y_tr, yhat_tr)

    P_te, _ = _forward(model, X_te, training=False)
    yhat_te = np.argmax(P_te, axis=1)
    test_acc = _accuracy(y_te, yhat_te)

    print(f"\n[CNN] Final  train_acc={train_acc:.4f}  test_acc={test_acc:.4f}")

    # ------------------------------------------------------------------
    # 5.  Save outputs
    # ------------------------------------------------------------------
    # confusion_matrix.csv
    conf = _confusion(y_te, yhat_te, labels=placements_sorted)
    conf.to_csv(out_root / "confusion_matrix.csv")

    # result.json
    result: Dict[str, Any] = {
        "features": "1d_cnn_raw_xyz",
        "architecture": (
            f"Conv1D({args.n_filters},3,{args.kernel_size})->ReLU->"
            f"Conv1D({args.n_filters2},{args.n_filters},{args.kernel_size2})->ReLU->"
            f"GAP->Dropout({args.dropout})->FC({args.n_filters2},{num_classes})->Softmax"
        ),
        "refined_run": str(refined_run),
        "half_window_sec": float(args.half_window_sec),
        "window_len": int(window_len),
        "placements": placements_sorted,
        "num_classes": num_classes,
        "n_filters": int(args.n_filters),
        "kernel_size": int(args.kernel_size),
        "epochs": epochs,
        "lr": lr,
        "l2": l2,
        "batch_size": batch_size,
        "seed": int(args.seed),
        "train_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "final_loss": float(loss_history[-1]) if loss_history else float("nan"),
        "drop_report": {
            "n_total_candidate_windows": int(n_total_candidate_windows),
            "n_used_windows": int(n_used_windows),
            "n_dropped_mismatch_len": int(n_dropped_mismatch_len),
            "n_dropped_missing_speed": int(n_dropped_missing_speed),
            "n_dropped_empty_window": int(n_dropped_empty_window),
            "n_dropped_missing_files": int(n_dropped_missing_files),
        },
    }
    (out_root / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    pd.DataFrame({"dataset_key": sorted(dataset_keys_used)}).to_csv(out_root / "datasets_used.csv", index=False)
    (out_root / "drop_report.json").write_text(json.dumps(result["drop_report"], indent=2) + "\n", encoding="utf-8")

    # loss_history.json (useful for convergence plots)
    (out_root / "loss_history.json").write_text(
        json.dumps(loss_history) + "\n", encoding="utf-8",
    )

    # Save model weights
    np.savez(
        out_root / "model.npz",
        W_conv1=model.W_conv1,
        b_conv1=model.b_conv1,
        W_conv2=model.W_conv2,
        b_conv2=model.b_conv2,
        W_fc=model.W_fc,
        b_fc=model.b_fc,
        tr_mean=tr_mean.squeeze(),
        tr_std=tr_std.squeeze(),
    )

    # summary.md
    lines: List[str] = [
        "# Phase3 placement classifier — 1D-CNN on raw XYZ",
        "",
        "Comparison against the engineered-feature logistic regression approach.",
        "The question: *Does a learned representation from raw signals outperform",
        "hand-crafted features for placement classification?*",
        "",
        "## Architecture",
        "",
        f"- Input: `(batch, 3, {window_len})`",
        f"- Conv1D layer 1: `{args.n_filters}` filters, kernel `{args.kernel_size}`, stride 1",
        "- ReLU",
        f"- Conv1D layer 2: `{args.n_filters2}` filters, kernel `{args.kernel_size2}`, stride 1",
        "- ReLU",
        f"- Global Average Pool -> `(batch, {args.n_filters2})`",
        f"- Dropout(p={args.dropout})",
        f"- FC -> `(batch, {num_classes})`  (classes: {', '.join(placements_sorted)})",
        "- Softmax + cross-entropy",
        "",
        "## Training",
        "",
        f"- epochs: `{epochs}`",
        f"- batch_size: `{batch_size}`",
        f"- lr: `{lr}`",
        f"- l2: `{l2}`",
        f"- seed: `{args.seed}`",
        "",
        "## Results",
        "",
        f"- **train_acc**: `{train_acc:.4f}`",
        f"- **test_acc** (Data 3 holdout): `{test_acc:.4f}`",
    ]
    if loss_history:
        lines.append(f"- final train loss: `{loss_history[-1]:.4f}`")
    lines.extend([
        "",
        "## Confusion matrix (test)",
        "",
        "```",
        conf.to_string(),
        "```",
        "",
        "## Comparison note",
        "",
        "The logreg classifier uses 63 hand-crafted statistical/spectral features per",
        "window (RMS, MAD, STD, P95, P99, crest, ZCR, skew, kurt, spectral-band ratios,",
        "cross-axis correlations).  This CNN receives only the raw (3, T) signal and must",
        "learn all discriminative features internally.  Comparing test_acc between the two",
        "scripts reveals whether the manual feature set captures the essential placement",
        "signal or misses patterns a data-driven model can exploit.",
        "",
        "## Artifacts",
        "",
        f"- result: `{out_root / 'result.json'}`",
        f"- confusion: `{out_root / 'confusion_matrix.csv'}`",
        f"- loss_history: `{out_root / 'loss_history.json'}`",
        f"- model: `{out_root / 'model.npz'}`",
        f"- datasets_used: `{out_root / 'datasets_used.csv'}`",
        f"- drop_report: `{out_root / 'drop_report.json'}`",
        "",
    ])
    (out_root / "summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8",
    )

    print(f"\n[CNN] Outputs saved to {out_root}")
    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
