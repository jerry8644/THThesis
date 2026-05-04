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


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parents[2], here.parents[1]]:
        if (cand / "data" / "raw").exists():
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

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def _standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def _logreg_fit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    lr: float = 0.2,
    l2: float = 1e-2,
    epochs: int = 200,
    batch: int = 2048,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(int(seed))
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    idx = np.arange(n)
    for _ in range(int(epochs)):
        rng.shuffle(idx)
        for start in range(0, n, int(batch)):
            j = idx[start : start + int(batch)]
            Xb = X[j]
            yb = y[j]
            p = _sigmoid(Xb @ w + b)
            # gradients
            gw = (Xb.T @ (p - yb)) / max(1, len(j)) + float(l2) * w
            gb = float(np.mean(p - yb))
            w -= float(lr) * gw
            b -= float(lr) * gb
    return w, float(b)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(int)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(y_score))
    # Mann-Whitney U -> AUC
    sum_ranks_pos = float(np.sum(ranks[pos]))
    U = sum_ranks_pos - (n_pos * (n_pos - 1) / 2.0)
    return float(U / (n_pos * n_neg))


def _f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float = 0.5) -> float:
    y_pred = (y_score >= float(thr)).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    if tp == 0:
        return 0.0
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    if prec + rec == 0:
        return 0.0
    return float(2 * prec * rec / (prec + rec))


def _window_matrix(sig: np.ndarray, half: int) -> np.ndarray:
    # shape (n, 2*half+1)
    n = len(sig)
    w = 2 * half + 1
    X = np.zeros((n, w), dtype=float)
    for i in range(w):
        shift = i - half
        if shift < 0:
            X[-shift:, i] = sig[: n + shift]
        elif shift > 0:
            X[: n - shift, i] = sig[shift:]
        else:
            X[:, i] = sig
    return X


def _load_events(events_dir: Path, proxy: str, dataset: str) -> np.ndarray:
    p = events_dir / proxy / dataset.replace("/", "__") / "events.csv"
    if not p.exists():
        return np.array([], dtype=int)
    df = pd.read_csv(p)
    if "event_index" not in df.columns:
        return np.array([], dtype=int)
    return df["event_index"].to_numpy().astype(int)


def _label_from_events(n: int, event_idxs: np.ndarray, tol: int) -> np.ndarray:
    y = np.zeros(n, dtype=int)
    if len(event_idxs) == 0:
        return y
    for idx in event_idxs:
        lo = max(0, int(idx) - int(tol))
        hi = min(n, int(idx) + int(tol) + 1)
        y[lo:hi] = 1
    return y


def _scan_datasets(events_dir: Path, proxy: str) -> List[str]:
    root = events_dir / proxy
    if not root.exists():
        return []
    datasets: List[str] = []
    for p in sorted(root.glob("*/events.csv")):
        name = p.parent.name.replace("__", "/")
        datasets.append(name)
    return datasets


def _split_train_test(datasets: List[str]) -> Tuple[List[str], List[str]]:
    # Train: Data 1/2; Test: Data 3
    train: List[str] = []
    test: List[str] = []
    for d in datasets:
        if d.endswith("Data 3"):
            test.append(d)
        else:
            train.append(d)
    return train, test


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase3 learnability: simple numpy logistic regression on proxy event labels.")
    p.add_argument("--events-dir", required=True, help="Output dir from phase3_prepare_event_labels.py")
    p.add_argument("--proxy", required=True, help="Proxy folder name (e.g., emd_zero_crossing_magnitude)")
    p.add_argument("--signal", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument(
        "--dataset-prefix",
        action="append",
        default=[],
        help=(
            "Optional: only include datasets whose key starts with this prefix (repeatable). "
            "Example: --dataset-prefix iphone_walk_left_pocket_"
        ),
    )
    p.add_argument(
        "--train-prefix",
        action="append",
        default=[],
        help=(
            "Optional: explicitly define which dataset prefixes go to TRAIN (repeatable). "
            "If set (or --test-prefix is set), the default split-by-Data3 is overridden."
        ),
    )
    p.add_argument(
        "--test-prefix",
        action="append",
        default=[],
        help=(
            "Optional: explicitly define which dataset prefixes go to TEST (repeatable). "
            "If set (or --train-prefix is set), the default split-by-Data3 is overridden."
        ),
    )
    p.add_argument(
        "--train-ids",
        default="Data 1,Data 2",
        help="When using --train-prefix/--test-prefix: comma-separated data IDs for TRAIN (default: Data 1,Data 2).",
    )
    p.add_argument(
        "--test-ids",
        default="Data 3",
        help="When using --train-prefix/--test-prefix: comma-separated data IDs for TEST (default: Data 3).",
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--l2", type=float, default=1e-2)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_learnability_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    events_dir = Path(str(args.events_dir))
    proxy = str(args.proxy)
    out_root = Path(str(args.output_dir)) if args.output_dir else (REPO_ROOT / "results" / f"phase3_learnability_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = _scan_datasets(events_dir, proxy)
    if not datasets:
        raise FileNotFoundError(f"No datasets found under {events_dir/proxy}")

    train_prefixes = [str(p) for p in (args.train_prefix or []) if str(p).strip()]
    test_prefixes = [str(p) for p in (args.test_prefix or []) if str(p).strip()]

    prefixes = [str(p) for p in (args.dataset_prefix or []) if str(p).strip()]
    if prefixes:
        datasets = [d for d in datasets if any(d.startswith(p) for p in prefixes)]
        if not datasets:
            raise FileNotFoundError(f"No datasets matched --dataset-prefix={prefixes} under {events_dir/proxy}")

    if train_prefixes or test_prefixes:
        train_ids = [x.strip() for x in str(args.train_ids).split(",") if x.strip()]
        test_ids = [x.strip() for x in str(args.test_ids).split(",") if x.strip()]
        if not train_ids or not test_ids:
            raise ValueError("--train-ids/--test-ids must be non-empty when using --train-prefix/--test-prefix")

        def is_train(d: str) -> bool:
            return any(d.startswith(p) for p in train_prefixes) and any(d.endswith(i) for i in train_ids)

        def is_test(d: str) -> bool:
            return any(d.startswith(p) for p in test_prefixes) and any(d.endswith(i) for i in test_ids)

        train_ds = [d for d in datasets if is_train(d)]
        test_ds = [d for d in datasets if is_test(d)]
        if not train_ds:
            raise FileNotFoundError(f"No TRAIN datasets matched train_prefix={train_prefixes} train_ids={train_ids}")
        if not test_ds:
            raise FileNotFoundError(f"No TEST datasets matched test_prefix={test_prefixes} test_ids={test_ids}")
    else:
        train_ds, test_ds = _split_train_test(datasets)

    # build matrices
    X_tr_list: List[np.ndarray] = []
    y_tr_list: List[np.ndarray] = []
    X_te_list: List[np.ndarray] = []
    y_te_list: List[np.ndarray] = []
    test_chunks: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []

    for split, ds_list in [("train", train_ds), ("test", test_ds)]:
        for dataset in ds_list:
            csv_path = REPO_ROOT / "data" / "raw" / dataset / "Raw Data.csv"
            t, sig = _load_signal(csv_path, str(args.signal))
            fs = _sampling_rate(t)
            half = int(round(float(args.half_window_sec) * float(fs)))
            tol = int(round(float(args.label_tol_sec) * float(fs)))
            event_idxs = _load_events(events_dir, proxy, dataset)
            y = _label_from_events(len(t), event_idxs, tol=tol)
            X = _window_matrix(sig.astype(float), half=half)
            # Avoid edge artifacts from zero-padding in _window_matrix:
            # only keep indices where the full window exists.
            if half > 0 and len(t) > 2 * half:
                sl = slice(half, len(t) - half)
                X = X[sl]
                y = y[sl]
            else:
                X = X[:0]
                y = y[:0]

            speed = _speed_from_dataset(dataset)
            meta_rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "speed": speed,
                    "n_samples": int(len(t)),
                    "event_count": int(len(event_idxs)),
                    "positive_rate": float(np.mean(y)),
                    "fs_hz": float(fs),
                    "half_window_sec": float(args.half_window_sec),
                    "label_tol_sec": float(args.label_tol_sec),
                }
            )

            if split == "train":
                X_tr_list.append(X)
                y_tr_list.append(y)
            else:
                X_te_list.append(X)
                y_te_list.append(y)
                test_chunks.append({"dataset": dataset, "speed": speed, "X": X, "y": y})

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list).astype(float)
    X_te = np.vstack(X_te_list)
    y_te = np.concatenate(y_te_list).astype(int)

    X_tr, mu, sd = _standardize(X_tr)
    X_te = (X_te - mu) / sd

    w, b = _logreg_fit(
        X_tr,
        y_tr,
        lr=float(args.lr),
        l2=float(args.l2),
        epochs=int(args.epochs),
        seed=int(args.seed),
    )
    p_te = _sigmoid(X_te @ w + b)

    auc = _roc_auc(y_te, p_te)
    f1 = _f1_at_threshold(y_te, p_te, thr=0.5)

    per_dataset_rows: List[Dict[str, Any]] = []
    aucs_ds: List[float] = []
    f1s_ds: List[float] = []
    for ch in test_chunks:
        Xc = (ch["X"] - mu) / sd
        pc = _sigmoid(Xc @ w + b)
        yc = ch["y"].astype(int)
        auc_c = _roc_auc(yc, pc)
        f1_c = _f1_at_threshold(yc, pc, thr=0.5)
        per_dataset_rows.append(
            {
                "dataset": ch["dataset"],
                "speed": ch["speed"],
                "n": int(len(yc)),
                "positive_rate": float(np.mean(yc)) if len(yc) else float("nan"),
                "auc": float(auc_c),
                "f1@0.5": float(f1_c),
            }
        )
        if np.isfinite(auc_c):
            aucs_ds.append(float(auc_c))
        if np.isfinite(f1_c):
            f1s_ds.append(float(f1_c))

    auc_macro = float(np.mean(aucs_ds)) if aucs_ds else float("nan")
    f1_macro = float(np.mean(f1s_ds)) if f1s_ds else float("nan")

    out = {
        "proxy": proxy,
        "signal": str(args.signal),
        "half_window_sec": float(args.half_window_sec),
        "label_tol_sec": float(args.label_tol_sec),
        "train_n": int(len(y_tr)),
        "test_n": int(len(y_te)),
        "test_positive_rate": float(np.mean(y_te)),
        "auc": float(auc),
        "auc_macro_dataset": float(auc_macro),
        "f1@0.5": float(f1),
        "f1_macro_dataset": float(f1_macro),
        "l2": float(args.l2),
        "lr": float(args.lr),
        "epochs": int(args.epochs),
        "seed": int(args.seed),
    }
    (out_root / "result.json").write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding="utf-8")
    pd.DataFrame(meta_rows).to_csv(out_root / "dataset_meta.csv", index=False)
    pd.DataFrame(per_dataset_rows).to_csv(out_root / "test_metrics_by_dataset.csv", index=False)
    np.savez(out_root / "scaler.npz", mu=mu, sd=sd)
    np.save(out_root / "weights.npy", w)
    (out_root / "bias.txt").write_text(f"{b}\n", encoding="utf-8")

    md = [
        "# Phase3 Learnability (LogReg, numpy)",
        "",
        f"- proxy: `{proxy}`",
        f"- signal: `{args.signal}`",
        f"- half_window_sec: {float(args.half_window_sec):.2f}",
        f"- label_tol_sec: {float(args.label_tol_sec):.2f}",
        "",
        "## Test metrics",
        f"- AUC: {float(auc):.3f}",
        f"- F1@0.5: {float(f1):.3f}",
        "",
        "## Artifacts",
        f"- `{out_root / 'result.json'}`",
        f"- `{out_root / 'dataset_meta.csv'}`",
        f"- `{out_root / 'test_metrics_by_dataset.csv'}`",
        f"- `{out_root / 'scaler.npz'}`",
        f"- `{out_root / 'weights.npy'}`",
    ]
    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
