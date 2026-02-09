#!/usr/bin/env python3
"""Leave-One-Session-Out (LOSO) cross-validation for placement classifiers.

Runs 3 folds (test on Data 1, Data 2, Data 3 respectively), collects
per-fold accuracy, and reports mean +/- std with a McNemar test comparing
CNN vs LogReg.

Usage:
    python scripts/phase3_placement_cv.py \
        --refined-run results/phase3/phase3_refined_global_20260131_2128__derivative_phase_magnitude \
        --placements right_pocket,left_pocket,handheld \
        --output-dir results/phase3/phase3_placement_cv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset

from scripts.phase3_placement_classifier_logreg import (
    _dataset_key_from_folder_name,
    _engineered_xyz_features,
    _fit_softmax_regression,
    _placement_from_dataset_key,
    _predict_proba,
    _standardize_fit,
    _window_xyz_at_time,
)

from scripts.phase3_placement_classifier_cnn import (
    CNN1D,
    _accuracy,
    _backward,
    _cross_entropy_loss,
    _forward,
    _init_cnn,
    _one_hot,
    _sgd_step,
    _window_at_time,
)


def _now_tag():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _data_id_from_key(dataset_key):
    for suffix in ["Data 1", "Data 2", "Data 3"]:
        if dataset_key.endswith(suffix):
            return suffix
    return "unknown"


def _collect_samples(refined_run, allowed_placements, half_window_sec):
    per_dataset = refined_run / "per_dataset"
    if not per_dataset.exists():
        raise FileNotFoundError(f"Missing per_dataset in {refined_run}")

    raw_windows = []
    eng_features = []
    labels = []
    data_ids_list = []
    datasets_list = []
    speeds_list = []
    expected_len = None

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
        data_id = _data_id_from_key(dataset_key)
        if data_id == "unknown":
            continue

        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        if not csv_path.exists():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.exists():
            continue
        ev = pd.read_csv(events_csv)
        if "event_time_sec" not in ev.columns:
            continue

        t, _ = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        _, sx = _load_signal(csv_path, "axis:x")
        _, sy = _load_signal(csv_path, "axis:y")
        _, sz = _load_signal(csv_path, "axis:z")

        for event_time in ev["event_time_sec"].to_numpy().astype(float):
            wx = _window_at_time(t, sx, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(half_window_sec))
            wy = _window_at_time(t, sy, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(half_window_sec))
            wz = _window_at_time(t, sz, fs=fs, center_sec=float(event_time),
                                 half_window_sec=float(half_window_sec))
            if len(wx) == 0 or len(wy) == 0 or len(wz) == 0:
                continue
            wlen = len(wx)
            if expected_len is None:
                expected_len = wlen
            if wlen != expected_len:
                continue

            xyz_raw = np.stack([wx, wy, wz], axis=0)
            xyz_concat = np.concatenate([wx, wy, wz])
            eng = _engineered_xyz_features(xyz_concat, fs=fs)
            if len(eng) == 0:
                continue

            raw_windows.append(xyz_raw.astype(float))
            eng_features.append(eng.astype(float))
            labels.append(placement)
            data_ids_list.append(data_id)
            datasets_list.append(dataset_key)
            speeds_list.append(speed)

    if not raw_windows:
        raise FileNotFoundError("No samples found.")

    placements_sorted = sorted(set(labels))
    label_to_id = {p: i for i, p in enumerate(placements_sorted)}

    X_raw = np.stack(raw_windows)
    X_eng = np.vstack(eng_features)
    y = np.array([label_to_id[lb] for lb in labels], dtype=int)
    data_ids_arr = np.array(data_ids_list)

    return X_raw, X_eng, y, data_ids_arr, placements_sorted, datasets_list, speeds_list


def _run_logreg_fold(X_tr, y_tr, X_te, y_te, num_classes, seed):
    X_tr_s, mu, sd = _standardize_fit(X_tr)
    X_te_s = (X_te - mu) / sd
    W, b = _fit_softmax_regression(
        X_tr_s, y_tr, num_classes=num_classes,
        lr=0.2, l2=1e-2, epochs=200, seed=seed,
    )
    P = _predict_proba(X_te_s, W, b)
    yhat = np.argmax(P, axis=1)
    acc = float(np.mean(y_te == yhat))
    return acc, yhat


def _run_cnn_fold(X_tr, y_tr, X_te, y_te, num_classes, seed,
                  n_filters=32, n_filters2=64,
                  kernel_size=7, kernel_size2=5,
                  epochs=150, lr=0.01, l2=1e-3,
                  batch_size=64, dropout_p=0.2):
    rng = np.random.default_rng(seed)

    tr_mean = X_tr.mean(axis=(0, 2), keepdims=True)
    tr_std = X_tr.std(axis=(0, 2), keepdims=True)
    tr_std[tr_std == 0] = 1.0
    X_tr_s = (X_tr - tr_mean) / tr_std
    X_te_s = (X_te - tr_mean) / tr_std

    model = _init_cnn(
        c_in=3, n_filters=n_filters, kernel_size=kernel_size,
        num_classes=num_classes, rng=rng,
        n_filters2=n_filters2, kernel_size2=kernel_size2,
        dropout_p=dropout_p,
    )

    n_train = len(X_tr_s)
    idx = np.arange(n_train)

    for epoch in range(epochs):
        rng.shuffle(idx)
        for start in range(0, n_train, batch_size):
            j = idx[start:start + batch_size]
            probs, cache = _forward(model, X_tr_s[j], training=True, rng=rng)
            grads = _backward(model, cache, y_tr[j], l2)
            _sgd_step(model, grads, lr)

    P, _ = _forward(model, X_te_s, training=False)
    yhat = np.argmax(P, axis=1)
    acc = float(np.mean(y_te == yhat))
    return acc, yhat


def _mcnemar_test(y_true, yhat_a, yhat_b):
    correct_a = (y_true == yhat_a)
    correct_b = (y_true == yhat_b)
    b_val = int(np.sum(~correct_a & correct_b))
    c_val = int(np.sum(correct_a & ~correct_b))
    n = b_val + c_val
    if n == 0:
        return {"b": b_val, "c": c_val, "chi2": 0.0, "p_value": 1.0, "significant_0.05": False}
    chi2_stat = float((abs(b_val - c_val) - 1) ** 2) / float(n)
    p_approx = float(np.exp(-chi2_stat / 2))
    try:
        from scipy.stats import chi2 as chi2_dist
        p_approx = float(1.0 - chi2_dist.cdf(chi2_stat, df=1))
    except ImportError:
        pass
    return {
        "b_logreg_wrong_cnn_right": b_val,
        "c_logreg_right_cnn_wrong": c_val,
        "chi2": chi2_stat,
        "p_value": p_approx,
        "significant_0.05": p_approx < 0.05,
    }


def _parse_args():
    p = argparse.ArgumentParser(
        description="LOSO cross-validation for CNN vs LogReg placement classification.",
    )
    p.add_argument("--refined-run", required=True)
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--placements", default="right_pocket,left_pocket,handheld")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def main():
    args = _parse_args()
    refined_run = Path(args.refined_run).expanduser().resolve()
    allowed_placements = [x.strip() for x in args.placements.split(",") if x.strip()]

    out_root = (
        Path(args.output_dir) if args.output_dir
        else REPO_ROOT / "results" / "phase3" / ("phase3_placement_cv_" + _now_tag())
    )
    out_root.mkdir(parents=True, exist_ok=True)

    print("[CV] Collecting samples ...")
    X_raw, X_eng, y, data_ids, placements, datasets, speeds = _collect_samples(
        refined_run, allowed_placements, float(args.half_window_sec),
    )
    num_classes = len(placements)
    folds = sorted(set(data_ids))
    print("[CV] %d samples, %d classes, %d folds: %s" % (len(y), num_classes, len(folds), folds))

    fold_results = []
    all_y_true = []
    all_logreg_pred = []
    all_cnn_pred = []

    for fold in folds:
        test_mask = (data_ids == fold)
        train_mask = ~test_mask

        te_idx = np.where(test_mask)[0]
        tr_idx = np.where(train_mask)[0]
        if len(te_idx) == 0 or len(tr_idx) == 0:
            continue

        print("\n[CV] Fold: test=%s  train=%d  test=%d" % (fold, sum(train_mask), sum(test_mask)))

        lr_acc, lr_pred = _run_logreg_fold(
            X_eng[tr_idx], y[tr_idx],
            X_eng[te_idx], y[te_idx],
            num_classes, int(args.seed),
        )
        print("  LogReg acc: %.4f" % lr_acc)

        cnn_acc, cnn_pred = _run_cnn_fold(
            X_raw[tr_idx], y[tr_idx],
            X_raw[te_idx], y[te_idx],
            num_classes, int(args.seed),
        )
        print("  CNN acc:    %.4f" % cnn_acc)

        fold_results.append({
            "fold": fold,
            "n_train": int(sum(train_mask)),
            "n_test": int(sum(test_mask)),
            "logreg_acc": lr_acc,
            "cnn_acc": cnn_acc,
        })

        all_y_true.append(y[te_idx])
        all_logreg_pred.append(lr_pred)
        all_cnn_pred.append(cnn_pred)

    lr_accs = [f["logreg_acc"] for f in fold_results]
    cnn_accs = [f["cnn_acc"] for f in fold_results]

    summary = {
        "placements": placements,
        "n_folds": len(fold_results),
        "folds": fold_results,
        "logreg_mean_acc": float(np.mean(lr_accs)),
        "logreg_std_acc": float(np.std(lr_accs)),
        "cnn_mean_acc": float(np.mean(cnn_accs)),
        "cnn_std_acc": float(np.std(cnn_accs)),
    }

    if all_y_true:
        y_all = np.concatenate(all_y_true)
        lr_all = np.concatenate(all_logreg_pred)
        cnn_all = np.concatenate(all_cnn_pred)
        mcnemar = _mcnemar_test(y_all, lr_all, cnn_all)
        summary["mcnemar_test"] = mcnemar
        print("\n[CV] McNemar test: chi2=%.2f  p=%.4f" % (mcnemar["chi2"], mcnemar["p_value"]))

    print("\n[CV] LogReg: %.4f +/- %.4f" % (summary["logreg_mean_acc"], summary["logreg_std_acc"]))
    print("[CV] CNN:    %.4f +/- %.4f" % (summary["cnn_mean_acc"], summary["cnn_std_acc"]))

    (out_root / "cv_results.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8",
    )

    lines = [
        "# Placement Classification -- LOSO Cross-Validation",
        "",
        "Leave-One-Session-Out (LOSO) cross-validation comparing",
        "1D-CNN (raw XYZ, 2-layer) vs LogReg (63 engineered features).",
        "",
        "## Results",
        "",
        "| Model | Mean Acc | Std | Folds |",
        "|-------|---------|-----|-------|",
        "| LogReg (eng.) | %.4f | %.4f | %d |" % (summary["logreg_mean_acc"], summary["logreg_std_acc"], summary["n_folds"]),
        "| CNN (raw XYZ) | %.4f | %.4f | %d |" % (summary["cnn_mean_acc"], summary["cnn_std_acc"], summary["n_folds"]),
        "",
        "## Per-Fold",
        "",
        "| Fold | LogReg | CNN |",
        "|------|--------|-----|",
    ]
    for f in fold_results:
        lines.append("| %s | %.4f | %.4f |" % (f["fold"], f["logreg_acc"], f["cnn_acc"]))

    if "mcnemar_test" in summary:
        mc = summary["mcnemar_test"]
        sig = "Yes" if mc["significant_0.05"] else "No"
        lines.extend([
            "",
            "## McNemar Test",
            "",
            "- chi2: %.2f" % mc["chi2"],
            "- p-value: %.4f" % mc["p_value"],
            "- Significant at 0.05: %s" % sig,
        ])

    lines.append("")
    (out_root / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n[CV] Output: %s" % out_root)


if __name__ == "__main__":
    main()
