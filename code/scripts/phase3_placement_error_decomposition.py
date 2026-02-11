#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if np.isfinite(v):
                    vals.append(f"{v:.6f}".rstrip("0").rstrip("."))
                else:
                    vals.append("nan")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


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


def _window_at_time(t: np.ndarray, sig: np.ndarray, fs: float, center_sec: float, half_window_sec: float) -> np.ndarray:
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


def _conv1d_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    N, C_in, T = X.shape
    C_out, _, K = W.shape
    T_out = T - K + 1

    cols = np.empty((N, C_in * K, T_out), dtype=X.dtype)
    for j in range(T_out):
        cols[:, :, j] = X[:, :, j:j + K].reshape(N, -1)
    W_flat = W.reshape(C_out, -1)
    out = np.einsum("fk,nkt->nft", W_flat, cols) + b.reshape(1, -1, 1)
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -50.0, 50.0))
    return ez / np.sum(ez, axis=1, keepdims=True)


def _cnn_forward(X: np.ndarray, model: Dict[str, np.ndarray]) -> np.ndarray:
    z1 = _conv1d_forward(X, model["W_conv1"], model["b_conv1"])
    a1 = np.maximum(z1, 0.0)

    z2 = _conv1d_forward(a1, model["W_conv2"], model["b_conv2"])
    a2 = np.maximum(z2, 0.0)

    h = a2.mean(axis=2)
    logits = h @ model["W_fc"] + model["b_fc"].reshape(1, -1)
    return _softmax(logits)


def _infer_cnn_test_predictions(cnn_dir: Path) -> pd.DataFrame:
    meta = json.loads((cnn_dir / "result.json").read_text(encoding="utf-8"))
    refined_run = Path(meta["refined_run"])
    half_window_sec = float(meta["half_window_sec"])
    placements = list(meta["placements"])

    npz = np.load(cnn_dir / "model.npz")
    model = {
        "W_conv1": npz["W_conv1"],
        "b_conv1": npz["b_conv1"],
        "W_conv2": npz["W_conv2"],
        "b_conv2": npz["b_conv2"],
        "W_fc": npz["W_fc"],
        "b_fc": npz["b_fc"],
    }

    tr_mean = np.asarray(npz["tr_mean"], dtype=float).reshape(1, 3, 1)
    tr_std = np.asarray(npz["tr_std"], dtype=float).reshape(1, 3, 1)
    tr_std[tr_std == 0] = 1.0

    rows: List[Dict[str, float | str]] = []
    per_dataset = refined_run / "per_dataset"

    for ds_dir in sorted(per_dataset.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset_key = _dataset_key_from_folder_name(ds_dir.name)
        if "static" in dataset_key:
            continue
        if _split_by_data_id(dataset_key) != "test":
            continue

        placement_true = _placement_from_dataset_key(dataset_key)
        if placement_true not in placements:
            continue

        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        events_csv = ds_dir / "events.csv"
        if not (csv_path.exists() and events_csv.exists()):
            continue

        ev = pd.read_csv(events_csv)
        if "event_time_sec" not in ev.columns:
            continue

        t, _ = _load_signal(csv_path, "magnitude")
        fs = _sampling_rate(t)
        _, sx = _load_signal(csv_path, "axis:x")
        _, sy = _load_signal(csv_path, "axis:y")
        _, sz = _load_signal(csv_path, "axis:z")
        speed = _speed_from_dataset(dataset_key)

        windows = []
        meta_rows = []
        for event_time in ev["event_time_sec"].to_numpy(dtype=float):
            wx = _window_at_time(t, sx, fs=fs, center_sec=float(event_time), half_window_sec=half_window_sec)
            wy = _window_at_time(t, sy, fs=fs, center_sec=float(event_time), half_window_sec=half_window_sec)
            wz = _window_at_time(t, sz, fs=fs, center_sec=float(event_time), half_window_sec=half_window_sec)
            if len(wx) == 0 or len(wy) == 0 or len(wz) == 0:
                continue
            xyz = np.stack([wx, wy, wz], axis=0).astype(float)
            windows.append(xyz)
            meta_rows.append((float(event_time), speed, placement_true, dataset_key))

        if not windows:
            continue

        X = np.stack(windows)
        X = (X - tr_mean) / tr_std
        P = _cnn_forward(X, model)
        yhat = np.argmax(P, axis=1)

        for i in range(len(meta_rows)):
            event_time, sp, p_true, ds = meta_rows[i]
            row: Dict[str, float | str] = {
                "dataset": ds,
                "placement_true": p_true,
                "speed": sp,
                "event_time_sec": event_time,
                "placement_pred": placements[int(yhat[i])],
            }
            for j, lb in enumerate(placements):
                row[f"p_{lb}"] = float(P[i, j])
            rows.append(row)

    out = pd.DataFrame(rows).sort_values(["dataset", "event_time_sec"]).reset_index(drop=True)
    return out


def _class_rows(df: pd.DataFrame, labels: List[str]) -> pd.DataFrame:
    out_rows: List[Dict[str, float | str]] = []

    for c in labels:
        y_true = (df["placement_true"] == c).to_numpy()
        y_pred = (df["placement_pred"] == c).to_numpy()

        tp = int(np.sum(y_true & y_pred))
        fp = int(np.sum((~y_true) & y_pred))
        fn = int(np.sum(y_true & (~y_pred)))
        support = int(np.sum(y_true))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        f1 = float(2 * precision * recall / (precision + recall)) if np.isfinite(precision + recall) and (precision + recall) > 0 else float("nan")

        mis = df[df["placement_true"] == c]
        if len(mis) == 0:
            confused_with = ""
            confusion_rate = float("nan")
        else:
            wrong = mis[mis["placement_pred"] != c]
            if len(wrong) == 0:
                confused_with = ""
                confusion_rate = 0.0
            else:
                top_conf = wrong["placement_pred"].value_counts().idxmax()
                top_n = int(wrong["placement_pred"].value_counts().max())
                confused_with = str(top_conf)
                confusion_rate = float(top_n / len(mis))

        out_rows.append(
            {
                "class": c,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": float(support),
                "confused_with": confused_with,
                "confusion_rate": confusion_rate,
            }
        )

    return pd.DataFrame(out_rows)


def _error_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    g = (
        df.assign(error=(df["placement_true"] != df["placement_pred"]).astype(float))
        .groupby(group_col)
        .agg(n=("error", "size"), error_rate=("error", "mean"))
        .reset_index()
        .sort_values("error_rate", ascending=False)
    )
    return g


def main() -> None:
    logreg_dir = REPO_ROOT / "results" / "phase3" / "phase3_placement_logreg_eng_4class"
    cnn_dir = REPO_ROOT / "results" / "phase3" / "phase3_placement_cnn_4class_v2"
    out_md = REPO_ROOT / "results" / "phase3" / "phase3_placement_4class_error_decomposition.md"
    out_cnn_pred_csv = REPO_ROOT / "results" / "phase3" / "phase3_placement_4class_error_decomposition_cnn_test_step_predictions.csv"

    logreg_df = pd.read_csv(logreg_dir / "test_step_predictions.csv")
    cnn_df = _infer_cnn_test_predictions(cnn_dir)
    # Avoid mutating existing model result dirs; export reconstructed predictions separately.
    cnn_df.to_csv(out_cnn_pred_csv, index=False)

    labels = sorted(set(logreg_df["placement_true"]).union(set(cnn_df["placement_true"])))

    lr_class = _class_rows(logreg_df, labels)
    cnn_class = _class_rows(cnn_df, labels)

    # Required fixed schema exports
    lr_class.to_csv(REPO_ROOT / "results" / "phase3" / "phase3_placement_4class_error_decomposition_logreg.csv", index=False)
    cnn_class.to_csv(REPO_ROOT / "results" / "phase3" / "phase3_placement_4class_error_decomposition_cnn.csv", index=False)

    # Sanity check: same support between models
    support_ok = bool(int(len(logreg_df)) == int(len(cnn_df)))

    lr_speed = _error_by_group(logreg_df, "speed")
    cnn_speed = _error_by_group(cnn_df, "speed")

    lr_ds = _error_by_group(logreg_df, "dataset")
    cnn_ds = _error_by_group(cnn_df, "dataset")

    lr_bh = logreg_df[logreg_df["placement_true"].isin(["bag", "handheld"])]
    cnn_bh = cnn_df[cnn_df["placement_true"].isin(["bag", "handheld"])]

    # Cross-confusion rates within the {bag, handheld} subset.
    lr_bag_to_hh = float(np.mean((lr_bh["placement_true"] == "bag") & (lr_bh["placement_pred"] == "handheld"))) if len(lr_bh) else float("nan")
    lr_hh_to_bag = float(np.mean((lr_bh["placement_true"] == "handheld") & (lr_bh["placement_pred"] == "bag"))) if len(lr_bh) else float("nan")
    cnn_bag_to_hh = float(np.mean((cnn_bh["placement_true"] == "bag") & (cnn_bh["placement_pred"] == "handheld"))) if len(cnn_bh) else float("nan")
    cnn_hh_to_bag = float(np.mean((cnn_bh["placement_true"] == "handheld") & (cnn_bh["placement_pred"] == "bag"))) if len(cnn_bh) else float("nan")

    lr_acc = float(np.mean(logreg_df["placement_true"] == logreg_df["placement_pred"]))
    cnn_acc = float(np.mean(cnn_df["placement_true"] == cnn_df["placement_pred"]))

    def _metric(df: pd.DataFrame, col: str, cls: str) -> float:
        if col not in df.columns:
            return float("nan")
        m = df[df["class"] == cls]
        return float(m[col].iloc[0]) if len(m) else float("nan")

    lr_bag_support = _metric(lr_class, "support", "bag")
    cnn_bag_support = _metric(cnn_class, "support", "bag")
    lr_bag_f1 = _metric(lr_class, "f1", "bag")
    cnn_bag_f1 = _metric(cnn_class, "f1", "bag")
    bag_support = int(np.nanmin([lr_bag_support, cnn_bag_support])) if np.isfinite(lr_bag_support) and np.isfinite(cnn_bag_support) else 0

    def _error_concentration(df: pd.DataFrame, cls: str, topk: int = 3) -> float:
        sub = df[df["placement_true"] == cls]
        wrong = sub[sub["placement_pred"] != cls]
        if len(wrong) == 0:
            return 0.0
        vc = wrong["dataset"].value_counts()
        return float(vc.head(topk).sum() / vc.sum()) if vc.sum() > 0 else float("nan")

    lr_bag_top3 = _error_concentration(logreg_df, "bag", topk=3)
    cnn_bag_top3 = _error_concentration(cnn_df, "bag", topk=3)

    # Dominance rule (explicit, deterministic):
    # - If bag support is small, bag↔handheld weakness is dominated by data distribution.
    # - Else if bag errors are highly session-concentrated, prefer data distribution.
    # - Else if bag↔handheld cross-confusion persists across both models, prefer representation.
    bag_support_threshold = 200
    concentration_threshold = 0.60
    conf_persist_threshold = 0.25

    if bag_support < bag_support_threshold:
        decision = "data_distribution_dominant"
        decision_why = f"bag_support<{bag_support_threshold}"
    elif max(lr_bag_top3, cnn_bag_top3) >= concentration_threshold:
        decision = "data_distribution_dominant"
        decision_why = f"bag_error_top3_share>={concentration_threshold:.2f}"
    elif (
        np.isfinite(lr_bag_to_hh)
        and np.isfinite(cnn_bag_to_hh)
        and np.isfinite(lr_hh_to_bag)
        and np.isfinite(cnn_hh_to_bag)
        and (min(lr_bag_to_hh, cnn_bag_to_hh) >= conf_persist_threshold or min(lr_hh_to_bag, cnn_hh_to_bag) >= conf_persist_threshold)
    ):
        decision = "model_representation_dominant"
        decision_why = f"bag↔handheld_confusion_persists>={conf_persist_threshold:.2f}"
    else:
        decision = "model_representation_dominant"
        decision_why = "default_after_thresholds"

    lines: List[str] = []
    lines.append("# Phase3 placement 4-class error decomposition")
    lines.append("")
    lines.append("## Inputs")
    lines.append("- LogReg: `results/phase3/phase3_placement_logreg_eng_4class/test_step_predictions.csv`")
    lines.append("- CNN model: `results/phase3/phase3_placement_cnn_4class_v2/model.npz`")
    lines.append("- CNN reconstructed test predictions: `results/phase3/phase3_placement_4class_error_decomposition_cnn_test_step_predictions.csv`")
    lines.append("")
    lines.append("## Support consistency check")
    lines.append(f"- logreg_test_rows: `{len(logreg_df)}`")
    lines.append(f"- cnn_test_rows: `{len(cnn_df)}`")
    lines.append(f"- support_match: `{'yes' if support_ok else 'no'}`")
    lines.append("")
    lines.append("## Overall accuracy")
    lines.append(f"- logreg_acc: `{lr_acc:.4f}`")
    lines.append(f"- cnn_acc: `{cnn_acc:.4f}`")
    lines.append("")

    lines.append("## Per-class metrics (LogReg)")
    lines.append("")
    lines.append(_md_table(lr_class))
    lines.append("")

    lines.append("## Per-class metrics (CNN)")
    lines.append("")
    lines.append(_md_table(cnn_class))
    lines.append("")

    lines.append("## Bag↔Handheld cross-confusion (within {bag, handheld} subset)")
    lines.append(f"- LogReg bag->handheld rate: `{lr_bag_to_hh:.4f}`")
    lines.append(f"- LogReg handheld->bag rate: `{lr_hh_to_bag:.4f}`")
    lines.append(f"- CNN bag->handheld rate: `{cnn_bag_to_hh:.4f}`")
    lines.append(f"- CNN handheld->bag rate: `{cnn_hh_to_bag:.4f}`")
    lines.append(f"- bag_support (min over models): `{bag_support}`")
    lines.append(f"- LogReg bag_f1: `{lr_bag_f1}`")
    lines.append(f"- CNN bag_f1: `{cnn_bag_f1}`")
    lines.append(f"- LogReg bag_error_top3_share: `{lr_bag_top3}`")
    lines.append(f"- CNN bag_error_top3_share: `{cnn_bag_top3}`")
    lines.append("")

    lines.append("## Stratified error rates by speed")
    lines.append("")
    lines.append("### LogReg")
    lines.append(_md_table(lr_speed))
    lines.append("")
    lines.append("### CNN")
    lines.append(_md_table(cnn_speed))
    lines.append("")

    lines.append("## Stratified error rates by dataset/session")
    lines.append("")
    lines.append("### LogReg (top 12 highest error)")
    lines.append(_md_table(lr_ds.head(12)))
    lines.append("")
    lines.append("### CNN (top 12 highest error)")
    lines.append(_md_table(cnn_ds.head(12)))
    lines.append("")

    lines.append("## Dominance call")
    lines.append(f"- decision: `{decision}`")
    lines.append(f"- decision_why: `{decision_why}`")
    lines.append("")
    lines.append("### Dominance rule (pre-registered for this analysis)")
    lines.append(f"- if bag_support < {bag_support_threshold}: data_distribution_dominant")
    lines.append(f"- else if bag_error_top3_share >= {concentration_threshold:.2f}: data_distribution_dominant")
    lines.append(f"- else if bag↔handheld confusion persists >= {conf_persist_threshold:.2f}: model_representation_dominant")
    lines.append("- else: model_representation_dominant (default)")
    lines.append("")
    if decision == "model_representation_dominant":
        lines.append("- interpretation: bag↔handheld looks like a decision-boundary / representation issue under current features; targeted features or more discriminative cues are the next lever (after confirming support is sufficient).")
    else:
        lines.append("- interpretation: bag↔handheld weakness is dominated by dataset/session distribution (insufficient bag support and/or error concentration); collect/curate bag segments before changing the model.")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(out_cnn_pred_csv)
    print(out_md)


if __name__ == "__main__":
    main()
