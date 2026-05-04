#!/usr/bin/env python3
"""Phase3 learnability sensitivity analysis: label_tol_sec sweep + jittered-label negative control.

Tests whether the logistic-regression AUC is robust to changes in the
``label_tol_sec`` tolerance, and whether a random jitter of the event
labels degrades AUC (i.e. the classifier really learns event *position*
rather than just *proximity to any periodic region*).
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

# ---------------------------------------------------------------------------
# Re-use helpers from phase3_learnability_logreg (copied to keep standalone)
# ---------------------------------------------------------------------------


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
    train: List[str] = []
    test: List[str] = []
    for d in datasets:
        if d.endswith("Data 3"):
            test.append(d)
        else:
            train.append(d)
    return train, test


# ---------------------------------------------------------------------------
# Helpers specific to this script
# ---------------------------------------------------------------------------


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _build_matrices(
    events_dir: Path,
    proxy: str,
    datasets: List[str],
    signal: str,
    half_window_sec: float,
    label_tol_sec: float,
    event_override=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) feature matrix for *datasets* with a given tol.

    If *event_override* is provided (dict mapping dataset name to ndarray),
    its values replace the on-disk event indices for the corresponding
    dataset keys.
    """
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for dataset in datasets:
        csv_path = REPO_ROOT / "data" / "raw" / dataset / "Raw Data.csv"
        t, sig = _load_signal(csv_path, signal)
        fs = _sampling_rate(t)
        half = int(round(half_window_sec * fs))
        tol = int(round(label_tol_sec * fs))

        if event_override is not None and dataset in event_override:
            event_idxs = event_override[dataset]
        else:
            event_idxs = _load_events(events_dir, proxy, dataset)

        y = _label_from_events(len(t), event_idxs, tol=tol)
        X = _window_matrix(sig.astype(float), half=half)

        if half > 0 and len(t) > 2 * half:
            sl = slice(half, len(t) - half)
            X = X[sl]
            y = y[sl]
        else:
            X = X[:0]
            y = y[:0]

        X_parts.append(X)
        y_parts.append(y)

    return np.vstack(X_parts), np.concatenate(y_parts)


def _jitter_events(
    events_dir: Path,
    proxy: str,
    datasets: List[str],
    jitter_sec: float,
    signal: str,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Return a dict mapping dataset -> jittered event indices."""
    jittered: Dict[str, np.ndarray] = {}
    for dataset in datasets:
        csv_path = REPO_ROOT / "data" / "raw" / dataset / "Raw Data.csv"
        t, _ = _load_signal(csv_path, signal)
        fs = _sampling_rate(t)
        n = len(t)
        event_idxs = _load_events(events_dir, proxy, dataset)
        if len(event_idxs) == 0:
            jittered[dataset] = event_idxs
            continue
        jitter_samples = int(round(jitter_sec * fs))
        offsets = rng.integers(-jitter_samples, jitter_samples + 1, size=len(event_idxs))
        shifted = np.clip(event_idxs + offsets, 0, n - 1).astype(int)
        jittered[dataset] = shifted
    return jittered


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Phase3 learnability sensitivity analysis: sweep label_tol_sec "
            "and run a jittered-label negative control."
        ),
    )
    ap.add_argument("--events-dir", required=True,
                    help="Output dir from phase3_prepare_event_labels.py")
    ap.add_argument("--proxy", required=True,
                    help="Proxy folder name (e.g., emd_zero_crossing_magnitude)")
    ap.add_argument("--signal", default="magnitude",
                    choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    ap.add_argument(
        "--tol-list",
        default="0.03,0.05,0.07,0.10,0.15",
        help="Comma-separated label_tol_sec values (default: 0.03,0.05,0.07,0.10,0.15)",
    )
    ap.add_argument("--jitter-sec", type=float, default=0.20,
                    help="Jitter amount for negative control (default: 0.20)")
    ap.add_argument("--half-window-sec", type=float, default=0.30)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="",
                    help="Default: results/phase3/phase3_tol_sweep_<timestamp>")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:  # noqa: C901
    args = _parse_args()
    events_dir = Path(str(args.events_dir))
    proxy = str(args.proxy)
    tol_values = [float(x.strip()) for x in str(args.tol_list).split(",") if x.strip()]

    out_root = (
        Path(str(args.output_dir))
        if args.output_dir
        else (REPO_ROOT / "results" / "phase3" / ("phase3_tol_sweep_" + _now_tag()))
    )
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = _scan_datasets(events_dir, proxy)
    if not datasets:
        raise FileNotFoundError("No datasets found under " + str(events_dir / proxy))

    train_ds, test_ds = _split_train_test(datasets)
    if not train_ds:
        raise FileNotFoundError("No TRAIN datasets (Data 1/2) found")
    if not test_ds:
        raise FileNotFoundError("No TEST datasets (Data 3) found")

    print("[tol_sweep] proxy=" + proxy + "  signal=" + str(args.signal))
    print("[tol_sweep] train datasets (" + str(len(train_ds)) + "): " + str(train_ds))
    print("[tol_sweep] test  datasets (" + str(len(test_ds)) + "):  " + str(test_ds))
    print("[tol_sweep] tol values to sweep: " + str(tol_values))
    print()

    # ------------------------------------------------------------------
    # 1. Tolerance sweep
    # ------------------------------------------------------------------
    sweep_rows: List[Dict[str, Any]] = []

    for tol_sec in tol_values:
        print("  tol=%.3fs ... " % tol_sec, end="", flush=True)

        X_tr, y_tr = _build_matrices(
            events_dir, proxy, train_ds,
            signal=str(args.signal),
            half_window_sec=float(args.half_window_sec),
            label_tol_sec=tol_sec,
        )
        X_te, y_te = _build_matrices(
            events_dir, proxy, test_ds,
            signal=str(args.signal),
            half_window_sec=float(args.half_window_sec),
            label_tol_sec=tol_sec,
        )

        pos_rate_train = float(np.mean(y_tr)) if len(y_tr) > 0 else float("nan")
        pos_rate_test = float(np.mean(y_te)) if len(y_te) > 0 else float("nan")

        X_tr_s, mu, sd = _standardize(X_tr.astype(float))
        X_te_s = (X_te.astype(float) - mu) / sd

        w, b = _logreg_fit(
            X_tr_s,
            y_tr.astype(float),
            lr=float(args.lr),
            l2=float(args.l2),
            epochs=int(args.epochs),
            seed=int(args.seed),
        )
        p_te = _sigmoid(X_te_s @ w + b)

        auc = _roc_auc(y_te.astype(int), p_te)
        f1 = _f1_at_threshold(y_te.astype(int), p_te, thr=0.5)

        row: Dict[str, Any] = {
            "tol_sec": float(tol_sec),
            "auc": float(auc),
            "f1": float(f1),
            "positive_rate_train": float(pos_rate_train),
            "positive_rate_test": float(pos_rate_test),
        }
        sweep_rows.append(row)
        print("AUC=%.3f  F1=%.3f  pos_train=%.4f  pos_test=%.4f"
              % (auc, f1, pos_rate_train, pos_rate_test))

    # ------------------------------------------------------------------
    # 2. Jittered-label negative control (using default tol = 0.07)
    # ------------------------------------------------------------------
    default_tol = 0.07
    jitter_sec = float(args.jitter_sec)
    rng = np.random.default_rng(int(args.seed))

    print()
    print("  [jitter control] tol=%.3fs  jitter=+/-%.3fs ... "
          % (default_tol, jitter_sec), end="", flush=True)

    # Build jittered event indices for TRAIN datasets only
    jittered_train_events = _jitter_events(
        events_dir, proxy, train_ds,
        jitter_sec=jitter_sec,
        signal=str(args.signal),
        rng=rng,
    )

    # Train matrices: features from real signal, labels from jittered events
    X_tr_jit, y_tr_jit = _build_matrices(
        events_dir, proxy, train_ds,
        signal=str(args.signal),
        half_window_sec=float(args.half_window_sec),
        label_tol_sec=default_tol,
        event_override=jittered_train_events,
    )

    # Test matrices: features from real signal, labels from REAL events
    X_te_real, y_te_real = _build_matrices(
        events_dir, proxy, test_ds,
        signal=str(args.signal),
        half_window_sec=float(args.half_window_sec),
        label_tol_sec=default_tol,
    )

    X_tr_jit_s, mu_j, sd_j = _standardize(X_tr_jit.astype(float))
    X_te_real_s = (X_te_real.astype(float) - mu_j) / sd_j

    w_j, b_j = _logreg_fit(
        X_tr_jit_s,
        y_tr_jit.astype(float),
        lr=float(args.lr),
        l2=float(args.l2),
        epochs=int(args.epochs),
        seed=int(args.seed),
    )
    p_te_jit = _sigmoid(X_te_real_s @ w_j + b_j)
    auc_jittered = _roc_auc(y_te_real.astype(int), p_te_jit)

    # Find the real-label AUC at the default tol for comparison
    auc_real_default = float("nan")
    for row in sweep_rows:
        if abs(float(row["tol_sec"]) - default_tol) < 1e-6:
            auc_real_default = float(row["auc"])
            break

    # If default_tol was not in the sweep list, compute it now
    if np.isnan(auc_real_default):
        X_tr_d, y_tr_d = _build_matrices(
            events_dir, proxy, train_ds,
            signal=str(args.signal),
            half_window_sec=float(args.half_window_sec),
            label_tol_sec=default_tol,
        )
        X_te_d, y_te_d = _build_matrices(
            events_dir, proxy, test_ds,
            signal=str(args.signal),
            half_window_sec=float(args.half_window_sec),
            label_tol_sec=default_tol,
        )
        X_tr_d_s, mu_d, sd_d = _standardize(X_tr_d.astype(float))
        X_te_d_s = (X_te_d.astype(float) - mu_d) / sd_d
        w_d, b_d = _logreg_fit(
            X_tr_d_s, y_tr_d.astype(float),
            lr=float(args.lr), l2=float(args.l2),
            epochs=int(args.epochs), seed=int(args.seed),
        )
        p_te_d = _sigmoid(X_te_d_s @ w_d + b_d)
        auc_real_default = _roc_auc(y_te_d.astype(int), p_te_d)

    delta = float(auc_real_default) - float(auc_jittered)
    print("AUC_jittered=%.3f  AUC_real=%.3f  delta=%+.3f"
          % (auc_jittered, auc_real_default, delta))

    jitter_result: Dict[str, Any] = {
        "jitter_sec": float(jitter_sec),
        "default_tol_sec": float(default_tol),
        "auc_jittered": float(auc_jittered),
        "auc_real_at_default_tol": float(auc_real_default),
        "delta": float(delta),
    }

    # ------------------------------------------------------------------
    # 3. Save outputs
    # ------------------------------------------------------------------
    (out_root / "tol_sweep_results.json").write_text(
        json.dumps(sweep_rows, ensure_ascii=True, indent=2), encoding="utf-8",
    )

    pd.DataFrame(sweep_rows).to_csv(out_root / "tol_sweep_summary.csv", index=False)

    (out_root / "jittered_control.json").write_text(
        json.dumps(jitter_result, ensure_ascii=True, indent=2), encoding="utf-8",
    )

    # ---- README.md ----
    md = []
    md.append("# Phase3 Learnability -- label_tol_sec Sweep & Jitter Control")
    md.append("")
    md.append("## What was tested")
    md.append("")
    md.append("1. **Tolerance sweep**: trained a logistic regression for each")
    md.append("   `label_tol_sec` value and measured AUC / F1 on the held-out test set.")
    md.append("   A robust classifier should show AUC that does not collapse when the")
    md.append("   tolerance window changes moderately.")
    md.append("")
    md.append("2. **Jittered-label negative control**: shifted every training-set event")
    md.append("   index by a uniform-random offset of +/-%.2f s, then trained on those" % jitter_sec)
    md.append("   shifted labels and evaluated on the *real* test labels.")
    md.append("   - If the jittered AUC stays high: learnability only detects proximity.")
    md.append("   - If the jittered AUC drops: learnability detects precise position.")
    md.append("")
    md.append("## Parameters")
    md.append("")
    md.append("- proxy: `%s`" % proxy)
    md.append("- signal: `%s`" % args.signal)
    md.append("- half_window_sec: %.2f" % float(args.half_window_sec))
    md.append("- tol values: %s" % str(tol_values))
    md.append("- jitter_sec: %.2f" % jitter_sec)
    md.append("- L2: %s" % str(float(args.l2)))
    md.append("- lr: %s" % str(float(args.lr)))
    md.append("- epochs: %d" % int(args.epochs))
    md.append("- seed: %d" % int(args.seed))
    md.append("")
    md.append("## Tolerance sweep results")
    md.append("")
    md.append("| tol_sec | AUC | F1 | pos_rate_train | pos_rate_test |")
    md.append("|---------|-----|----|----|---|")
    for row in sweep_rows:
        md.append("| %.3f | %.3f | %.3f | %.4f | %.4f |"
                  % (row["tol_sec"], row["auc"], row["f1"],
                     row["positive_rate_train"], row["positive_rate_test"]))
    md.append("")
    md.append("## Jitter negative control")
    md.append("")
    md.append("- Jitter: +/-%.2f s" % jitter_sec)
    md.append("- AUC (jittered train labels, real test labels): **%.3f**" % auc_jittered)
    md.append("- AUC (real labels at tol=%.3f s): **%.3f**" % (default_tol, auc_real_default))
    md.append("- Delta (real minus jittered): **%+.3f**" % delta)
    md.append("")
    if delta > 0.05:
        md.append("**Interpretation**: jittered AUC dropped meaningfully -- the classifier")
        md.append("learns precise event position, not just proximity to a periodic region.")
    elif delta > 0.01:
        md.append("**Interpretation**: modest drop -- the classifier partially relies on")
        md.append("precise event position but some signal comes from periodicity alone.")
    else:
        md.append("**Interpretation**: negligible drop -- the classifier may only be")
        md.append("detecting proximity to periodic regions, not precise event position.")
        md.append("Investigate further.")
    md.append("")
    md.append("## Artifacts")
    md.append("")
    md.append("- `tol_sweep_results.json` -- per-tolerance AUC/F1")
    md.append("- `tol_sweep_summary.csv` -- same in CSV")
    md.append("- `jittered_control.json` -- jitter control result")
    md.append("- `README.md` -- this file")

    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("[tol_sweep] results saved to " + str(out_root))


if __name__ == "__main__":
    main()
