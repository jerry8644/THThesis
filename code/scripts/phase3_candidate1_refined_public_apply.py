#!/usr/bin/env python3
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


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_scaler(model_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(model_dir / "scaler.npz")
    mu = np.asarray(d["mu"], dtype=float)
    sd = np.asarray(d["sd"], dtype=float)
    sd[sd == 0] = 1.0
    return mu, sd


def _load_weights(model_dir: Path) -> Tuple[np.ndarray, float]:
    w = np.load(model_dir / "weights.npy").astype(float)
    b = float((model_dir / "bias.txt").read_text(encoding="utf-8").strip())
    return w, b


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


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


def _smooth_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.astype(float)
    if k % 2 == 0:
        k += 1
    w = np.ones(k, dtype=float) / float(k)
    pad = k // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    return np.convolve(xp, w, mode="valid").astype(float)


def _events_from_probs(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
    if len(p) == 0:
        return np.array([], dtype=int)
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    peaks = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    if len(peaks) == 0:
        return np.array([], dtype=int)
    peaks = peaks[np.argsort(p[peaks])[::-1]]
    kept: List[int] = []
    for idx in peaks:
        if not kept:
            kept.append(int(idx))
            continue
        if min(abs(int(idx) - int(j)) for j in kept) >= distance:
            kept.append(int(idx))
    return np.asarray(sorted(kept), dtype=int)


def _load_trial_signal(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    if "Absolute acceleration (m/s^2)" in df.columns:
        mag = df["Absolute acceleration (m/s^2)"].to_numpy(dtype=float)
    else:
        ax = df["Linear Acceleration x (m/s^2)"].to_numpy(dtype=float)
        ay = df["Linear Acceleration y (m/s^2)"].to_numpy(dtype=float)
        az = df["Linear Acceleration z (m/s^2)"].to_numpy(dtype=float)
        mag = np.sqrt(ax**2 + ay**2 + az**2)
    return t, mag


def _fs_from_t(t: np.ndarray) -> float:
    if len(t) < 2:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    return float(1.0 / dt) if dt > 0 else float("nan")


def _discover_trials(gt_dir: Path) -> List[Tuple[str, Path]]:
    rows: List[Tuple[str, Path]] = []
    for trial_dir in sorted(gt_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        raw_csv = trial_dir / "Data 1" / "Raw Data.csv"
        if raw_csv.is_file():
            rows.append((trial_dir.name, raw_csv))
    return rows


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply Candidate 1 refined student to converted public gait dataset.")
    p.add_argument(
        "--model-dir",
        default=str(
            REPO_ROOT
            / "results/phase3/phase3_crossplacement_learnability_20260127_203533/right_pocket_baseline__derivative_phase_magnitude__seed0"
        ),
    )
    p.add_argument(
        "--ground-truth-dir",
        default=str(REPO_ROOT / "data/public_datasets/clinical_gait/converted"),
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--min-sep-sec", type=float, default=0.40)
    p.add_argument("--smooth-sec", type=float, default=0.05)
    p.add_argument("--template-window-sec", type=float, default=0.30)
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: results/phase3/phase3_candidate1_refined_public_apply_<tag>",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    gt_dir = Path(args.ground_truth_dir).expanduser().resolve()
    out_root = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_candidate1_refined_public_apply_{_now_tag()}"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    mu, sd = _load_scaler(model_dir)
    w, b = _load_weights(model_dir)
    if mu.ndim != 2 or mu.shape[0] != 1 or mu.shape != sd.shape or mu.shape[1] % 2 != 1:
        raise ValueError(f"Unexpected scaler shape in {model_dir}: mu={mu.shape}, sd={sd.shape}")
    model_half = int((mu.shape[1] - 1) // 2)

    rows: List[Dict[str, Any]] = []
    trials = _discover_trials(gt_dir)
    for trial_name, raw_csv in trials:
        t, sig = _load_trial_signal(raw_csv)
        fs = _fs_from_t(t)
        X = _window_matrix(sig.astype(float), half=model_half)
        if model_half > 0 and len(t) > 2 * model_half:
            sl = slice(model_half, len(t) - model_half)
            X = X[sl]
            t_use = t[sl]
            sig_use = sig[sl]
        else:
            t_use = t
            sig_use = sig
        X = (X - mu) / sd
        p = _sigmoid(X @ w + b)
        if float(args.smooth_sec) > 0:
            k = int(round(float(args.smooth_sec) * float(fs)))
            p = _smooth_moving_average(p, k=max(1, k))
        ev_idxs = _events_from_probs(t_use, p, fs=fs, min_sep_sec=float(args.min_sep_sec))

        out_ds = out_root / "per_dataset" / f"{trial_name}__Data 1"
        out_ds.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t_sec": t_use.astype(float), "p_event": p.astype(float)}).to_csv(out_ds / "prob.csv", index=False)
        pd.DataFrame({"event_index": ev_idxs.astype(int), "event_time_sec": t_use[ev_idxs].astype(float)}).to_csv(
            out_ds / "events.csv", index=False
        )

        ipi = np.diff(t_use[ev_idxs].astype(float)) if len(ev_idxs) >= 2 else np.array([], dtype=float)
        rows.append(
            {
                "trial": trial_name,
                "n_samples": int(len(t_use)),
                "event_count": int(len(ev_idxs)),
                "ipi_mean": float(np.mean(ipi)) if ipi.size else float("nan"),
                "ipi_cv": float(np.std(ipi) / np.mean(ipi)) if ipi.size and float(np.mean(ipi)) > 0 else float("nan"),
            }
        )

    pd.DataFrame(rows).sort_values("trial").to_csv(out_root / "refined_events_summary.csv", index=False)

    md = [
        "# Candidate 1 Refined Public Apply",
        "",
        "- candidate: `derivative_phase_magnitude` (refined student)",
        f"- model_dir: `{model_dir}`",
        f"- ground_truth_dir: `{gt_dir}`",
        "- source data: `Data 1/Raw Data.csv` from each converted public trial",
        "- signal: `magnitude`",
        f"- half_window_sec: `{float(args.half_window_sec):.2f}`",
        f"- min_sep_sec: `{float(args.min_sep_sec):.2f}`",
        f"- smooth_sec: `{float(args.smooth_sec):.2f}`",
        f"- template_window_sec: `{float(args.template_window_sec):.2f}`",
        "",
        "## Artifacts",
        f"- `{out_root / 'refined_events_summary.csv'}`",
        f"- per-dataset outputs: `{out_root / 'per_dataset'}`",
    ]
    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
