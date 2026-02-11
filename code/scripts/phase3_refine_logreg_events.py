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
from scripts._dataset_selection import dataset_keys_to_csv_paths, select_datasets  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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


def _load_scaler(model_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    p = model_dir / "scaler.npz"
    if not p.exists():
        raise FileNotFoundError(f"Missing scaler.npz in {model_dir}")
    d = np.load(p)
    mu = np.asarray(d["mu"], dtype=float)
    sd = np.asarray(d["sd"], dtype=float)
    sd[sd == 0] = 1.0
    return mu, sd


def _load_weights(model_dir: Path) -> Tuple[np.ndarray, float]:
    w = np.load(model_dir / "weights.npy").astype(float)
    b = float((model_dir / "bias.txt").read_text(encoding="utf-8").strip())
    return w, b


def _events_from_probs(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
    if len(p) == 0:
        return np.array([], dtype=int)
    distance = max(1, int(round(float(min_sep_sec) * float(fs))))
    # simple local maxima
    peaks = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    if len(peaks) == 0:
        return np.array([], dtype=int)
    # greedily keep peaks with min separation
    peaks = peaks[np.argsort(p[peaks])[::-1]]
    kept: List[int] = []
    for idx in peaks:
        if not kept:
            kept.append(int(idx))
            continue
        if min(abs(int(idx) - int(j)) for j in kept) >= distance:
            kept.append(int(idx))
    kept = sorted(kept)
    return np.asarray(kept, dtype=int)


def _smooth_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.astype(float)
    k = int(k)
    if k % 2 == 0:
        k += 1
    w = np.ones(k, dtype=float) / float(k)
    # pad edges to avoid shrink
    pad = k // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    y = np.convolve(xp, w, mode="valid")
    return y.astype(float)


def _events_from_probs_thresholded(t: np.ndarray, p: np.ndarray, fs: float, min_sep_sec: float, thr: float) -> np.ndarray:
    if len(p) == 0:
        return np.array([], dtype=int)
    thr = float(thr)
    peaks = _events_from_probs(t, p, fs=fs, min_sep_sec=min_sep_sec)
    if len(peaks) == 0:
        return peaks
    keep = p[peaks] >= thr
    return peaks[keep]


def _template_mean(
    t: np.ndarray,
    sig: np.ndarray,
    event_idxs: np.ndarray,
    fs: float,
    window_sec: float,
    template_len: int = 201,
) -> np.ndarray:
    half_len = int(round(float(window_sec) * float(fs)))
    if half_len < 2:
        return np.array([], dtype=float)
    segs: List[np.ndarray] = []
    for idx in event_idxs:
        start = int(idx) - half_len
        end = int(idx) + half_len + 1
        if start < 0 or end > len(sig):
            continue
        s = sig[start:end].astype(float)
        s = s - float(np.mean(s))
        x = np.linspace(0.0, 1.0, len(s))
        x_new = np.linspace(0.0, 1.0, template_len)
        segs.append(np.interp(x_new, x, s))
    if not segs:
        return np.array([], dtype=float)
    return np.mean(np.vstack(segs), axis=0)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply a trained Phase3 logreg model to produce refined event predictions.")
    p.add_argument("--model-dir", required=True, help="Output dir from phase3_learnability_logreg.py")
    p.add_argument("--signal", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument(
        "--manifest",
        default="",
        help=(
            "Path to a datasets manifest CSV (with dataset_key column). "
            "If provided, ONLY those datasets are processed. "
            "Fail-fast if no dataset selection is given."
        ),
    )
    p.add_argument(
        "--dataset-glob",
        action="append",
        default=[],
        help=(
            "Optional dataset selection (repeatable). "
            "If pattern contains '/', it matches full dataset_key like 'iphone_walk_switch_*/Data 1'. "
            "Otherwise it matches the dataset folder name like 'iphone_walk_switch_*'."
        ),
    )
    p.add_argument(
        "--dataset-prefix",
        action="append",
        default=[],
        help=(
            "Optional: only run on datasets whose key starts with this prefix (repeatable). "
            "Example: --dataset-prefix iphone_walk_handheld_"
        ),
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--smooth-sec", type=float, default=0.0, help="Moving-average smoothing on p(t) before peak picking.")
    p.add_argument("--threshold", type=float, default=float("nan"), help="Optional peak score threshold on p(t).")
    p.add_argument("--template-window-sec", type=float, default=0.30)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_refined_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_refined_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    mu, sd = _load_scaler(model_dir)
    w, b = _load_weights(model_dir)

    data_root = REPO_ROOT / "data" / "raw"
    sel = select_datasets(
        data_root=data_root,
        manifest=str(args.manifest),
        dataset_globs=list(args.dataset_glob or []),
        dataset_prefixes=list(args.dataset_prefix or []),
    )
    csvs = dataset_keys_to_csv_paths(REPO_ROOT, sel.dataset_keys)
    pd.DataFrame({"dataset_key": sel.dataset_keys}).to_csv(out_root / "datasets_used.csv", index=False)

    per_ds_rows: List[Dict[str, Any]] = []
    templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": [], "unknown": []}

    for csv_path in csvs:
        dataset = str(csv_path.parent.relative_to(data_root))
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv_path, str(args.signal))
        fs = _sampling_rate(t)
        half = int(round(float(args.half_window_sec) * float(fs)))
        X = _window_matrix(sig.astype(float), half=half)
        if half > 0 and len(t) > 2 * half:
            sl = slice(half, len(t) - half)
            X = X[sl]
            t_use = t[sl]
            sig_use = sig[sl]
        else:
            continue
        X = (X - mu) / sd
        p = _sigmoid(X @ w + b)
        smooth_sec = float(args.smooth_sec)
        if smooth_sec > 0:
            k = int(round(smooth_sec * float(fs)))
            p = _smooth_moving_average(p, k=max(1, k))
        if np.isfinite(float(args.threshold)):
            ev_idxs = _events_from_probs_thresholded(
                t_use,
                p,
                fs=fs,
                min_sep_sec=float(args.min_sep_sec),
                thr=float(args.threshold),
            )
        else:
            ev_idxs = _events_from_probs(t_use, p, fs=fs, min_sep_sec=float(args.min_sep_sec))
        tmpl = _template_mean(t_use, sig_use.astype(float), ev_idxs, fs=fs, window_sec=float(args.template_window_sec))
        if tmpl.size:
            templates_by_speed.setdefault(speed, []).append(tmpl)

        out_ds = out_root / "per_dataset" / dataset.replace("/", "__")
        out_ds.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t_sec": t_use.astype(float), "p_event": p.astype(float)}).to_csv(out_ds / "prob.csv", index=False)
        pd.DataFrame({"event_index": ev_idxs.astype(int), "event_time_sec": t_use[ev_idxs].astype(float)}).to_csv(
            out_ds / "events.csv", index=False
        )

        ipi = np.diff(t_use[ev_idxs].astype(float)) if len(ev_idxs) >= 2 else np.array([], dtype=float)
        per_ds_rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "n_samples": int(len(t_use)),
                "event_count": int(len(ev_idxs)),
                "ipi_mean": float(np.mean(ipi)) if ipi.size else float("nan"),
                "ipi_cv": float(np.std(ipi) / np.mean(ipi)) if ipi.size and float(np.mean(ipi)) > 0 else float("nan"),
            }
        )

    df = pd.DataFrame(per_ds_rows).sort_values(["speed", "dataset"]).reset_index(drop=True)
    df.to_csv(out_root / "refined_events_summary.csv", index=False)

    # speed templates
    speed_templates: Dict[str, np.ndarray] = {}
    for speed, tmpls in templates_by_speed.items():
        if tmpls:
            speed_templates[speed] = np.mean(np.vstack(tmpls), axis=0)

    corr_rows: List[Dict[str, Any]] = []
    speeds = ["slow", "normal", "fast"]
    for i in range(len(speeds)):
        for j in range(i + 1, len(speeds)):
            a = speed_templates.get(speeds[i], np.array([], dtype=float))
            b2 = speed_templates.get(speeds[j], np.array([], dtype=float))
            corr_rows.append({"a": speeds[i], "b": speeds[j], "corr": _corr(a, b2)})
    pd.DataFrame(corr_rows).to_csv(out_root / "template_corr_by_speed.csv", index=False)

    md = [
        "# Phase3 Refined Events (LogReg student)",
        "",
        f"- model_dir: `{model_dir}`",
        f"- signal: `{args.signal}`",
        f"- half_window_sec: {float(args.half_window_sec):.2f}",
        f"- min_sep_sec: {float(args.min_sep_sec):.2f}",
        f"- smooth_sec: {float(args.smooth_sec):.2f}",
        f"- threshold: {str(args.threshold)}",
        f"- template_window_sec: {float(args.template_window_sec):.2f}",
        "",
        "## Artifacts",
        f"- `{out_root / 'refined_events_summary.csv'}`",
        f"- `{out_root / 'template_corr_by_speed.csv'}`",
        f"- per-dataset outputs: `{out_root / 'per_dataset'}`",
        "",
        "## Notes",
        "- `template_corr_by_speed.csv` reports cross-speed template correlation using the student-predicted event peaks.",
    ]
    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
