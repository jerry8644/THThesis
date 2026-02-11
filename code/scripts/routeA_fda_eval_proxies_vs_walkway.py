#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

from src.phase3_event_proxies import (  # noqa: E402
    proxy_derivative_phase_events,
    proxy_emd_zero_cross_events,
)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_times(path: Path) -> np.ndarray:
    if not path.exists():
        return np.array([], dtype=float)
    df = pd.read_csv(path)
    if "event_time_sec" not in df.columns:
        return np.array([], dtype=float)
    t = df["event_time_sec"].to_numpy(dtype=float)
    t = t[np.isfinite(t)]
    return np.sort(t)


def _dedup_merge(times: np.ndarray, merge_tol_sec: float = 0.05) -> np.ndarray:
    if times.size == 0:
        return times
    times = np.sort(times.astype(float))
    out = [float(times[0])]
    for x in times[1:]:
        if float(x) - out[-1] <= float(merge_tol_sec):
            continue
        out.append(float(x))
    return np.asarray(out, dtype=float)


def _match_events(truth: np.ndarray, pred: np.ndarray, tol: float) -> Tuple[int, int, int, np.ndarray]:
    truth = np.sort(truth.astype(float))
    pred = np.sort(pred.astype(float))
    used = np.zeros(len(pred), dtype=bool)
    errs: List[float] = []
    tp = 0
    for t in truth:
        lo = int(np.searchsorted(pred, t - tol, side="left"))
        hi = int(np.searchsorted(pred, t + tol, side="right"))
        if hi <= lo:
            continue
        best_i = None
        best_abs = float("inf")
        for i in range(lo, hi):
            if used[i]:
                continue
            d = float(abs(pred[i] - t))
            if d < best_abs:
                best_abs = d
                best_i = i
        if best_i is None:
            continue
        used[best_i] = True
        tp += 1
        errs.append(float(pred[best_i] - t))
    fp = int(len(pred) - tp)
    fn = int(len(truth) - tp)
    return tp, fp, fn, np.asarray(errs, dtype=float)


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp <= 0:
        return 0.0
    return float((2 * tp) / (2 * tp + fp + fn))


def _err_stats(errs: np.ndarray) -> Dict[str, float]:
    if errs.size == 0:
        return {"median_abs": float("nan"), "p95_abs": float("nan"), "mean_signed": float("nan")}
    abs_err = np.abs(errs)
    return {
        "median_abs": float(np.median(abs_err)),
        "p95_abs": float(np.quantile(abs_err, 0.95)),
        "mean_signed": float(np.mean(errs)),
    }


def _load_trial_signal(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    if "Time (s)" not in df.columns:
        raise ValueError(f"Missing Time (s) in {raw_csv}")
    for col in ("Linear Acceleration x", "Linear Acceleration y", "Linear Acceleration z"):
        if col not in df.columns:
            raise ValueError(f"Missing {col} in {raw_csv}")
    t = df["Time (s)"].to_numpy(dtype=float)
    t = t - float(t[0])
    ax = df["Linear Acceleration x"].to_numpy(dtype=float)
    ay = df["Linear Acceleration y"].to_numpy(dtype=float)
    az = df["Linear Acceleration z"].to_numpy(dtype=float)
    mag = np.sqrt(ax**2 + ay**2 + az**2)
    return t, mag


def _fs_from_t(t: np.ndarray) -> float:
    if len(t) < 2:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    return float(1.0 / dt) if dt > 0 else float("nan")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Phase2D proxies vs walkway-derived HS/TO on FDA sample.")
    p.add_argument("--parsed-dir", required=True, help="Output dir from routeA_fda_parse_sample.py")
    p.add_argument("--tol-sec", type=float, default=0.08, help="Matching tolerance window (sec). Default 0.08.")
    p.add_argument("--merge-tol-sec", type=float, default=0.05, help="Merge tol when combining left/right events.")
    p.add_argument("--der-min-sep", type=float, default=0.40, help="Min separation (sec) for derivative proxy events.")
    p.add_argument("--emd-min-sep", type=float, default=0.40, help="Min separation (sec) for EMD proxy events.")
    p.add_argument("--out-dir", default="", help="Default: results/phase3/routeA/routeA_fda_proxy_eval_<tag>/")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    parsed = Path(args.parsed_dir)
    index_csv = parsed / "index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(str(index_csv))
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / f"routeA_fda_proxy_eval_{_now_tag()}")
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(index_csv)
    rows: List[Dict[str, object]] = []

    for _, r in idx.iterrows():
        trial_id = str(r["trial_id"])
        raw_csv = Path(str(r["raw_csv"]))
        t, mag = _load_trial_signal(raw_csv)
        fs = _fs_from_t(t)

        # reference HS/TO from walkway: union of left+right
        hs = _dedup_merge(
            np.concatenate([_load_times(Path(str(r["hs_left"]))), _load_times(Path(str(r["hs_right"])))], axis=0),
            merge_tol_sec=float(args.merge_tol_sec),
        )
        to = _dedup_merge(
            np.concatenate([_load_times(Path(str(r["to_left"]))), _load_times(Path(str(r["to_right"])))], axis=0),
            merge_tol_sec=float(args.merge_tol_sec),
        )

        # proxies (predict on magnitude)
        der_idxs = proxy_derivative_phase_events(t, mag, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=float(args.der_min_sep))
        emd_idxs = proxy_emd_zero_cross_events(
            t,
            mag,
            fs,
            bandpass_hz=(0.6, 3.0),
            max_imfs=3,
            sifts=8,
            min_sep_sec=float(args.emd_min_sep),
        )
        der_t = t[der_idxs.astype(int)] if len(der_idxs) else np.array([], dtype=float)
        emd_t = t[emd_idxs.astype(int)] if len(emd_idxs) else np.array([], dtype=float)

        for proxy_name, pred in [("derivative_phase_magnitude", der_t), ("emd_zero_crossing_magnitude", emd_t)]:
            for label, truth in [("HS", hs), ("TO", to)]:
                tp, fp, fn, errs = _match_events(truth, pred, float(args.tol_sec))
                stats = _err_stats(errs)
                rows.append(
                    {
                        "trial_id": trial_id,
                        "proxy": proxy_name,
                        "label": label,
                        "fs": float(fs),
                        "n_truth": int(len(truth)),
                        "n_pred": int(len(pred)),
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "f1": _f1(tp, fp, fn),
                        "median_abs_sec": float(stats["median_abs"]),
                        "p95_abs_sec": float(stats["p95_abs"]),
                        "mean_signed_sec": float(stats["mean_signed"]),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_trial_metrics.csv", index=False)

    # Aggregate by proxy+label (mean F1; median over trials for error)
    agg_rows: List[Dict[str, object]] = []
    for (proxy, label), g in df.groupby(["proxy", "label"]):
        agg_rows.append(
            {
                "proxy": proxy,
                "label": label,
                "trials": int(g["trial_id"].nunique()),
                "f1_mean": float(np.mean(g["f1"])),
                "median_abs_median": float(np.nanmedian(g["median_abs_sec"])),
                "p95_abs_median": float(np.nanmedian(g["p95_abs_sec"])),
                "mean_signed_mean": float(np.nanmean(g["mean_signed_sec"])),
            }
        )
    agg = pd.DataFrame(agg_rows).sort_values(["proxy", "label"]).reset_index(drop=True)
    agg.to_csv(out_dir / "summary_table.csv", index=False)

    # Markdown summary
    lines: List[str] = []
    lines.append("# RouteA FDA sample — Proxy vs Walkway HS/TO alignment")
    lines.append("")
    lines.append(f"- parsed_dir: `{parsed}`")
    lines.append(f"- tol_sec: `{float(args.tol_sec)}`")
    lines.append(f"- merge_tol_sec (L/R union): `{float(args.merge_tol_sec)}`")
    lines.append(f"- derivative min_sep: `{float(args.der_min_sep)}`")
    lines.append(f"- emd min_sep: `{float(args.emd_min_sep)}`")
    lines.append("")
    lines.append("## Summary (across trials; error stats are median-of-trial)")
    lines.append("")
    lines.append("| proxy | label | trials | f1_mean | median_abs_median (s) | p95_abs_median (s) | mean_signed_mean (s) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['proxy']} | {r['label']} | {int(r['trials'])} | {float(r['f1_mean']):.3f} | {float(r['median_abs_median']):.3f} | {float(r['p95_abs_median']):.3f} | {float(r['mean_signed_mean']):.3f} |"
        )
    lines.append("")
    lines.append("## Files")
    lines.append(f"- `{out_dir / 'per_trial_metrics.csv'}`")
    lines.append(f"- `{out_dir / 'summary_table.csv'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_dir / "summary.md"))


if __name__ == "__main__":
    main()
