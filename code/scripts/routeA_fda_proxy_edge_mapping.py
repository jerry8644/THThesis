#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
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
    return np.sort(t.astype(float))


def _dedup_merge(times: np.ndarray, merge_tol_sec: float) -> np.ndarray:
    if times.size == 0:
        return times
    times = np.sort(times.astype(float))
    out = [float(times[0])]
    for x in times[1:]:
        if float(x) - out[-1] <= float(merge_tol_sec):
            continue
        out.append(float(x))
    return np.asarray(out, dtype=float)


def _load_trial_signal(raw_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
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


def _nearest_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    For each value in a, compute signed distance to nearest in b (nearest - a).
    """
    if a.size == 0 or b.size == 0:
        return np.array([], dtype=float)
    b = np.sort(b.astype(float))
    out = np.empty(len(a), dtype=float)
    for i, x in enumerate(a.astype(float)):
        j = int(np.searchsorted(b, x))
        cand = []
        if j > 0:
            cand.append(b[j - 1])
        if j < len(b):
            cand.append(b[j])
        best = min(cand, key=lambda y: abs(float(y) - float(x)))
        out[i] = float(best) - float(x)
    return out


def _err_stats(errs: np.ndarray) -> Dict[str, float]:
    if errs.size == 0:
        return {"median_abs": float("nan"), "p95_abs": float("nan"), "mean_signed": float("nan")}
    abs_err = np.abs(errs)
    return {
        "median_abs": float(np.median(abs_err)),
        "p95_abs": float(np.quantile(abs_err, 0.95)),
        "mean_signed": float(np.mean(errs)),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Map proxy events to nearest walkway HS/TO edges (RouteA FDA sample).")
    p.add_argument("--parsed-dir", required=True, help="Output dir from routeA_fda_parse_sample.py")
    p.add_argument("--tol-sec", type=float, default=0.08, help="Within-tolerance threshold (sec). Default 0.08.")
    p.add_argument("--merge-tol-sec", type=float, default=0.05, help="Merge tol when combining left/right events.")
    p.add_argument(
        "--edge-window-pad-sec",
        type=float,
        default=0.50,
        help="Only evaluate proxy events within [min_edge-pad, max_edge+pad] to avoid counting pre/post-walk junk.",
    )
    p.add_argument("--der-min-sep", type=float, default=0.40)
    p.add_argument("--emd-min-sep", type=float, default=0.40)
    p.add_argument("--out-dir", default="", help="Default: results/phase3/routeA/routeA_fda_proxy_mapping_<tag>/")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    parsed = Path(args.parsed_dir)
    index_csv = parsed / "index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(str(index_csv))
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / f"routeA_fda_proxy_mapping_{_now_tag()}")
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(index_csv)
    rows: List[Dict[str, object]] = []

    for _, r in idx.iterrows():
        trial_id = str(r["trial_id"])
        pairing = str(r.get("pairing", ""))
        device = str(r.get("device", ""))
        raw_csv = Path(str(r["raw_csv"]))
        t, mag = _load_trial_signal(raw_csv)
        fs = _fs_from_t(t)

        hs = _dedup_merge(
            np.concatenate([_load_times(Path(str(r["hs_left"]))), _load_times(Path(str(r["hs_right"])))], axis=0),
            merge_tol_sec=float(args.merge_tol_sec),
        )
        to = _dedup_merge(
            np.concatenate([_load_times(Path(str(r["to_left"]))), _load_times(Path(str(r["to_right"])))], axis=0),
            merge_tol_sec=float(args.merge_tol_sec),
        )
        edges = np.sort(np.concatenate([hs, to], axis=0).astype(float))
        if edges.size:
            win_lo = float(edges.min() - float(args.edge_window_pad_sec))
            win_hi = float(edges.max() + float(args.edge_window_pad_sec))
        else:
            win_lo, win_hi = float("-inf"), float("inf")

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
        proxies = {
            "derivative_phase_magnitude": t[der_idxs.astype(int)] if len(der_idxs) else np.array([], dtype=float),
            "emd_zero_crossing_magnitude": t[emd_idxs.astype(int)] if len(emd_idxs) else np.array([], dtype=float),
        }

        for proxy_name, pred in proxies.items():
            if pred.size and np.isfinite(win_lo) and np.isfinite(win_hi):
                pred = pred[(pred >= win_lo) & (pred <= win_hi)]

            # Map each predicted event to nearest HS and nearest TO separately.
            d_hs = _nearest_dist(pred, hs)
            d_to = _nearest_dist(pred, to)
            d_edge = _nearest_dist(pred, edges)

            # classify each pred as closer to HS or TO (when both exist)
            closer = None
            if d_hs.size and d_to.size:
                closer = np.where(np.abs(d_hs) <= np.abs(d_to), "HS", "TO")

            stats_edge = _err_stats(d_edge)
            within_tol = float(np.mean(np.abs(d_edge) <= float(args.tol_sec))) if d_edge.size else float("nan")
            hs_share = float(np.mean(closer == "HS")) if closer is not None else float("nan")
            to_share = float(np.mean(closer == "TO")) if closer is not None else float("nan")

            rows.append(
                {
                    "trial_id": trial_id,
                    "pairing": pairing,
                    "device": device,
                    "proxy": proxy_name,
                    "fs": float(fs),
                    "n_pred": int(len(pred)),
                    "n_hs": int(len(hs)),
                    "n_to": int(len(to)),
                    "edge_window_lo": float(win_lo),
                    "edge_window_hi": float(win_hi),
                    "edge_median_abs_sec": float(stats_edge["median_abs"]),
                    "edge_p95_abs_sec": float(stats_edge["p95_abs"]),
                    "edge_mean_signed_sec": float(stats_edge["mean_signed"]),
                    "pred_within_tol_rate": float(within_tol),
                    "pred_closer_hs_rate": float(hs_share),
                    "pred_closer_to_rate": float(to_share),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_trial_mapping.csv", index=False)

    # Aggregate by proxy (and optionally pairing)
    agg_rows: List[Dict[str, object]] = []
    for (proxy,), g in df.groupby(["proxy"]):
        agg_rows.append(
            {
                "proxy": proxy,
                "trials": int(g["trial_id"].nunique()),
                "pred_within_tol_rate_mean": float(np.nanmean(g["pred_within_tol_rate"])),
                "edge_median_abs_median": float(np.nanmedian(g["edge_median_abs_sec"])),
                "edge_p95_abs_median": float(np.nanmedian(g["edge_p95_abs_sec"])),
                "pred_closer_hs_rate_mean": float(np.nanmean(g["pred_closer_hs_rate"])),
                "pred_closer_to_rate_mean": float(np.nanmean(g["pred_closer_to_rate"])),
                "pred_per_edge_ratio_mean": float(np.nanmean(g["n_pred"] / (g["n_hs"] + g["n_to"]).replace(0, np.nan))),
            }
        )
    agg = pd.DataFrame(agg_rows).sort_values(["proxy"]).reset_index(drop=True)
    agg.to_csv(out_dir / "summary_table.csv", index=False)

    lines: List[str] = []
    lines.append("# RouteA FDA sample — Proxy → nearest walkway edge mapping")
    lines.append("")
    lines.append(f"- parsed_dir: `{parsed}`")
    lines.append(f"- tol_sec: `{float(args.tol_sec)}`")
    lines.append(f"- edge_window_pad_sec: `{float(args.edge_window_pad_sec)}`")
    lines.append(f"- derivative min_sep: `{float(args.der_min_sep)}`")
    lines.append(f"- emd min_sep: `{float(args.emd_min_sep)}`")
    lines.append("")
    lines.append("## Summary (mean rates; error stats are median-of-trial)")
    lines.append("")
    lines.append("| proxy | trials | pred_within_tol_rate_mean | edge_median_abs_median (s) | edge_p95_abs_median (s) | pred_closer_hs_rate_mean | pred_closer_to_rate_mean | pred_per_edge_ratio_mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['proxy']} | {int(r['trials'])} | {float(r['pred_within_tol_rate_mean']):.3f} | {float(r['edge_median_abs_median']):.3f} | {float(r['edge_p95_abs_median']):.3f} | {float(r['pred_closer_hs_rate_mean']):.3f} | {float(r['pred_closer_to_rate_mean']):.3f} | {float(r['pred_per_edge_ratio_mean']):.3f} |"
        )
    lines.append("")
    lines.append("## Files")
    lines.append(f"- `{out_dir / 'per_trial_mapping.csv'}`")
    lines.append(f"- `{out_dir / 'summary_table.csv'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_dir / "summary.md"))


if __name__ == "__main__":
    main()
