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


def _nearest_idx(sorted_b: np.ndarray, x: float) -> int:
    j = int(np.searchsorted(sorted_b, x))
    cand: List[int] = []
    if j > 0:
        cand.append(j - 1)
    if j < len(sorted_b):
        cand.append(j)
    return min(cand, key=lambda i: abs(float(sorted_b[i]) - float(x)))


def _nearest_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    For each a_i, return delta = a_i - nearest(b).
    """
    if a.size == 0 or b.size == 0:
        return np.array([], dtype=float)
    b = np.sort(b.astype(float))
    out = np.empty(len(a), dtype=float)
    for i, x in enumerate(a.astype(float)):
        k = _nearest_idx(b, float(x))
        out[i] = float(x) - float(b[k])
    return out


def _split_bouts(edges: np.ndarray, gap_sec: float, min_edges: int) -> List[np.ndarray]:
    if edges.size == 0:
        return []
    edges = np.sort(edges.astype(float))
    gaps = np.diff(edges)
    cut = np.where(gaps > float(gap_sec))[0]
    bouts: List[np.ndarray] = []
    start = 0
    for ci in cut:
        end = ci + 1
        seg = edges[start:end]
        if len(seg) >= int(min_edges):
            bouts.append(seg)
        start = end
    seg = edges[start:]
    if len(seg) >= int(min_edges):
        bouts.append(seg)
    return bouts


def _stats(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"n": 0, "median": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RouteA FDA: estimate which walkway edge (HS/TO) each proxy aligns to, and typical offset.")
    p.add_argument("--parsed-dir", required=True, help="Output dir from routeA_fda_parse_sample.py")
    p.add_argument("--tol-sec", type=float, default=0.08)
    p.add_argument("--merge-tol-sec", type=float, default=0.05)
    p.add_argument("--bout-gap-sec", type=float, default=1.50)
    p.add_argument("--min-bout-edges", type=int, default=20)
    p.add_argument("--pad-sec", type=float, default=0.50)
    p.add_argument("--der-min-sep", type=float, default=0.40)
    p.add_argument("--emd-min-sep", type=float, default=0.40)
    p.add_argument("--out-dir", default="", help="Default: results/phase3/routeA/routeA_fda_phase_mapping_<tag>/")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    parsed = Path(args.parsed_dir)
    index_csv = parsed / "index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(str(index_csv))

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / f"routeA_fda_phase_mapping_{_now_tag()}")
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(index_csv)
    per_rows: List[Dict[str, object]] = []

    pooled: Dict[str, Dict[str, List[float]]] = {
        "derivative_phase_magnitude": {"HS": [], "TO": []},
        "emd_zero_crossing_magnitude": {"HS": [], "TO": []},
    }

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
        bouts = _split_bouts(edges, gap_sec=float(args.bout_gap_sec), min_edges=int(args.min_bout_edges))
        if not bouts:
            continue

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

        for bout_i, bout_edges in enumerate(bouts, start=1):
            win_lo = float(bout_edges.min() - float(args.pad_sec))
            win_hi = float(bout_edges.max() + float(args.pad_sec))
            hs_b = hs[(hs >= win_lo) & (hs <= win_hi)]
            to_b = to[(to >= win_lo) & (to <= win_hi)]

            for proxy_name, pred_all in proxies.items():
                pred = pred_all[(pred_all >= win_lo) & (pred_all <= win_hi)] if pred_all.size else np.array([], dtype=float)
                if pred.size == 0:
                    continue

                # Assign to HS/TO by whichever is closer; delta is pred - nearest(edge).
                delta_hs = _nearest_delta(pred, hs_b) if hs_b.size else np.full(len(pred), np.nan)
                delta_to = _nearest_delta(pred, to_b) if to_b.size else np.full(len(pred), np.nan)
                if hs_b.size and to_b.size:
                    assign_hs = np.abs(delta_hs) <= np.abs(delta_to)
                    assigned = np.where(assign_hs, "HS", "TO")
                    assigned_delta = np.where(assign_hs, delta_hs, delta_to)
                elif hs_b.size:
                    assigned = np.array(["HS"] * len(pred), dtype=object)
                    assigned_delta = delta_hs
                elif to_b.size:
                    assigned = np.array(["TO"] * len(pred), dtype=object)
                    assigned_delta = delta_to
                else:
                    continue

                within = np.isfinite(assigned_delta) & (np.abs(assigned_delta) <= float(args.tol_sec))
                within_rate = float(np.mean(within)) if within.size else float("nan")

                # Only pool deltas that are within tolerance (the “credible alignment” subset).
                if np.any(within):
                    for a, d in zip(assigned[within], assigned_delta[within], strict=False):
                        pooled[proxy_name][str(a)].append(float(d))

                # Per-bout summary row
                hs_share = float(np.mean(assigned[within] == "HS")) if np.any(within) else float("nan")
                to_share = float(np.mean(assigned[within] == "TO")) if np.any(within) else float("nan")
                per_rows.append(
                    {
                        "trial_id": trial_id,
                        "pairing": pairing,
                        "device": device,
                        "proxy": proxy_name,
                        "bout": int(bout_i),
                        "win_lo": float(win_lo),
                        "win_hi": float(win_hi),
                        "n_pred": int(len(pred)),
                        "n_hs": int(len(hs_b)),
                        "n_to": int(len(to_b)),
                        "within_tol_rate": float(within_rate),
                        "within_tol_hs_share": float(hs_share),
                        "within_tol_to_share": float(to_share),
                    }
                )

    per = pd.DataFrame(per_rows)
    per.to_csv(out_dir / "per_bout_summary.csv", index=False)

    # Aggregate
    agg_rows: List[Dict[str, object]] = []
    for proxy, g in per.groupby("proxy"):
        agg_rows.append(
            {
                "proxy": proxy,
                "trials": int(g["trial_id"].nunique()),
                "bouts": int(g["bout"].nunique()),
                "within_tol_rate_mean": float(np.nanmean(g["within_tol_rate"])),
                "within_tol_hs_share_mean": float(np.nanmean(g["within_tol_hs_share"])),
                "within_tol_to_share_mean": float(np.nanmean(g["within_tol_to_share"])),
                "pred_per_edge_ratio_mean": float(np.nanmean(g["n_pred"] / (g["n_hs"] + g["n_to"]).replace(0, np.nan))),
            }
        )
    agg = pd.DataFrame(agg_rows).sort_values("proxy").reset_index(drop=True)
    agg.to_csv(out_dir / "aggregate.csv", index=False)

    # Mapping deltas (pooled within-tol)
    map_rows: List[Dict[str, object]] = []
    for proxy, by_label in pooled.items():
        for label in ("HS", "TO"):
            arr = np.asarray(by_label[label], dtype=float)
            s = _stats(arr)
            map_rows.append(
                {
                    "proxy": proxy,
                    "assigned_label": label,
                    "n_within_tol": int(s["n"]),
                    "delta_median_sec": float(s["median"]),
                    "delta_p10_sec": float(s["p10"]),
                    "delta_p90_sec": float(s["p90"]),
                }
            )
    mapping = pd.DataFrame(map_rows).sort_values(["proxy", "assigned_label"]).reset_index(drop=True)
    mapping.to_csv(out_dir / "mapping_deltas_within_tol.csv", index=False)

    # Markdown
    lines: List[str] = []
    lines.append("# RouteA FDA sample — Phase mapping report (proxy → HS/TO edge)")
    lines.append("")
    lines.append(f"- parsed_dir: `{parsed}`")
    lines.append(f"- tol_sec: `{float(args.tol_sec)}`")
    lines.append(f"- bout_gap_sec: `{float(args.bout_gap_sec)}`")
    lines.append(f"- min_bout_edges: `{int(args.min_bout_edges)}`")
    lines.append(f"- pad_sec: `{float(args.pad_sec)}`")
    lines.append(f"- derivative min_sep: `{float(args.der_min_sep)}`")
    lines.append(f"- emd min_sep: `{float(args.emd_min_sep)}`")
    lines.append("")
    lines.append("## Aggregate (what fraction of proxy events fall close to a walkway edge?)")
    lines.append("")
    lines.append("| proxy | trials | bouts | within_tol_rate_mean | within_tol_hs_share_mean | within_tol_to_share_mean | pred_per_edge_ratio_mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['proxy']} | {int(r['trials'])} | {int(r['bouts'])} | {float(r['within_tol_rate_mean']):.3f} | {float(r['within_tol_hs_share_mean']):.3f} | {float(r['within_tol_to_share_mean']):.3f} | {float(r['pred_per_edge_ratio_mean']):.3f} |"
        )
    lines.append("")
    lines.append("## Mapping deltas (within tolerance only; delta = pred_time - nearest_edge_time)")
    lines.append("")
    lines.append("| proxy | assigned_label | n_within_tol | delta_median (s) | delta_p10 (s) | delta_p90 (s) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for _, r in mapping.iterrows():
        lines.append(
            f"| {r['proxy']} | {r['assigned_label']} | {int(r['n_within_tol'])} | {float(r['delta_median_sec']):.3f} | {float(r['delta_p10_sec']):.3f} | {float(r['delta_p90_sec']):.3f} |"
        )
    lines.append("")
    lines.append("## Files")
    lines.append(f"- `{out_dir / 'per_bout_summary.csv'}`")
    lines.append(f"- `{out_dir / 'aggregate.csv'}`")
    lines.append(f"- `{out_dir / 'mapping_deltas_within_tol.csv'}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_dir / "summary.md"))


if __name__ == "__main__":
    main()
