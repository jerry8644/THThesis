#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


def _read_events_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.array([], dtype=int), np.array([], dtype=float)
    df = pd.read_csv(path)
    if "event_index" not in df.columns or "event_time_sec" not in df.columns:
        return np.array([], dtype=int), np.array([], dtype=float)
    idx = df["event_index"].to_numpy(dtype=int)
    t = df["event_time_sec"].to_numpy(dtype=float)
    order = np.argsort(t)
    return idx[order], t[order]


def _write_events_csv(path: Path, idx: np.ndarray, t: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"event_index": idx.astype(int), "event_time_sec": t.astype(float)})
    df.to_csv(path, index=False)


def _merge_union(
    a_idx: np.ndarray,
    a_t: np.ndarray,
    b_idx: np.ndarray,
    b_t: np.ndarray,
    *,
    merge_tol_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    events: List[Tuple[int, float]] = []
    events += list(zip(a_idx.tolist(), a_t.tolist()))
    events += list(zip(b_idx.tolist(), b_t.tolist()))
    events.sort(key=lambda x: x[1])
    if not events:
        return np.array([], dtype=int), np.array([], dtype=float)

    merged: List[Tuple[int, float]] = [events[0]]
    for idx, t in events[1:]:
        last_idx, last_t = merged[-1]
        if abs(t - last_t) <= float(merge_tol_sec):
            merged[-1] = (int(round((last_idx + idx) / 2.0)), float((last_t + t) / 2.0))
        else:
            merged.append((idx, t))
    out_idx = np.array([x[0] for x in merged], dtype=int)
    out_t = np.array([x[1] for x in merged], dtype=float)
    return out_idx, out_t


def _intersection_by_time(
    a_idx: np.ndarray,
    a_t: np.ndarray,
    b_idx: np.ndarray,
    b_t: np.ndarray,
    *,
    match_tol_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(a_t) == 0 or len(b_t) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    out: List[Tuple[int, float]] = []
    j = 0
    for i in range(len(a_t)):
        ta = float(a_t[i])
        while j + 1 < len(b_t) and float(b_t[j + 1]) < ta:
            j += 1
        candidates = [j]
        if j + 1 < len(b_t):
            candidates.append(j + 1)
        best_k = None
        best_dt = None
        for k in candidates:
            dt = abs(float(b_t[k]) - ta)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_k = k
        if best_k is None or best_dt is None:
            continue
        if best_dt <= float(match_tol_sec):
            tb = float(b_t[best_k])
            idx = int(round((int(a_idx[i]) + int(b_idx[best_k])) / 2.0))
            t = float((ta + tb) / 2.0)
            out.append((idx, t))
    if not out:
        return np.array([], dtype=int), np.array([], dtype=float)
    out.sort(key=lambda x: x[1])
    out_idx = np.array([x[0] for x in out], dtype=int)
    out_t = np.array([x[1] for x in out], dtype=float)
    return out_idx, out_t


def _scan_datasets(events_dir: Path, proxy: str) -> List[str]:
    root = events_dir / proxy
    if not root.exists():
        return []
    datasets: List[str] = []
    for p in sorted(root.glob("*/events.csv")):
        datasets.append(p.parent.name.replace("__", "/"))
    return datasets


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combine two Phase3 event-label proxies into union / intersection proxies.")
    p.add_argument("--events-dir", required=True, help="Root output from phase3_prepare_event_labels.py")
    p.add_argument("--proxy-a", required=True)
    p.add_argument("--proxy-b", required=True)
    p.add_argument("--out-proxy-union", default="")
    p.add_argument("--out-proxy-intersection", default="")
    p.add_argument("--match-tol-sec", type=float, default=0.05, help="Time tolerance to consider A/B the same event.")
    p.add_argument("--merge-tol-sec", type=float, default=0.10, help="Union merge tolerance to deduplicate close events.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    events_dir = Path(args.events_dir).expanduser().resolve()
    proxy_a = str(args.proxy_a)
    proxy_b = str(args.proxy_b)
    out_union = str(args.out_proxy_union) if args.out_proxy_union else f"{proxy_a}__OR__{proxy_b}"
    out_inter = (
        str(args.out_proxy_intersection) if args.out_proxy_intersection else f"{proxy_a}__AND__{proxy_b}"
    )

    datasets = _scan_datasets(events_dir, proxy_a)
    if not datasets:
        raise FileNotFoundError(f"No datasets found under {events_dir/proxy_a}")

    for dataset in datasets:
        key = dataset.replace("/", "__")
        a_csv = events_dir / proxy_a / key / "events.csv"
        b_csv = events_dir / proxy_b / key / "events.csv"
        a_idx, a_t = _read_events_csv(a_csv)
        b_idx, b_t = _read_events_csv(b_csv)

        u_idx, u_t = _merge_union(a_idx, a_t, b_idx, b_t, merge_tol_sec=float(args.merge_tol_sec))
        i_idx, i_t = _intersection_by_time(a_idx, a_t, b_idx, b_t, match_tol_sec=float(args.match_tol_sec))

        _write_events_csv(events_dir / out_union / key / "events.csv", u_idx, u_t)
        _write_events_csv(events_dir / out_inter / key / "events.csv", i_idx, i_t)


if __name__ == "__main__":
    main()

