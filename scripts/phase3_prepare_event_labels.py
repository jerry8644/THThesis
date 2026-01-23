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
from src.phase3_event_proxies import (  # noqa: E402
    proxy_bandpass_zero_cross_events,
    proxy_derivative_phase_events,
    proxy_emd_zero_cross_events,
)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _scan_csvs() -> List[Path]:
    root = REPO_ROOT / "data" / "raw"
    if not root.exists():
        return []
    return sorted(root.glob("*/Data */Raw Data.csv"))


def _dataset_key(csv_path: Path) -> str:
    # data/raw/<mode>/Data <k>/Raw Data.csv -> "<mode>/Data <k>"
    rel = csv_path.parent.relative_to(REPO_ROOT / "data" / "raw")
    return str(rel)


def _parse_data_id(dataset: str) -> str:
    # "<mode>/Data 1" -> "Data 1"
    parts = dataset.split("/")
    return parts[-1] if parts else dataset


def _ipi_mean(t: np.ndarray, idxs: np.ndarray) -> float:
    if len(idxs) < 2:
        return float("nan")
    ipi = np.diff(t[idxs].astype(float))
    return float(np.mean(ipi)) if ipi.size else float("nan")


def _write_events_csv(out_dir: Path, name: str, dataset: str, t: np.ndarray, idxs: np.ndarray) -> Path:
    p = out_dir / name / dataset.replace("/", "__")
    p.mkdir(parents=True, exist_ok=True)
    out_csv = p / "events.csv"
    times = t[idxs].astype(float) if len(idxs) else np.array([], dtype=float)
    df = pd.DataFrame({"event_index": idxs.astype(int), "event_time_sec": times})
    df.to_csv(out_csv, index=False)
    return out_csv


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase3 prep: generate event timestamps for selected Phase2D proxies.")
    p.add_argument("--output-dir", default="", help="Default: results/phase3_event_labels_<tag>")
    p.add_argument("--seed", type=int, default=0, help="Seed for random-events baseline.")
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--include-random", action="store_true", help="Also generate random_events with same count as emd proxy.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_event_labels_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    csvs = _scan_csvs()
    if not csvs:
        raise FileNotFoundError("No CSVs found under data/raw/*/Data */Raw Data.csv")

    rows: List[Dict[str, Any]] = []

    rng = np.random.default_rng(int(args.seed))

    for csv in csvs:
        dataset = _dataset_key(csv)
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv, "magnitude")
        fs = _sampling_rate(t)

        emd_idxs = proxy_emd_zero_cross_events(t, sig, fs, bandpass_hz=(0.6, 3.0), max_imfs=3, sifts=8, min_sep_sec=0.20)
        bpzc_idxs = proxy_bandpass_zero_cross_events(t, sig, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=0.20)
        der_idxs = proxy_derivative_phase_events(t, sig, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=0.30)

        emd_csv = _write_events_csv(out_root, "emd_zero_crossing_magnitude", dataset, t, emd_idxs)
        bpzc_csv = _write_events_csv(out_root, "bandpass_zero_crossing_magnitude", dataset, t, bpzc_idxs)
        der_csv = _write_events_csv(out_root, "derivative_phase_magnitude", dataset, t, der_idxs)

        rnd_emd_csv: str = ""
        rnd_bpzc_csv: str = ""
        if bool(args.include_random) and len(emd_idxs) >= 3:
            # same count as emd, uniform on [window, end-window]
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = rng.integers(lo, hi, size=int(len(emd_idxs))).astype(int)
            rnd_idxs = np.sort(rnd_idxs)
            rnd_emd_csv = str(_write_events_csv(out_root, "random_events_like_emd", dataset, t, rnd_idxs))

        if bool(args.include_random) and len(bpzc_idxs) >= 3:
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = rng.integers(lo, hi, size=int(len(bpzc_idxs))).astype(int)
            rnd_idxs = np.sort(rnd_idxs)
            rnd_bpzc_csv = str(_write_events_csv(out_root, "random_events_like_bpzc", dataset, t, rnd_idxs))

        rows.append(
            {
                "dataset": dataset,
                "speed": speed,
                "data_id": _parse_data_id(dataset),
                "fs_hz": float(fs),
                "emd_count": int(len(emd_idxs)),
                "emd_ipi_mean": _ipi_mean(t, emd_idxs),
                "bpzc_count": int(len(bpzc_idxs)),
                "bpzc_ipi_mean": _ipi_mean(t, bpzc_idxs),
                "der_count": int(len(der_idxs)),
                "der_ipi_mean": _ipi_mean(t, der_idxs),
                "emd_events_csv": str(emd_csv),
                "bpzc_events_csv": str(bpzc_csv),
                "der_events_csv": str(der_csv),
                "rnd_emd_events_csv": rnd_emd_csv,
                "rnd_bpzc_events_csv": rnd_bpzc_csv,
            }
        )

    df = pd.DataFrame(rows).sort_values(["speed", "dataset"]).reset_index(drop=True)
    df.to_csv(out_root / "events_summary.csv", index=False)

    # speed-level summary
    speed_summary = (
        df.groupby("speed", dropna=False)[
            ["emd_count", "emd_ipi_mean", "bpzc_count", "bpzc_ipi_mean", "der_count", "der_ipi_mean"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    speed_summary.to_csv(out_root / "events_by_speed.csv", index=False)

    md = [
        "# Phase3 Prep: Event Label Export",
        "",
        f"- output_dir: `{out_root}`",
        f"- proxies: emd_zero_crossing_magnitude (min_sep=0.20, bandpass=0.6–3.0), bandpass_zero_crossing_magnitude (min_sep=0.20, bandpass=0.6–3.0), derivative_phase_magnitude (min_sep=0.30, bandpass=0.6–3.0)",
        f"- include_random_like_proxies: {bool(args.include_random)} (seed={int(args.seed)})",
        "",
        "## Files",
        f"- `{out_root / 'events_summary.csv'}`",
        f"- `{out_root / 'events_by_speed.csv'}`",
        "",
        "## Notes",
        "- This script only exports timestamps; Phase3 training/evaluation will read these and build learning targets with a tolerance window.",
    ]
    (out_root / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
