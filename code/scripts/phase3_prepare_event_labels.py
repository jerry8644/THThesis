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
from src.phase3_event_proxies import (  # noqa: E402
    proxy_bandpass_zero_cross_events,
    proxy_derivative_phase_events,
    proxy_emd_zero_cross_events,
    proxy_energy_ratio_events,
    proxy_highband_energy_peaks_events,
    proxy_masked_pca_recon_minima_events,
    proxy_spectral_entropy_minima_events,
)
from scripts._dataset_selection import dataset_keys_to_csv_paths, select_datasets  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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


def _stratified_random_indices(rng: np.random.Generator, lo: int, hi: int, n_events: int, n_bins: int = 10) -> np.ndarray:
    if n_events <= 0:
        return np.array([], dtype=int)
    lo = int(lo)
    hi = int(hi)
    if hi <= lo + 1:
        return np.array([], dtype=int)
    bins = int(max(1, min(n_bins, n_events)))
    edges = np.linspace(lo, hi, bins + 1).astype(int)
    counts = [n_events // bins] * bins
    for i in range(n_events - sum(counts)):
        counts[i % bins] += 1
    idxs: List[int] = []
    for b in range(bins):
        a = int(edges[b])
        c = int(edges[b + 1])
        if c <= a:
            continue
        k = int(counts[b])
        if k <= 0:
            continue
        idxs.extend(rng.integers(a, c, size=k).astype(int).tolist())
    if not idxs:
        return np.array([], dtype=int)
    return np.sort(np.asarray(idxs, dtype=int))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase3 prep: generate event timestamps for selected Phase2D proxies.")
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_event_labels_<tag>")
    p.add_argument("--seed", type=int, default=0, help="Seed for random-events baseline.")
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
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
            "If pattern contains '/', it matches full dataset_key like 'iphone_walk_*/Data 1'. "
            "Otherwise it matches the dataset folder name like 'iphone_walk_*'."
        ),
    )
    p.add_argument(
        "--dataset-prefix",
        action="append",
        default=[],
        help="Optional dataset folder prefix filter (repeatable). Example: --dataset-prefix iphone_walk_handheld_",
    )
    p.add_argument("--include-random", action="store_true", help="Also generate random_events with same count as emd proxy.")
    p.add_argument("--include-energy", action="store_true", help="Also export energy-based proxies (axis:x).")
    p.add_argument("--include-phase2d-backups", action="store_true", help="Also export Phase2D backup proxies (magnitude).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_event_labels_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    data_root = REPO_ROOT / "data" / "raw"
    sel = select_datasets(
        data_root=data_root,
        manifest=str(args.manifest),
        dataset_globs=list(args.dataset_glob or []),
        dataset_prefixes=list(args.dataset_prefix or []),
    )
    csvs = dataset_keys_to_csv_paths(REPO_ROOT, sel.dataset_keys)
    pd.DataFrame({"dataset_key": sel.dataset_keys}).to_csv(out_root / "datasets_used.csv", index=False)

    rows: List[Dict[str, Any]] = []

    rng = np.random.default_rng(int(args.seed))

    for csv in csvs:
        dataset = _dataset_key(csv)
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv, "magnitude")
        fs = _sampling_rate(t)

        emd_idxs = proxy_emd_zero_cross_events(t, sig, fs, bandpass_hz=(0.6, 3.0), max_imfs=6, sifts=8, min_sep_sec=0.20)
        bpzc_idxs = proxy_bandpass_zero_cross_events(t, sig, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=0.20)
        der_idxs = proxy_derivative_phase_events(t, sig, fs, bandpass_hz=(0.6, 3.0), min_sep_sec=0.30)

        emd_csv = _write_events_csv(out_root, "emd_zero_crossing_magnitude", dataset, t, emd_idxs)
        bpzc_csv = _write_events_csv(out_root, "bandpass_zero_crossing_magnitude", dataset, t, bpzc_idxs)
        der_csv = _write_events_csv(out_root, "derivative_phase_magnitude", dataset, t, der_idxs)

        energy_ratio_csv: str = ""
        highband_csv: str = ""
        hb_count = 0
        if bool(args.include_energy):
            _, sig_x = _load_signal(csv, "axis:x")
            er_idxs = proxy_energy_ratio_events(
                t,
                sig_x,
                fs,
                low_band_hz=(0.6, 2.0),
                high_band_hz=(2.0, 6.0),
                min_sep_sec=0.40,
            )
            hb_idxs = proxy_highband_energy_peaks_events(
                t,
                sig_x,
                fs,
                high_band_hz=(2.0, 6.0),
                min_sep_sec=0.40,
            )
            hb_count = int(len(hb_idxs))
            energy_ratio_csv = str(_write_events_csv(out_root, "energy_ratio_axisx", dataset, t, er_idxs))
            highband_csv = str(_write_events_csv(out_root, "highband_energy_peaks_axisx", dataset, t, hb_idxs))

        entropy_csv: str = ""
        masked_pca_csv: str = ""
        ent_count = 0
        mpca_count = 0
        if bool(args.include_phase2d_backups):
            ent_idxs = proxy_spectral_entropy_minima_events(
                t,
                sig,
                fs,
                bandpass_hz=(0.6, 6.0),
                window_sec=1.0,
                hop_sec=0.05,
                min_sep_sec=0.40,
            )
            mpca_idxs = proxy_masked_pca_recon_minima_events(
                t,
                sig,
                fs,
                window_sec=1.0,
                hop_sec=0.05,
                rank=6,
                mask_frac=0.30,
                min_sep_sec=0.40,
                seed=0,
            )
            ent_count = int(len(ent_idxs))
            mpca_count = int(len(mpca_idxs))
            entropy_csv = str(_write_events_csv(out_root, "spectral_entropy_minima_magnitude", dataset, t, ent_idxs))
            masked_pca_csv = str(_write_events_csv(out_root, "masked_pca_recon_minima_magnitude", dataset, t, mpca_idxs))

        rnd_emd_csv: str = ""
        rnd_bpzc_csv: str = ""
        if bool(args.include_random) and len(emd_idxs) >= 3:
            # same count as emd, uniform on [window, end-window]
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(len(emd_idxs)))
            rnd_emd_csv = str(_write_events_csv(out_root, "random_events_like_emd", dataset, t, rnd_idxs))

        if bool(args.include_random) and len(bpzc_idxs) >= 3:
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(len(bpzc_idxs)))
            rnd_bpzc_csv = str(_write_events_csv(out_root, "random_events_like_bpzc", dataset, t, rnd_idxs))

        rnd_hb_csv: str = ""
        if bool(args.include_random) and bool(args.include_energy) and hb_count >= 3:
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(hb_count))
            rnd_hb_csv = str(_write_events_csv(out_root, "random_events_like_highband", dataset, t, rnd_idxs))

        rnd_ent_csv: str = ""
        if bool(args.include_random) and bool(args.include_phase2d_backups) and ent_count >= 3:
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(ent_count))
            rnd_ent_csv = str(_write_events_csv(out_root, "random_events_like_entropy", dataset, t, rnd_idxs))

        rnd_mpca_csv: str = ""
        if bool(args.include_random) and bool(args.include_phase2d_backups) and mpca_count >= 3:
            window_sec = 0.30
            half = int(round(window_sec * fs))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(mpca_count))
            rnd_mpca_csv = str(_write_events_csv(out_root, "random_events_like_masked_pca", dataset, t, rnd_idxs))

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
                "entropy_count": int(ent_count),
                "masked_pca_count": int(mpca_count),
                "emd_events_csv": str(emd_csv),
                "bpzc_events_csv": str(bpzc_csv),
                "der_events_csv": str(der_csv),
                "energy_ratio_events_csv": energy_ratio_csv,
                "highband_events_csv": highband_csv,
                "entropy_events_csv": entropy_csv,
                "masked_pca_events_csv": masked_pca_csv,
                "rnd_emd_events_csv": rnd_emd_csv,
                "rnd_bpzc_events_csv": rnd_bpzc_csv,
                "rnd_highband_events_csv": rnd_hb_csv,
                "rnd_entropy_events_csv": rnd_ent_csv,
                "rnd_masked_pca_events_csv": rnd_mpca_csv,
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
        f"- include_energy_proxies: {bool(args.include_energy)} (axis:x; energy_ratio_axisx + highband_energy_peaks_axisx)",
        f"- include_phase2d_backup_proxies: {bool(args.include_phase2d_backups)} (magnitude; spectral_entropy_minima_magnitude + masked_pca_recon_minima_magnitude)",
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
