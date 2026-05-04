#!/usr/bin/env python3
"""Load and convert the Clinical Gait Signals Dataset (Voisard et al. 2025, Figshare)
into the phyphox-compatible CSV format expected by the existing thesis pipeline.

Source: https://doi.org/10.6084/m9.figshare.28226816
Ref:    Voisard et al., "Clinical Gait Signals Dataset", Figshare, 2025.

Usage:
    python scripts/load_public_datasets.py --dataset-dir data/public_datasets/clinical_gait/dataset
    python scripts/load_public_datasets.py --cohort all --max-trials 5
    python scripts/load_public_datasets.py --cohort HS,HOA --sensor LB
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# category -> cohort dir mapping inside the dataset
CATEGORY_COHORTS: Dict[str, List[str]] = {
    "healthy": ["HS"],
    "ortho": ["HOA", "KOA", "ACL"],
    "neuro": ["CVA", "PD", "CIPN", "RIL"],
}
ALL_COHORTS = [c for cohorts in CATEGORY_COHORTS.values() for c in cohorts]

# Column names in the raw data txt files (space-separated)
RAW_COLUMNS = [
    "Time (s)",
    "Acc_X (m/s^2)",
    "Acc_Y (m/s^2)",
    "Acc_Z (m/s^2)",
    "Gyr_X (deg/s)",
    "Gyr_Y (deg/s)",
    "Gyr_Z (deg/s)",
    "Mag_X (uT)",
    "Mag_Y (uT)",
    "Mag_Z (uT)",
]

# Possible JSON key paths for gait events (case-insensitive fallback)
_FOOT_KEYS = [
    "LeftFootEvents",
    "left_foot_events",
    "leftFootEvents",
    "Left_Foot_Events",
    "leftGaitEvents",
]
_RIGHT_FOOT_KEYS = [
    "RightFootEvents",
    "right_foot_events",
    "rightFootEvents",
    "Right_Foot_Events",
    "rightGaitEvents",
]
_IC_KEYS = ["InitialContact", "initial_contact", "IC", "ic", "heel_strike", "HS"]
_FC_KEYS = ["FinalContact", "final_contact", "FC", "fc", "toe_off", "TO"]
_FS_KEYS = ["SamplingFrequency", "sampling_frequency", "fs", "Fs", "sampling_rate", "freq"]


# ---------------------------------------------------------------------------
# Helpers – flexible JSON key lookup
# ---------------------------------------------------------------------------

def _get_nested(d: Dict[str, Any], candidates: List[str]) -> Any:
    """Return the value for the first matching key, or None."""
    for key in candidates:
        if key in d:
            return d[key]
    # case-insensitive fallback
    lower_map = {k.lower(): k for k in d}
    for key in candidates:
        real = lower_map.get(key.lower())
        if real is not None:
            return d[real]
    return None


def _extract_gait_events(
    meta: Dict[str, Any],
) -> Tuple[List[int], List[int], List[int], List[int], float]:
    """Extract gait event indices and sampling rate from metadata JSON.

    Returns (left_hs, left_to, right_hs, right_to, fs).
    Any list may be empty if the corresponding events were not found.
    """
    fs_val = _get_nested(meta, _FS_KEYS)
    fs = float(fs_val) if fs_val is not None else 100.0

    def _events_for_foot(foot_candidates: List[str]) -> Tuple[List[int], List[int]]:
        foot = _get_nested(meta, foot_candidates)
        if foot is None:
            return [], []
        # Some releases store gait events as a list of [HS, TO] pairs.
        if isinstance(foot, list):
            hs_idx: List[int] = []
            to_idx: List[int] = []
            for item in foot:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    hs_idx.append(int(round(item[0])))
                    to_idx.append(int(round(item[1])))
                elif isinstance(item, (int, float)):
                    hs_idx.append(int(round(item)))
            return hs_idx, to_idx
        if not isinstance(foot, dict):
            return [], []
        ic_raw = _get_nested(foot, _IC_KEYS)
        fc_raw = _get_nested(foot, _FC_KEYS)
        ic = _to_int_list(ic_raw) if ic_raw is not None else []
        fc = _to_int_list(fc_raw) if fc_raw is not None else []
        return ic, fc

    left_hs, left_to = _events_for_foot(_FOOT_KEYS)
    right_hs, right_to = _events_for_foot(_RIGHT_FOOT_KEYS)
    return left_hs, left_to, right_hs, right_to, fs


def _to_int_list(val: Any) -> List[int]:
    """Coerce value to a list of ints (sample indices)."""
    if isinstance(val, (list, tuple)):
        return [int(round(v)) for v in val]
    if isinstance(val, (int, float)):
        return [int(round(val))]
    return []


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _read_raw_data(path: Path) -> Optional[pd.DataFrame]:
    """Read a space-separated raw data txt file, returning a DataFrame or None."""
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
    except Exception as exc:
        warnings.warn(f"Cannot read {path}: {exc}")
        return None

    if df.shape[1] < 4:
        warnings.warn(f"Too few columns ({df.shape[1]}) in {path}, skipping.")
        return None

    # If the file has a header row that got read as data, try re-reading
    if df.iloc[0, 0] == "Time":
        try:
            df = pd.read_csv(path, sep=r"\s+", comment="#")
        except Exception:
            pass

    # Assign column names (take as many as we have)
    ncols = min(df.shape[1], len(RAW_COLUMNS))
    df.columns = RAW_COLUMNS[:ncols] if df.shape[1] <= len(RAW_COLUMNS) else [
        RAW_COLUMNS[i] if i < len(RAW_COLUMNS) else f"col_{i}"
        for i in range(df.shape[1])
    ]

    # Ensure numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=[df.columns[0]], inplace=True)

    return df


def _read_meta(path: Path) -> Optional[Dict[str, Any]]:
    """Read a metadata JSON, returning dict or None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        warnings.warn(f"Cannot read metadata {path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def _find_cohort_dir(dataset_dir: Path, cohort: str) -> Optional[Path]:
    """Locate the directory for a given cohort code (e.g. 'HS') inside dataset_dir."""
    for category, cohorts in CATEGORY_COHORTS.items():
        if cohort in cohorts:
            candidate = dataset_dir / category / cohort
            if candidate.is_dir():
                return candidate
    # fallback: search recursively for a dir matching the cohort name
    for d in dataset_dir.rglob(cohort):
        if d.is_dir():
            return d
    return None


def _discover_trials(
    cohort_dir: Path, max_trials: int, sensor: str
) -> List[Tuple[str, str, Path, Path]]:
    """Discover (subject, trial_label, raw_data_path, meta_path) tuples.

    The directory structure is: cohort_dir/SUBJECT/TRIAL/*.txt
    """
    trials: List[Tuple[str, str, Path, Path]] = []
    if not cohort_dir.is_dir():
        return trials

    # Subject directories (e.g. HS_1, HS_2, ...)
    subject_dirs = sorted(
        [d for d in cohort_dir.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )

    for subj_dir in subject_dirs:
        subject = subj_dir.name
        trial_count = 0

        # Trial directories (e.g. HS_1_1, HS_1_2, ...)
        trial_dirs = sorted(
            [d for d in subj_dir.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )

        for trial_dir in trial_dirs:
            if trial_count >= max_trials:
                break

            # Look for raw data file matching the sensor tag
            raw_pattern = f"*raw_data_{sensor}*"
            raw_files = list(trial_dir.glob(raw_pattern))
            if not raw_files:
                # Try case-insensitive
                raw_files = [
                    f
                    for f in trial_dir.iterdir()
                    if f.is_file()
                    and "raw_data" in f.name.lower()
                    and sensor.lower() in f.name.lower()
                    and f.suffix.lower() == ".txt"
                ]
            if not raw_files:
                continue

            # Look for metadata JSON
            meta_files = list(trial_dir.glob("*meta*.json"))
            if not meta_files:
                meta_files = [
                    f
                    for f in trial_dir.iterdir()
                    if f.is_file()
                    and "meta" in f.name.lower()
                    and f.suffix.lower() == ".json"
                ]

            meta_path = meta_files[0] if meta_files else None
            trials.append((subject, trial_dir.name, raw_files[0], meta_path))
            trial_count += 1

    return trials


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _convert_trial(
    subject: str,
    trial_label: str,
    raw_path: Path,
    meta_path: Optional[Path],
    output_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Convert a single trial and write output files.

    Returns a summary dict, or None if the trial could not be converted.
    """
    # --- Read raw data ---
    df = _read_raw_data(raw_path)
    if df is None or df.empty:
        warnings.warn(f"Skipping {subject}/{trial_label}: no valid raw data.")
        return None

    time_col = "Time (s)"
    if time_col not in df.columns:
        # Fall back to first column
        time_col = df.columns[0]

    t_raw = df[time_col].to_numpy(dtype=float)

    # Extract acceleration columns
    acc_x_col = "Acc_X (m/s^2)" if "Acc_X (m/s^2)" in df.columns else None
    acc_y_col = "Acc_Y (m/s^2)" if "Acc_Y (m/s^2)" in df.columns else None
    acc_z_col = "Acc_Z (m/s^2)" if "Acc_Z (m/s^2)" in df.columns else None

    if not (acc_x_col and acc_y_col and acc_z_col):
        # Try positional: columns 1, 2, 3
        if df.shape[1] >= 4:
            ax = df.iloc[:, 1].to_numpy(dtype=float)
            ay = df.iloc[:, 2].to_numpy(dtype=float)
            az = df.iloc[:, 3].to_numpy(dtype=float)
        else:
            warnings.warn(f"Skipping {subject}/{trial_label}: insufficient columns.")
            return None
    else:
        ax = df[acc_x_col].to_numpy(dtype=float)
        ay = df[acc_y_col].to_numpy(dtype=float)
        az = df[acc_z_col].to_numpy(dtype=float)

    # --- Extract gait events / sampling metadata ---
    left_hs: List[int] = []
    left_to: List[int] = []
    right_hs: List[int] = []
    right_to: List[int] = []
    fs = 100.0

    if meta_path is not None:
        meta = _read_meta(meta_path)
        if meta is not None:
            left_hs, left_to, right_hs, right_to, fs = _extract_gait_events(meta)
            if not any([left_hs, left_to, right_hs, right_to]):
                warnings.warn(
                    f"No gait events found in {meta_path}. "
                    f"Available keys: {list(meta.keys())}"
                )
    else:
        warnings.warn(f"No metadata JSON for {subject}/{trial_label}.")

    # The source raw txt often stores sample index (0..N-1) instead of seconds.
    # If dt is close to one sample and we have a plausible sampling rate, convert.
    t = t_raw - t_raw[0]  # zero-offset
    if len(t_raw) >= 2 and fs > 1.0:
        raw_dt = np.diff(t_raw)
        finite_pos_dt = raw_dt[np.isfinite(raw_dt) & (raw_dt > 0)]
        dt_med_pos = float(np.median(finite_pos_dt)) if finite_pos_dt.size else float("nan")
        # Some trials store a packet counter in the first column instead of time.
        # When that counter wraps, subtracting t[0] produces a large negative jump.
        # In that case, rebuild time from sample index and metadata sampling rate.
        if np.any(raw_dt <= 0) or (np.isfinite(dt_med_pos) and 0.5 <= dt_med_pos <= 1.5):
            t = np.arange(len(t_raw), dtype=float) / float(fs)
        else:
            dt_med = float(np.median(np.diff(t)))
            if dt_med > 0.2:
                t = t / float(fs)

    abs_acc = np.sqrt(ax**2 + ay**2 + az**2)

    # --- Build pipeline-compatible CSV ---
    out_df = pd.DataFrame(
        {
            "Time (s)": t,
            "Linear Acceleration x (m/s^2)": ax,
            "Linear Acceleration y (m/s^2)": ay,
            "Linear Acceleration z (m/s^2)": az,
            "Absolute acceleration (m/s^2)": abs_acc,
        }
    )

    trial_out = output_dir / f"{subject}_{trial_label}" / "Data 1"
    trial_out.mkdir(parents=True, exist_ok=True)
    csv_path = trial_out / "Raw Data.csv"
    out_df.to_csv(csv_path, index=False)

    # Clamp indices to valid range
    n = len(t)
    left_hs = [i for i in left_hs if 0 <= i < n]
    left_to = [i for i in left_to if 0 <= i < n]
    right_hs = [i for i in right_hs if 0 <= i < n]
    right_to = [i for i in right_to if 0 <= i < n]

    # Compute event times
    all_hs_idx = sorted(set(left_hs + right_hs))
    all_to_idx = sorted(set(left_to + right_to))
    all_hs_times = [float(t[i]) for i in all_hs_idx]
    all_to_times = [float(t[i]) for i in all_to_idx]

    gt = {
        "left_hs_indices": left_hs,
        "left_to_indices": left_to,
        "right_hs_indices": right_hs,
        "right_to_indices": right_to,
        "all_hs_times_sec": all_hs_times,
        "all_to_times_sec": all_to_times,
        "sampling_rate_hz": fs,
        "source": "clinical_gait_signals_2025_voisard",
    }

    gt_path = trial_out.parent / "ground_truth.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2)

    # --- Summary row ---
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    mean_stride = float("nan")
    if len(all_hs_times) >= 2:
        diffs = np.diff(all_hs_times)
        # stride = every other HS interval for same foot, but combined HS gives step times
        # For a rough stride estimate, use every-other diff (same foot)
        # Safer: just report mean step interval from combined HS
        mean_stride = float(np.mean(diffs))

    return {
        "subject": subject,
        "trial": trial_label,
        "n_samples": n,
        "duration_sec": round(duration, 3),
        "n_hs_left": len(left_hs),
        "n_hs_right": len(right_hs),
        "n_to_left": len(left_to),
        "n_to_right": len(right_to),
        "mean_stride_time_sec": round(mean_stride, 4) if np.isfinite(mean_stride) else None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Clinical Gait Signals Dataset (Voisard et al. 2025) "
            "to phyphox-compatible pipeline format."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "dataset"),
        help="Path to extracted dataset root (default: data/public_datasets/clinical_gait/dataset)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "public_datasets" / "clinical_gait" / "converted"),
        help="Output directory for converted files (default: data/public_datasets/clinical_gait/converted)",
    )
    parser.add_argument(
        "--cohort",
        type=str,
        default="HS",
        help='Cohort(s) to process: single code, comma-separated, or "all" (default: HS)',
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=3,
        help="Maximum trials per subject (default: 3)",
    )
    parser.add_argument(
        "--sensor",
        type=str,
        default="LB",
        help="Sensor location tag to extract (default: LB = lower back)",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)

    if not dataset_dir.is_dir():
        print(f"ERROR: Dataset directory not found: {dataset_dir}", file=sys.stderr)
        print(
            "  Download from https://doi.org/10.6084/m9.figshare.28226816 "
            "and extract dataset.zip first.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Resolve cohort list
    if args.cohort.strip().lower() == "all":
        cohorts = ALL_COHORTS
    else:
        cohorts = [c.strip() for c in args.cohort.split(",") if c.strip()]
        unknown = [c for c in cohorts if c not in ALL_COHORTS]
        if unknown:
            print(
                f"WARNING: Unknown cohort(s) {unknown}. "
                f"Known: {ALL_COHORTS}. Proceeding anyway.",
                file=sys.stderr,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []
    total_converted = 0
    total_skipped = 0

    for cohort in cohorts:
        cohort_dir = _find_cohort_dir(dataset_dir, cohort)
        if cohort_dir is None:
            print(f"WARNING: Cohort directory not found for '{cohort}', skipping.")
            continue

        print(f"\n=== Cohort: {cohort} ({cohort_dir}) ===")
        trials = _discover_trials(cohort_dir, args.max_trials, args.sensor)
        if not trials:
            print(f"  No trials found for cohort {cohort}.")
            continue

        print(f"  Discovered {len(trials)} trial(s).")
        for subject, trial_label, raw_path, meta_path in trials:
            row = _convert_trial(subject, trial_label, raw_path, meta_path, output_dir)
            if row is not None:
                all_rows.append(row)
                total_converted += 1
            else:
                total_skipped += 1

    # --- Write summary CSV ---
    if all_rows:
        summary_df = pd.DataFrame(all_rows)
        summary_path = output_dir / "summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n=== Summary ===")
        print(f"  Converted: {total_converted}")
        print(f"  Skipped:   {total_skipped}")
        print(f"  Summary:   {summary_path}")
        print(f"  Output:    {output_dir}")
        print()
        print(summary_df.to_string(index=False))
    else:
        print(f"\nNo trials converted. Check --dataset-dir and --cohort.")
        sys.exit(1)


if __name__ == "__main__":
    main()
