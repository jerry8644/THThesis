#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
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


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class TrialMeta:
    subject: str
    pairing: str
    deg: str
    device: str
    trial_root: Path
    accel_csv: Path
    gyro_csv: Path
    walkway_contact_txt: Path


def _read_phone_accel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"seconds_elapsed", "x", "y", "z"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected accel columns in {path}: {list(df.columns)}")
    out = pd.DataFrame(
        {
            "Time (s)": df["seconds_elapsed"].astype(float),
            "Linear Acceleration x": df["x"].astype(float),
            "Linear Acceleration y": df["y"].astype(float),
            "Linear Acceleration z": df["z"].astype(float),
        }
    )
    out["Time (s)"] = out["Time (s)"] - float(out["Time (s)"].iloc[0])
    return out


def _read_phone_gyro(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"seconds_elapsed", "x", "y", "z"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected gyro columns in {path}: {list(df.columns)}")
    out = pd.DataFrame(
        {
            "Time (s)": df["seconds_elapsed"].astype(float),
            "Angular Velocity x": df["x"].astype(float),
            "Angular Velocity y": df["y"].astype(float),
            "Angular Velocity z": df["z"].astype(float),
        }
    )
    out["Time (s)"] = out["Time (s)"] - float(out["Time (s)"].iloc[0])
    return out


def _read_walkway_contact(path: Path) -> pd.DataFrame:
    # Header uses ';' and contains some metadata lines.
    # Data section starts at line with "Time (sec.);Left Foot Pressure;...;Left Foot Contact;Right Foot Contact;..."
    raw = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = None
    for i, line in enumerate(raw):
        if line.strip().startswith("Time (sec.)"):
            start = i
            break
    if start is None:
        raise ValueError(f"Could not find data header in walkway contact file: {path}")

    # Read from start onward with pandas (semicolon separated). Strip BOM if present.
    csv_text = "\n".join(raw[start:])
    csv_text = csv_text.lstrip("\ufeff")
    from io import StringIO

    df = pd.read_csv(StringIO(csv_text), sep=";")
    # Normalize expected columns.
    if "Time (sec.)" not in df.columns:
        raise ValueError(f"Missing Time (sec.) in walkway contact: {path} cols={list(df.columns)}")
    if "Left Foot Contact" not in df.columns or "Right Foot Contact" not in df.columns:
        raise ValueError(f"Missing contact cols in walkway contact: {path} cols={list(df.columns)}")
    out = pd.DataFrame(
        {
            "Time (s)": df["Time (sec.)"].astype(float),
            "walkway_left_contact": df["Left Foot Contact"].astype(float),
            "walkway_right_contact": df["Right Foot Contact"].astype(float),
        }
    )
    out["Time (s)"] = out["Time (s)"] - float(out["Time (s)"].iloc[0])
    return out


def _edges_to_events(t: np.ndarray, contact: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert binary contact to HS/TO times via edges:
    - HS: 0 -> 1
    - TO: 1 -> 0
    """
    c = (contact > 0.5).astype(int)
    dc = np.diff(c, prepend=c[:1])
    hs = t[dc == 1]
    to = t[dc == -1]
    return hs.astype(float), to.astype(float)


def _scan_trials(root: Path) -> List[TrialMeta]:
    # Expected structure (sample):
    # SAMPLERAWDATA/DATA/DATA/Subject05/<pairing>/Deg_0/<device>/{Accelerometer.csv,Gyroscope.csv}
    # plus Walkway/*.txt
    trials: List[TrialMeta] = []
    for subj in sorted(root.glob("Subject*/")):
        if not subj.is_dir():
            continue
        subject = subj.name
        for pairing in sorted([p for p in subj.iterdir() if p.is_dir()]):
            for deg in sorted([d for d in pairing.iterdir() if d.is_dir() and d.name.startswith("Deg_")]):
                walkway_dir = deg / "Walkway"
                contact_txts = sorted(walkway_dir.glob("*Contact*.txt"))
                if not contact_txts:
                    continue
                contact_txt = contact_txts[0]
                for device_dir in sorted([d for d in deg.iterdir() if d.is_dir() and d.name not in ("Walkway",) and not d.name.startswith("IMU_")]):
                    accel = device_dir / "Accelerometer.csv"
                    gyro = device_dir / "Gyroscope.csv"
                    if not (accel.exists() and gyro.exists()):
                        continue
                    trials.append(
                        TrialMeta(
                            subject=subject,
                            pairing=pairing.name,
                            deg=deg.name,
                            device=device_dir.name,
                            trial_root=device_dir,
                            accel_csv=accel,
                            gyro_csv=gyro,
                            walkway_contact_txt=contact_txt,
                        )
                    )
    return trials


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parse FDA sample (synchronized smartphone IMU + walkway contact) into standardized CSV + HS/TO events.")
    p.add_argument(
        "--input-root",
        default="data/routeA/fda_wearables_gait_sample/SAMPLERAWDATA/DATA/DATA",
        help="Root containing Subject*/... folders (default points to SAMPLERAWDATA sample).",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="Default: results/phase3/routeA/routeA_fda_sample_parse_<tag>/",
    )
    p.add_argument(
        "--merge-tol-sec",
        type=float,
        default=0.02,
        help="Merge tolerance when aligning walkway contact to phone timeline (sec).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    in_root = Path(args.input_root)
    if not in_root.exists():
        raise FileNotFoundError(str(in_root))
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / f"routeA_fda_sample_parse_{_now_tag()}")
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = _scan_trials(in_root)
    if not trials:
        raise FileNotFoundError(f"No trials found under {in_root}")

    index_rows: List[Dict[str, str]] = []

    for tr in trials:
        phone_acc = _read_phone_accel(tr.accel_csv)
        phone_gyro = _read_phone_gyro(tr.gyro_csv)
        walkway = _read_walkway_contact(tr.walkway_contact_txt)

        # merge acc + gyro on Time (s)
        merged = pd.merge_asof(
            phone_acc.sort_values("Time (s)"),
            phone_gyro.sort_values("Time (s)"),
            on="Time (s)",
            direction="nearest",
            tolerance=0.02,
        )

        # merge walkway contact (nearest)
        merged = pd.merge_asof(
            merged.sort_values("Time (s)"),
            walkway.sort_values("Time (s)"),
            on="Time (s)",
            direction="nearest",
            tolerance=float(args.merge_tol_sec),
        )

        # derive HS/TO from walkway contact for each foot
        t = merged["Time (s)"].to_numpy(dtype=float)
        lc = merged["walkway_left_contact"].fillna(0.0).to_numpy(dtype=float)
        rc = merged["walkway_right_contact"].fillna(0.0).to_numpy(dtype=float)
        hs_l, to_l = _edges_to_events(t, lc)
        hs_r, to_r = _edges_to_events(t, rc)

        trial_id = f"{tr.subject}__{tr.pairing}__{tr.deg}__{tr.device}"
        trial_dir = out_dir / "trials" / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)

        merged.to_csv(trial_dir / "Raw Data.csv", index=False)
        pd.DataFrame({"event_time_sec": hs_l}).to_csv(trial_dir / "hs_left.csv", index=False)
        pd.DataFrame({"event_time_sec": to_l}).to_csv(trial_dir / "to_left.csv", index=False)
        pd.DataFrame({"event_time_sec": hs_r}).to_csv(trial_dir / "hs_right.csv", index=False)
        pd.DataFrame({"event_time_sec": to_r}).to_csv(trial_dir / "to_right.csv", index=False)

        index_rows.append(
            {
                "trial_id": trial_id,
                "subject": tr.subject,
                "pairing": tr.pairing,
                "deg": tr.deg,
                "device": tr.device,
                "raw_csv": str(trial_dir / "Raw Data.csv"),
                "walkway_contact_txt": str(tr.walkway_contact_txt),
                "hs_left": str(trial_dir / "hs_left.csv"),
                "to_left": str(trial_dir / "to_left.csv"),
                "hs_right": str(trial_dir / "hs_right.csv"),
                "to_right": str(trial_dir / "to_right.csv"),
            }
        )

    pd.DataFrame(index_rows).to_csv(out_dir / "index.csv", index=False)
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# RouteA FDA sample parse",
                "",
                f"- input_root: `{in_root}`",
                f"- trials: `{len(index_rows)}`",
                "- Each trial folder contains a standardized `Raw Data.csv` and walkway-derived HS/TO event times.",
                "",
                "Next:",
                "- Use these HS/TO times as *reference* events for timing-alignment evaluation of our Phase3 p(t)/peaks.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(str(out_dir))


if __name__ == "__main__":
    main()
