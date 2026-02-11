#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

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

from src.phase2_axis_stability import _load_signal, _speed_from_dataset  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _scan_csvs() -> List[Path]:
    root = REPO_ROOT / "data" / "raw"
    if not root.exists():
        return []
    return sorted(root.glob("*/Data */Raw Data.csv"))


def _dataset_key(csv_path: Path) -> str:
    rel = csv_path.parent.relative_to(REPO_ROOT / "data" / "raw")
    return str(rel)


@dataclass(frozen=True)
class Segment:
    segment_id: str
    dataset: str
    speed: str
    start_sec: float
    end_sec: float


def _pick_default_window(t: np.ndarray, prefer_start: float = 20.0, prefer_end: float = 40.0) -> tuple[float, float]:
    t0 = float(t[0]) if len(t) else 0.0
    t1 = float(t[-1]) if len(t) else 0.0
    dur = max(0.0, t1 - t0)
    if dur >= prefer_end + 5.0:
        return float(prefer_start), float(prefer_end)
    if dur >= 25.0:
        mid = 0.5 * (t0 + t1)
        half = 10.0
        return float(max(t0 + 2.0, mid - half)), float(min(t1 - 2.0, mid + half))
    # very short (e.g. static_10_sec) -> skip by returning empty range
    return float("nan"), float("nan")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a sparse HS/TO gold subset segment list (no full labeling).")
    p.add_argument(
        "--out",
        default="",
        help="Output CSV path. Default: results/phase3/phase3_hsto_sparse_gold_<tag>/segments.csv",
    )
    p.add_argument(
        "--include-static",
        action="store_true",
        help="Include very short / static recordings (normally excluded).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_csv = (
        Path(args.out)
        if args.out
        else (REPO_ROOT / "results" / "phase3" / f"phase3_hsto_sparse_gold_{_now_tag()}" / "segments.csv")
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Segment] = []
    for csv_path in _scan_csvs():
        dataset = _dataset_key(csv_path)
        speed = _speed_from_dataset(dataset)
        if speed not in ("slow", "normal", "fast"):
            if not args.include_static:
                continue
        t, _ = _load_signal(csv_path, "magnitude")
        start_sec, end_sec = _pick_default_window(t)
        if not (np.isfinite(start_sec) and np.isfinite(end_sec) and end_sec > start_sec):
            continue
        seg_id = dataset.replace("/", "__").replace(" ", "")
        rows.append(
            Segment(
                segment_id=f"{seg_id}__{start_sec:.0f}_{end_sec:.0f}",
                dataset=dataset,
                speed=speed,
                start_sec=float(start_sec),
                end_sec=float(end_sec),
            )
        )

    if not rows:
        raise FileNotFoundError("No suitable datasets found under data/raw/*/Data */Raw Data.csv")

    df = pd.DataFrame([r.__dict__ for r in rows]).sort_values(["speed", "dataset"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(str(out_csv))


if __name__ == "__main__":
    main()
