#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

from src.phase2_axis_stability import _load_signal  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _raw_csv_path(dataset: str) -> Path:
    # "<mode>/Data 1" -> data/raw/<mode>/Data 1/Raw Data.csv
    mode, data_id = dataset.split("/", 1)
    return REPO_ROOT / "data" / "raw" / mode / data_id / "Raw Data.csv"


def _load_prob(prob_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(prob_csv)
    if "t_sec" not in df.columns or "p_event" not in df.columns:
        raise ValueError(f"Unexpected prob.csv columns: {list(df.columns)}")
    return df[["t_sec", "p_event"]].copy()


def _load_events(events_csv: Path) -> pd.DataFrame:
    if not events_csv.exists():
        return pd.DataFrame({"event_time_sec": []})
    df = pd.read_csv(events_csv)
    if "event_time_sec" not in df.columns:
        return pd.DataFrame({"event_time_sec": []})
    return df[["event_time_sec"]].copy()


def _slice_time(df: pd.DataFrame, t_col: str, start: float, end: float) -> pd.DataFrame:
    x = df[(df[t_col] >= float(start)) & (df[t_col] <= float(end))].copy()
    return x.reset_index(drop=True)


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SegmentRow:
    segment_id: str
    dataset: str
    speed: str
    start_sec: float
    end_sec: float


def _read_segments(path: Path) -> List[SegmentRow]:
    df = pd.read_csv(path)
    required = {"segment_id", "dataset", "speed", "start_sec", "end_sec"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"segments.csv missing columns: {sorted(missing)}")
    rows: List[SegmentRow] = []
    for _, r in df.iterrows():
        rows.append(
            SegmentRow(
                segment_id=str(r["segment_id"]),
                dataset=str(r["dataset"]),
                speed=str(r["speed"]),
                start_sec=float(r["start_sec"]),
                end_sec=float(r["end_sec"]),
            )
        )
    return rows


def _try_plot(packet_dir: Path, slice_df: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    if slice_df.empty:
        return
    fig, ax1 = plt.subplots(figsize=(10, 3))
    ax1.plot(slice_df["t_sec"], slice_df["magnitude"], label="magnitude", linewidth=1.0)
    ax1.set_xlabel("t (sec)")
    ax1.set_ylabel("acc magnitude")
    ax1.grid(True, alpha=0.2)
    if "p_event" in slice_df.columns and slice_df["p_event"].notna().any():
        ax2 = ax1.twinx()
        ax2.plot(slice_df["t_sec"], slice_df["p_event"], color="tab:red", label="p(t)", linewidth=1.0, alpha=0.8)
        ax2.set_ylabel("p(event)")
        ax2.set_ylim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(packet_dir / "plot.png", dpi=160)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build manual HS/TO labeling packets (slice CSVs + templates).")
    p.add_argument("--segments", required=True, help="Path to segments.csv (from phase3_hsto_build_sparse_gold_segments.py).")
    p.add_argument(
        "--out-dir",
        default="",
        help="Default: results/phase3/phase3_hsto_label_packets_<tag>/",
    )
    p.add_argument(
        "--prob-root",
        default="",
        help="Directory containing per_dataset/<dataset>/prob.csv (+ events.csv). Default: best derivative supergrid refined dir.",
    )
    p.add_argument(
        "--teacher-events-root",
        default="",
        help="Directory containing Phase2D teacher events per dataset (events.csv). Optional.",
    )
    p.add_argument(
        "--label-types",
        default="HS,TO",
        help='Comma-separated allowed labels in the template (e.g., "HS,TO").',
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    segments_path = Path(args.segments)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (REPO_ROOT / "results" / "phase3" / f"phase3_hsto_label_packets_{_now_tag()}")
    )
    _safe_mkdir(out_dir)

    default_prob_root = (
        REPO_ROOT
        / "results"
        / "phase3_overnight_supergrid_20260126_235955"
        / "refinement"
        / "refined"
        / "derivative_phase_magnitude__tol0.07__win0.3__l20.1__minsep0.40__smooth0.05__thrnan"
        / "per_dataset"
    )
    prob_root = Path(args.prob_root) if args.prob_root else default_prob_root
    teacher_root = Path(args.teacher_events_root) if args.teacher_events_root else None

    label_types = [x.strip() for x in str(args.label_types).split(",") if x.strip()]
    if not label_types:
        raise ValueError("--label-types must include at least one label (e.g. HS,TO)")

    rows = _read_segments(segments_path)

    index_rows: List[Dict[str, str]] = []

    for r in rows:
        raw_csv = _raw_csv_path(r.dataset)
        if not raw_csv.exists():
            raise FileNotFoundError(f"Raw CSV not found for dataset={r.dataset}: {raw_csv}")

        # load raw signals (time base from magnitude)
        t, mag = _load_signal(raw_csv, "magnitude")
        _, ax = _load_signal(raw_csv, "axis:x")
        _, ay = _load_signal(raw_csv, "axis:y")
        _, az = _load_signal(raw_csv, "axis:z")

        raw_df = pd.DataFrame(
            {
                "t_sec": t.astype(float),
                "magnitude": mag.astype(float),
                "ax": ax.astype(float),
                "ay": ay.astype(float),
                "az": az.astype(float),
            }
        )
        raw_slice = _slice_time(raw_df, "t_sec", r.start_sec, r.end_sec)

        # load p(t) + student peaks (optional)
        ds_key = r.dataset.replace("/", "__")
        prob_csv = prob_root / ds_key / "prob.csv"
        events_student_csv = prob_root / ds_key / "events.csv"

        prob_df: Optional[pd.DataFrame] = None
        if prob_csv.exists():
            prob_df = _slice_time(_load_prob(prob_csv), "t_sec", r.start_sec, r.end_sec)

        student_events_df = _slice_time(_load_events(events_student_csv), "event_time_sec", r.start_sec, r.end_sec)

        # optional teacher events (proxy events)
        teacher_events_df = pd.DataFrame({"event_time_sec": []})
        if teacher_root is not None and teacher_root.exists():
            te_csv = teacher_root / ds_key / "events.csv"
            teacher_events_df = _slice_time(_load_events(te_csv), "event_time_sec", r.start_sec, r.end_sec)

        # merge p(t) into raw by nearest time (optional)
        merged = raw_slice.copy()
        if prob_df is not None and not prob_df.empty and not merged.empty:
            merged = pd.merge_asof(
                merged.sort_values("t_sec"),
                prob_df.sort_values("t_sec"),
                on="t_sec",
                direction="nearest",
                tolerance=0.02,
            )
        else:
            merged["p_event"] = np.nan

        packet_dir = out_dir / "packets" / r.segment_id
        _safe_mkdir(packet_dir)

        # files: slice + student/teacher peaks + empty label template
        merged.to_csv(packet_dir / "slice.csv", index=False)
        student_events_df.to_csv(packet_dir / "student_peaks.csv", index=False)
        teacher_events_df.to_csv(packet_dir / "teacher_events.csv", index=False)

        label_template = pd.DataFrame(
            {
                "event_time_sec": [],
                "label": [],
                "notes": [],
            }
        )
        label_template.to_csv(packet_dir / "labels.csv", index=False)

        (packet_dir / "README.txt").write_text(
            "\n".join(
                [
                    f"segment_id: {r.segment_id}",
                    f"dataset: {r.dataset}",
                    f"speed: {r.speed}",
                    f"range_sec: [{r.start_sec}, {r.end_sec}]",
                    "",
                    "What to do:",
                    "- Open slice.csv (t_sec + IMU + p_event) and label HS/TO times into labels.csv.",
                    "- Allowed labels: " + ", ".join(label_types),
                    "- student_peaks.csv are the model-picked peaks (optional reference).",
                    "- teacher_events.csv are the Phase2 proxy events (optional reference).",
                ]
            ),
            encoding="utf-8",
        )

        _try_plot(packet_dir, merged)

        index_rows.append(
            {
                "segment_id": r.segment_id,
                "dataset": r.dataset,
                "speed": r.speed,
                "start_sec": str(r.start_sec),
                "end_sec": str(r.end_sec),
                "packet_dir": str(packet_dir),
            }
        )

    pd.DataFrame(index_rows).to_csv(out_dir / "index.csv", index=False)
    print(str(out_dir))


if __name__ == "__main__":
    main()
