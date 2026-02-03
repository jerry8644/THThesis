#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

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


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _interp_to_len(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == 0:
        return np.array([], dtype=float)
    if len(x) == n:
        return x.astype(float)
    xp = np.linspace(0.0, 1.0, len(x))
    x_new = np.linspace(0.0, 1.0, int(n))
    return np.interp(x_new, xp, x.astype(float)).astype(float)


def _placement_from_dataset_key(dataset_key: str) -> str:
    if dataset_key.startswith("iphone_walk_left_pocket_"):
        return "left_pocket"
    if dataset_key.startswith("iphone_walk_handheld_"):
        return "handheld"
    if dataset_key.startswith("iphone_walk_bag_"):
        return "bag"
    if dataset_key.startswith("iphone_walk_"):
        return "right_pocket"
    return "unknown"


def _read_events(events_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(events_csv)
    if "event_time_sec" not in df.columns:
        raise ValueError(f"Missing event_time_sec column in {events_csv}")
    return df


def _read_probs(prob_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(prob_csv)
    if "p_event" not in df.columns or "t_sec" not in df.columns:
        raise ValueError(f"Missing t_sec/p_event columns in {prob_csv}")
    return df


def _dataset_key_from_folder_name(folder_name: str) -> str:
    # per_dataset folders are like: iphone_walk_normal_60_sec__Data 1
    return folder_name.replace("__", "/")


def _segment_around_time(
    t: np.ndarray,
    sig: np.ndarray,
    fs: float,
    center_sec: float,
    window_sec: float,
) -> np.ndarray:
    half = int(round(float(window_sec) * float(fs)))
    if half < 2:
        return np.array([], dtype=float)
    idx = int(np.argmin(np.abs(t - float(center_sec))))
    start = idx - half
    end = idx + half + 1
    if start < 0 or end > len(sig):
        return np.array([], dtype=float)
    s = sig[start:end].astype(float)
    s = s - float(np.mean(s))
    return s


def _summary_stats(x: np.ndarray) -> Dict[str, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": float("nan"), "p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
    return {
        "mean": float(np.mean(x)),
        "p05": float(np.quantile(x, 0.05)),
        "p50": float(np.quantile(x, 0.50)),
        "p95": float(np.quantile(x, 0.95)),
    }


@dataclass(frozen=True)
class RunConfig:
    refined_run: Path
    signal: str
    template_window_sec: float
    template_len: int
    reference_placement: str


def _collect_step_rows(
    cfg: RunConfig,
    *,
    reference_templates_by_speed: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    per_dataset = cfg.refined_run / "per_dataset"
    if not per_dataset.exists():
        raise FileNotFoundError(f"Missing per_dataset in {cfg.refined_run}")

    rows: List[Dict[str, Any]] = []
    for ds_dir in sorted(per_dataset.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset_key = _dataset_key_from_folder_name(ds_dir.name)
        placement = _placement_from_dataset_key(dataset_key)
        speed = _speed_from_dataset(dataset_key)
        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        if not csv_path.exists():
            continue

        t, sig = _load_signal(csv_path, cfg.signal)
        fs = _sampling_rate(t)

        events_csv = ds_dir / "events.csv"
        prob_csv = ds_dir / "prob.csv"
        if not events_csv.exists() or not prob_csv.exists():
            continue

        ev = _read_events(events_csv)
        pr = _read_probs(prob_csv)

        # p_event at picked events (by index in prob.csv)
        p_by_idx = pr["p_event"].to_numpy().astype(float)
        for _, r in ev.iterrows():
            event_idx = int(r["event_index"])
            event_time = float(r["event_time_sec"])
            p_peak = float(p_by_idx[event_idx]) if 0 <= event_idx < len(p_by_idx) else float("nan")

            seg = _segment_around_time(
                t,
                sig,
                fs=fs,
                center_sec=event_time,
                window_sec=cfg.template_window_sec,
            )
            if len(seg) == 0:
                continue
            seg_i = _interp_to_len(seg, cfg.template_len)
            ref_t = reference_templates_by_speed.get(speed)
            if ref_t is None:
                ref_t = reference_templates_by_speed.get("unknown")
            c = _corr(seg_i, ref_t) if ref_t is not None else float("nan")

            rows.append(
                {
                    "dataset": dataset_key,
                    "placement": placement,
                    "speed": speed,
                    "event_time_sec": event_time,
                    "p_peak": p_peak,
                    "corr_to_ref_template": c,
                }
            )
    return rows


def _build_reference_template(cfg: RunConfig) -> Tuple[np.ndarray, Dict[str, Any]]:
    per_dataset = cfg.refined_run / "per_dataset"
    segs_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": [], "unknown": []}
    used = {"slow": 0, "normal": 0, "fast": 0, "unknown": 0}
    skipped = 0
    for ds_dir in sorted(per_dataset.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset_key = _dataset_key_from_folder_name(ds_dir.name)
        if _placement_from_dataset_key(dataset_key) != cfg.reference_placement:
            continue
        speed = _speed_from_dataset(dataset_key)
        csv_path = REPO_ROOT / "data" / "raw" / dataset_key / "Raw Data.csv"
        if not csv_path.exists():
            continue
        events_csv = ds_dir / "events.csv"
        if not events_csv.exists():
            continue
        ev = _read_events(events_csv)
        t, sig = _load_signal(csv_path, cfg.signal)
        fs = _sampling_rate(t)
        for _, r in ev.iterrows():
            seg = _segment_around_time(
                t,
                sig,
                fs=fs,
                center_sec=float(r["event_time_sec"]),
                window_sec=cfg.template_window_sec,
            )
            if len(seg) == 0:
                skipped += 1
                continue
            segs_by_speed.setdefault(speed, []).append(_interp_to_len(seg, cfg.template_len))
            used[speed] = int(used.get(speed, 0)) + 1
    if not any(segs_by_speed.values()):
        raise FileNotFoundError(f"No usable reference segments for placement={cfg.reference_placement} in {cfg.refined_run}")
    templates: Dict[str, np.ndarray] = {}
    for sp, segs in segs_by_speed.items():
        if not segs:
            continue
        templates[sp] = np.mean(np.vstack(segs), axis=0).astype(float)
    meta = {
        "reference_placement": cfg.reference_placement,
        "segments_used_by_speed": used,
        "segments_skipped": skipped,
        "templates_built_for_speeds": sorted(list(templates.keys())),
    }
    return templates, meta


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build a per-step feature report for placement switch monitoring: "
            "corr_to_ref_template and p_peak distributions across placements."
        )
    )
    p.add_argument("--refined-run", required=True, help="One refined run directory (contains per_dataset/*/prob.csv + events.csv).")
    p.add_argument("--signal", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--template-window-sec", type=float, default=0.30)
    p.add_argument("--template-len", type=int, default=201)
    p.add_argument("--reference-placement", default="right_pocket", choices=["right_pocket", "left_pocket", "handheld", "bag"])
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_switch_feature_report_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = RunConfig(
        refined_run=Path(args.refined_run).expanduser().resolve(),
        signal=str(args.signal),
        template_window_sec=float(args.template_window_sec),
        template_len=int(args.template_len),
        reference_placement=str(args.reference_placement),
    )

    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_switch_feature_report_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    ref_templates_by_speed, ref_meta = _build_reference_template(cfg)
    step_rows = _collect_step_rows(cfg, reference_templates_by_speed=ref_templates_by_speed)
    if not step_rows:
        raise FileNotFoundError(f"No step rows collected from {cfg.refined_run}")

    df = pd.DataFrame(step_rows)
    df.to_csv(out_root / "per_step_features.csv", index=False)
    for sp, tmpl in ref_templates_by_speed.items():
        np.save(out_root / f"reference_template_{sp}.npy", tmpl)
    (out_root / "reference_template_meta.json").write_text(json.dumps(ref_meta, indent=2) + "\n", encoding="utf-8")

    group_cols = ["placement", "speed"]
    agg_rows: List[Dict[str, Any]] = []
    for (placement, speed), g in df.groupby(group_cols):
        corr_stats = _summary_stats(g["corr_to_ref_template"].to_numpy().astype(float))
        p_stats = _summary_stats(g["p_peak"].to_numpy().astype(float))
        agg_rows.append(
            {
                "placement": placement,
                "speed": speed,
                "n_events": int(len(g)),
                "corr_mean": corr_stats["mean"],
                "corr_p05": corr_stats["p05"],
                "corr_p50": corr_stats["p50"],
                "corr_p95": corr_stats["p95"],
                "p_peak_mean": p_stats["mean"],
                "p_peak_p05": p_stats["p05"],
                "p_peak_p50": p_stats["p50"],
                "p_peak_p95": p_stats["p95"],
            }
        )
    agg = pd.DataFrame(agg_rows).sort_values(["placement", "speed"])
    agg.to_csv(out_root / "summary_by_placement_speed.csv", index=False)

    summary_lines: List[str] = []
    summary_lines.append("# Phase3 switch-feature report")
    summary_lines.append("")
    summary_lines.append("This report is for *monitoring/safety* when we later handle mid-run placement switches.")
    summary_lines.append("")
    summary_lines.append(f"- refined_run: `{cfg.refined_run}`")
    summary_lines.append(f"- signal: `{cfg.signal}`")
    summary_lines.append(f"- template_window_sec: `{cfg.template_window_sec}`")
    summary_lines.append(f"- reference_placement: `{cfg.reference_placement}`")
    summary_lines.append(f"- reference_segments_used_by_speed: `{ref_meta['segments_used_by_speed']}`")
    summary_lines.append("")
    summary_lines.append("## What the numbers mean (human)")
    summary_lines.append("- `corr_to_ref_template`: each step’s waveform (around the predicted event) compared to a *reference step template*.")
    summary_lines.append("  - We use a **speed-specific** reference template (slow/normal/fast) to avoid penalizing normal speed changes.")
    summary_lines.append("  - close to `1.0` means “this step looks like the reference placement’s step shape”.")
    summary_lines.append("  - lower means “shape drift” (could be placement switch / bag motion / collisions / noise).")
    summary_lines.append("- `p_peak`: model confidence at the picked event peak.")
    summary_lines.append("  - if this drops sharply, the student is less sure about its own events (risk).")
    summary_lines.append("")
    summary_lines.append("## Summary by placement + speed")
    summary_lines.append(f"- `summary_by_placement_speed.csv`: `{out_root / 'summary_by_placement_speed.csv'}`")
    summary_lines.append("")
    summary_lines.append("## Raw step features")
    summary_lines.append(f"- `per_step_features.csv`: `{out_root / 'per_step_features.csv'}`")
    summary_lines.append("")
    summary_lines.append("## Reference template")
    summary_lines.append(f"- `reference_template_<speed>.npy`: `{out_root}`")
    summary_lines.append("")

    (out_root / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
