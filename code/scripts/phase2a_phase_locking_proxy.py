#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.phase2_axis_stability import _find_extrema_indices, _load_signal, _sampling_rate  # noqa: E402


def _discover_datasets(root: Path) -> List[str]:
    datasets: List[str] = []
    for speed_dir in sorted(root.iterdir()):
        if not speed_dir.is_dir():
            continue
        name_lower = speed_dir.name.lower()
        if "static" in name_lower:
            continue
        for sub in sorted(speed_dir.iterdir()):
            csv_path = sub / "Raw Data.csv"
            if csv_path.exists():
                datasets.append(f"{speed_dir.name}/{sub.name}")
    return datasets


def _speed_from_dataset(dataset: str) -> str:
    lower = dataset.lower()
    if "slow" in lower:
        return "slow"
    if "normal" in lower:
        return "normal"
    if "fast" in lower:
        return "fast"
    return "unknown"


def _resample(segment: np.ndarray, target_len: int) -> np.ndarray:
    if len(segment) == target_len:
        return segment
    x = np.linspace(0.0, 1.0, len(segment))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x, segment)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b):
        return float("nan")
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def _stable_seed(*parts: str) -> int:
    h = hashlib.md5("||".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="little", signed=False)


def _shuffle_signal(sig: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sig))
    return sig[idx]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2-A phase-locking proxy: use anchor peaks to align target templates."
    )
    parser.add_argument(
        "--anchor",
        default="axis:z",
        choices=["axis:z", "axis:x", "magnitude"],
        help="Signal used to detect peaks (timing anchor).",
    )
    parser.add_argument(
        "--target",
        default="axis:x",
        choices=["axis:z", "axis:x", "magnitude"],
        help="Signal to template-align around anchor peaks.",
    )
    parser.add_argument(
        "--min-sep",
        nargs="+",
        type=float,
        default=[0.4, 0.5],
        help="Min separation values (seconds).",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=0.5,
        help="Template half-window size (+/- seconds).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/phase2/phase2A_phase_locking",
        help="Output directory.",
    )
    parser.add_argument(
        "--include-shuffled-anchor",
        action="store_true",
        help="Also run a negative control where the anchor signal is time-shuffled before peak finding.",
    )
    parser.add_argument(
        "--include-shuffled-target",
        action="store_true",
        help="Also run a negative control where the target signal is time-shuffled before template extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_root = Path(str(args.output_dir))
    output_root.mkdir(parents=True, exist_ok=True)
    templates_root = output_root / "templates"
    templates_root.mkdir(parents=True, exist_ok=True)

    datasets = _discover_datasets(Path("data/raw"))
    min_seps = [float(v) for v in args.min_sep]
    window_sec = float(args.window_sec)
    template_len = 201

    detail_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    ipi_rows: List[Dict[str, object]] = []

    for min_sep in min_seps:
        conditions = ["real"]
        if bool(args.include_shuffled_anchor):
            conditions.append("shuffled_anchor")
        if bool(args.include_shuffled_target):
            conditions.append("shuffled_target")
        if bool(args.include_shuffled_anchor) and bool(args.include_shuffled_target):
            conditions.append("shuffled_both")

        for condition in conditions:
            templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": []}
            peak_counts: Dict[str, int] = {"slow": 0, "normal": 0, "fast": 0}
            ipis_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}

            for dataset in datasets:
                speed = _speed_from_dataset(dataset)
                if speed not in templates_by_speed:
                    continue
                data_path = Path("data/raw") / dataset
                csv_path = data_path / "Raw Data.csv"

                t, sig_anchor = _load_signal(csv_path, args.anchor)
                _, sig_target = _load_signal(csv_path, args.target)
                fs = _sampling_rate(t)
                half_len = int(round(window_sec * fs))
                if half_len < 2:
                    continue

                if condition in {"shuffled_anchor", "shuffled_both"}:
                    seed = _stable_seed(
                        "anchor",
                        dataset,
                        args.anchor,
                        args.target,
                        f"{min_sep:.6f}",
                        f"{window_sec:.6f}",
                    )
                    sig_anchor = _shuffle_signal(sig_anchor, seed=seed)
                if condition in {"shuffled_target", "shuffled_both"}:
                    seed = _stable_seed(
                        "target",
                        dataset,
                        args.anchor,
                        args.target,
                        f"{min_sep:.6f}",
                        f"{window_sec:.6f}",
                    )
                    sig_target = _shuffle_signal(sig_target, seed=seed)

                peaks = _find_extrema_indices(
                    sig_anchor, fs=fs, polarity="both", min_separation_sec=min_sep
                )
                peak_counts[speed] += int(len(peaks))
                if len(peaks) >= 2:
                    diffs = np.diff(np.asarray(peaks, dtype=float)) / float(fs)
                    for v in diffs:
                        ipis_by_speed[speed].append(float(v))
                for idx in peaks:
                    start = idx - half_len
                    end = idx + half_len + 1
                    if start < 0 or end > len(sig_target):
                        continue
                    segment = sig_target[start:end]
                    segment = segment - float(np.mean(segment))
                    templates_by_speed[speed].append(_resample(segment, template_len))

            # compute per-speed mean templates
            mean_templates: Dict[str, np.ndarray] = {}
            for speed, segments in templates_by_speed.items():
                if not segments:
                    continue
                arr = np.vstack(segments)
                mean_templates[speed] = np.mean(arr, axis=0)

            # write templates
            time_axis = np.linspace(-window_sec, window_sec, template_len)
            for speed, tmpl in mean_templates.items():
                out_dir = templates_root / condition / f"sep{min_sep:.2f}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / (
                    f"template_{args.anchor.replace(':','_')}_to_{args.target.replace(':','_')}_{speed}.csv"
                )
                with out_path.open("w", encoding="utf-8") as f:
                    f.write("time_sec,mean\n")
                    for i in range(template_len):
                        f.write(f"{time_axis[i]:.6f},{tmpl[i]:.6f}\n")

            # compute correlations across speeds
            pairs: List[Tuple[str, str]] = [("slow", "normal"), ("slow", "fast"), ("normal", "fast")]
            corrs: Dict[str, float] = {}
            peak_times: Dict[str, float] = {}
            template_rms: Dict[str, float] = {}
            for speed, tmpl in mean_templates.items():
                idx = int(np.argmax(np.abs(tmpl)))
                peak_times[speed] = float(time_axis[idx])
                template_rms[speed] = float(np.sqrt(float(np.mean(tmpl**2))))

            for a, b in pairs:
                if a in mean_templates and b in mean_templates:
                    corrs[f"{a}-{b}"] = _corr(mean_templates[a], mean_templates[b])
                else:
                    corrs[f"{a}-{b}"] = float("nan")

            peak_time_vals = [v for v in peak_times.values() if not np.isnan(v)]
            peak_time_std = float(np.std(peak_time_vals)) if len(peak_time_vals) >= 2 else float("nan")
            corr_vals = [v for v in corrs.values() if not np.isnan(v)]
            corr_mean = float(np.mean(corr_vals)) if corr_vals else float("nan")
            rms_vals = [v for v in template_rms.values() if not np.isnan(v)]
            rms_mean = float(np.mean(rms_vals)) if rms_vals else float("nan")

            for speed in ["slow", "normal", "fast"]:
                ipis = [v for v in ipis_by_speed.get(speed, []) if not np.isnan(v)]
                if len(ipis) >= 2:
                    ipi_mean = float(np.mean(ipis))
                    ipi_std = float(np.std(ipis))
                    ipi_cv = float(ipi_std / ipi_mean) if ipi_mean != 0 else float("nan")
                    ipi_median = float(np.median(ipis))
                elif len(ipis) == 1:
                    ipi_mean = float(ipis[0])
                    ipi_std = float("nan")
                    ipi_cv = float("nan")
                    ipi_median = float(ipis[0])
                else:
                    ipi_mean = float("nan")
                    ipi_std = float("nan")
                    ipi_cv = float("nan")
                    ipi_median = float("nan")
                ipi_rows.append(
                    {
                        "min_sep_sec": min_sep,
                        "condition": condition,
                        "speed": speed,
                        "ipi_count": len(ipis),
                        "ipi_mean_sec": ipi_mean,
                        "ipi_std_sec": ipi_std,
                        "ipi_cv": ipi_cv,
                        "ipi_median_sec": ipi_median,
                    }
                )

            summary_rows.append(
                {
                    "min_sep_sec": min_sep,
                    "condition": condition,
                    "corr_mean": corr_mean,
                    "corr_slow_normal": corrs.get("slow-normal", float("nan")),
                    "corr_slow_fast": corrs.get("slow-fast", float("nan")),
                    "corr_normal_fast": corrs.get("normal-fast", float("nan")),
                    "peak_time_std_sec": peak_time_std,
                    "peak_time_slow_sec": peak_times.get("slow", float("nan")),
                    "peak_time_normal_sec": peak_times.get("normal", float("nan")),
                    "peak_time_fast_sec": peak_times.get("fast", float("nan")),
                    "template_rms_mean": rms_mean,
                    "template_rms_slow": template_rms.get("slow", float("nan")),
                    "template_rms_normal": template_rms.get("normal", float("nan")),
                    "template_rms_fast": template_rms.get("fast", float("nan")),
                    "peaks_slow": peak_counts.get("slow", 0),
                    "peaks_normal": peak_counts.get("normal", 0),
                    "peaks_fast": peak_counts.get("fast", 0),
                }
            )

            detail_rows.append(
                {
                    "min_sep_sec": min_sep,
                    "condition": condition,
                    "peak_counts": peak_counts,
                    "correlations": corrs,
                    "peak_times_sec": peak_times,
                    "template_rms": template_rms,
                }
            )

    (output_root / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    (output_root / "detail.json").write_text(
        json.dumps(detail_rows, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    (output_root / "ipi_summary.json").write_text(
        json.dumps(ipi_rows, ensure_ascii=True, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Phase2A Phase-Locking Proxy ({args.anchor} timing -> {args.target} template)",
        "",
        f"Settings: min_sep = {', '.join(f'{v:.2f}' for v in min_seps)}; window = +/-{window_sec:.2f}s; anchor peaks align target templates.",
        "",
        "| min_sep | condition | corr_mean | slow-normal | slow-fast | normal-fast | peak_time_std | peak_time_slow | peak_time_normal | peak_time_fast | template_rms_mean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        lines.append(
            "| {min_sep_sec:.2f} | {condition} | {corr_mean:.3f} | {corr_slow_normal:.3f} | {corr_slow_fast:.3f} | {corr_normal_fast:.3f} | {peak_time_std_sec:.3f} | {peak_time_slow_sec:.3f} | {peak_time_normal_sec:.3f} | {peak_time_fast_sec:.3f} | {template_rms_mean:.6f} |".format(
                **row
            )
        )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ipi_lines = [
        f"# Phase2A IPI Sanity Check ({args.anchor} peak timing)",
        "",
        "Inter-peak interval (IPI) is computed from successive anchor peak indices; expected: slow > normal > fast (longer step time at slower speeds).",
        "",
        "| min_sep | condition | speed | ipi_count | ipi_mean_sec | ipi_median_sec | ipi_std_sec | ipi_cv |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in ipi_rows:
        ipi_lines.append(
            "| {min_sep_sec:.2f} | {condition} | {speed} | {ipi_count} | {ipi_mean_sec:.6f} | {ipi_median_sec:.6f} | {ipi_std_sec:.6f} | {ipi_cv:.6f} |".format(
                **row
            )
        )
    (output_root / "ipi_summary.md").write_text("\n".join(ipi_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
