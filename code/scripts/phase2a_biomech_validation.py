import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch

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


SPEED_ORDER = {"slow": 1, "normal": 2, "fast": 3}


def _discover_datasets(root: Path) -> List[str]:
    datasets: List[str] = []
    for speed_dir in sorted(root.iterdir()):
        if not speed_dir.is_dir():
            continue
        if "static" in speed_dir.name.lower():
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


def _dominant_frequency(
    signal: np.ndarray,
    fs: float,
    band: Tuple[float, float],
) -> Tuple[float, float, float]:
    if len(signal) < 8:
        return np.nan, np.nan, np.nan
    signal = signal - float(np.mean(signal))
    nperseg = min(2048, max(256, len(signal) // 4))
    freqs, pxx = welch(signal, fs=fs, nperseg=nperseg)
    if len(freqs) == 0:
        return np.nan, np.nan, np.nan
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(band_mask):
        return np.nan, np.nan, np.nan
    band_freqs = freqs[band_mask]
    band_pxx = pxx[band_mask]
    dom_idx = int(np.argmax(band_pxx))
    dom_freq = float(band_freqs[dom_idx])
    band_power = float(np.trapezoid(band_pxx, band_freqs))
    total_power = float(np.trapezoid(pxx, freqs)) if len(freqs) > 1 else np.nan
    band_ratio = band_power / total_power if total_power and total_power > 0 else np.nan
    return dom_freq, band_power, band_ratio


def _alignment_error(event_rate: float, dom_freq: float) -> float:
    if not np.isfinite(event_rate) or not np.isfinite(dom_freq) or dom_freq <= 0:
        return np.nan
    diff1 = abs(event_rate - dom_freq) / dom_freq
    diff2 = abs(event_rate - 2.0 * dom_freq) / (2.0 * dom_freq)
    return float(min(diff1, diff2))


def _spearman_like(xs: List[int], ys: List[float]) -> float:
    if len(xs) < 2:
        return np.nan
    xs_arr = np.array(xs, dtype=float)
    ys_arr = np.array(ys, dtype=float)
    if np.all(~np.isfinite(ys_arr)):
        return np.nan
    ys_arr = np.where(np.isfinite(ys_arr), ys_arr, np.nan)
    mask = np.isfinite(ys_arr)
    if np.sum(mask) < 2:
        return np.nan
    xs_arr = xs_arr[mask]
    ys_arr = ys_arr[mask]
    xs_rank = np.argsort(np.argsort(xs_arr))
    ys_rank = np.argsort(np.argsort(ys_arr))
    xs_rank = xs_rank.astype(float)
    ys_rank = ys_rank.astype(float)
    xs_rank -= np.mean(xs_rank)
    ys_rank -= np.mean(ys_rank)
    denom = float(np.sqrt(np.sum(xs_rank ** 2) * np.sum(ys_rank ** 2)))
    if denom <= 0:
        return np.nan
    return float(np.sum(xs_rank * ys_rank) / denom)

def _bandpass_filter(signal: np.ndarray, fs: float, band: Tuple[float, float]) -> np.ndarray | None:
    nyq = 0.5 * fs
    low = band[0] / nyq
    high = band[1] / nyq
    if low <= 0 or high >= 1 or low >= high:
        return None
    b, a = butter(4, [low, high], btype="band")
    return filtfilt(b, a, signal)


def _find_peaks_by_polarity(signal: np.ndarray, min_sep_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    peaks_pos, _ = find_peaks(signal, distance=min_sep_samples)
    peaks_neg, _ = find_peaks(-signal, distance=min_sep_samples)
    return peaks_pos, peaks_neg


def _resample_segment(segment: np.ndarray, target_len: int) -> np.ndarray:
    if len(segment) == target_len:
        return segment
    x = np.linspace(0.0, 1.0, len(segment))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x, segment)


def _match_peaks(t_ref: np.ndarray, t_target: np.ndarray, tol_sec: float) -> Tuple[float, float]:
    if len(t_ref) == 0 or len(t_target) == 0:
        return np.nan, np.nan
    diffs: List[float] = []
    matched = 0
    for t_val in t_ref:
        idx = int(np.searchsorted(t_target, t_val))
        candidates: List[float] = []
        if idx < len(t_target):
            candidates.append(float(t_target[idx]))
        if idx > 0:
            candidates.append(float(t_target[idx - 1]))
        if not candidates:
            continue
        nearest = min(candidates, key=lambda v: abs(v - t_val))
        diff = abs(nearest - t_val)
        diffs.append(diff)
        if diff <= tol_sec:
            matched += 1
    median_diff = float(np.median(diffs)) if diffs else np.nan
    match_ratio = float(matched / len(t_ref)) if len(t_ref) else np.nan
    return median_diff, match_ratio


def run_validation(output_dir: Path, min_sep_values: List[float]) -> Dict[str, object]:
    datasets = _discover_datasets(Path("data/raw"))
    representations = ["magnitude", "axis:x", "axis:y", "axis:z"]
    gait_band = (0.5, 3.0)

    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        data_path = Path("data/raw") / dataset
        csv_path = data_path / "Raw Data.csv"
        speed = _speed_from_dataset(dataset)
        for rep in representations:
            t, signal = _load_signal(csv_path, rep)
            fs = _sampling_rate(t)
            dom_freq, band_power, band_ratio = _dominant_frequency(signal, fs, gait_band)

            for min_sep in min_sep_values:
                peaks = _find_extrema_indices(
                    signal,
                    fs=fs,
                    polarity="both",
                    min_separation_sec=min_sep,
                )
                t_peaks = t[peaks] if len(peaks) else np.array([])
                if len(t_peaks) < 2:
                    mean_dt = np.nan
                    event_rate = np.nan
                else:
                    dt = np.diff(t_peaks)
                    mean_dt = float(np.mean(dt)) if len(dt) else np.nan
                    event_rate = 1.0 / mean_dt if mean_dt and mean_dt > 0 else np.nan
                align_err = _alignment_error(event_rate, dom_freq)

                rows.append(
                    {
                        "dataset": dataset,
                        "speed": speed,
                        "representation": rep,
                        "min_sep_sec": min_sep,
                        "dom_freq_hz": dom_freq,
                        "band_power": band_power,
                        "band_ratio": band_ratio,
                        "event_rate_hz": event_rate,
                        "mean_dt_sec": mean_dt,
                        "alignment_error": align_err,
                    }
                )

    summary: Dict[str, object] = {"representations": {}}
    for rep in representations:
        rep_rows = [r for r in rows if r["representation"] == rep]
        rep_summary: Dict[str, object] = {}
        band_ratios_all = [r["band_ratio"] for r in rep_rows if np.isfinite(r["band_ratio"])]
        rep_summary["band_ratio_median"] = float(np.median(band_ratios_all)) if band_ratios_all else np.nan
        for speed in ["slow", "normal", "fast"]:
            speed_rows = [r for r in rep_rows if r["speed"] == speed]
            doms = [r["dom_freq_hz"] for r in speed_rows if np.isfinite(r["dom_freq_hz"])]
            rep_summary[f"dom_freq_{speed}_hz"] = float(np.median(doms)) if doms else np.nan
            ratios = [r["band_ratio"] for r in speed_rows if np.isfinite(r["band_ratio"])]
            rep_summary[f"band_ratio_{speed}"] = float(np.median(ratios)) if ratios else np.nan

        align_by_sep: Dict[str, float] = {}
        for min_sep in min_sep_values:
            sep_rows = [r for r in rep_rows if r["min_sep_sec"] == min_sep]
            errs = [r["alignment_error"] for r in sep_rows if np.isfinite(r["alignment_error"])]
            align_by_sep[f"{min_sep:.2f}"] = float(np.mean(errs)) if errs else np.nan
        rep_summary["alignment_error_by_min_sep"] = align_by_sep

        best_sep = None
        best_err = None
        for sep_str, err in align_by_sep.items():
            if not np.isfinite(err):
                continue
            if best_err is None or err < best_err:
                best_err = err
                best_sep = float(sep_str)
        rep_summary["best_min_sep_sec"] = best_sep
        rep_summary["best_alignment_error"] = best_err

        if best_sep is not None:
            best_rows = [r for r in rep_rows if r["min_sep_sec"] == best_sep]
            ratios = []
            for row in best_rows:
                if not np.isfinite(row["event_rate_hz"]) or not np.isfinite(row["dom_freq_hz"]):
                    continue
                if row["dom_freq_hz"] <= 0:
                    continue
                ratios.append(float(row["event_rate_hz"] / row["dom_freq_hz"]))
            rep_summary["event_rate_ratio_median"] = float(np.median(ratios)) if ratios else np.nan

        dom_by_speed = [
            rep_summary.get("dom_freq_slow_hz"),
            rep_summary.get("dom_freq_normal_hz"),
            rep_summary.get("dom_freq_fast_hz"),
        ]
        xs = [SPEED_ORDER["slow"], SPEED_ORDER["normal"], SPEED_ORDER["fast"]]
        rep_summary["dom_freq_speed_correlation"] = _spearman_like(xs, dom_by_speed)

        summary["representations"][rep] = rep_summary

    best_min_sep_by_rep = {
        rep: summary["representations"][rep].get("best_min_sep_sec") or min_sep_values[0]
        for rep in representations
    }

    bandpass_rows: List[Dict[str, object]] = []
    template_segments: Dict[str, Dict[str, Dict[str, List[np.ndarray]]]] = {}
    template_window_sec = 0.5
    template_len = 201

    for dataset in datasets:
        data_path = Path("data/raw") / dataset
        csv_path = data_path / "Raw Data.csv"
        speed = _speed_from_dataset(dataset)
        for rep in representations:
            t, signal = _load_signal(csv_path, rep)
            fs = _sampling_rate(t)
            min_sep = float(best_min_sep_by_rep.get(rep, min_sep_values[0]))
            min_sep_samples = max(1, int(round(min_sep * fs)))
            peaks_pos, peaks_neg = _find_peaks_by_polarity(signal, min_sep_samples)

            half_len = int(round(template_window_sec * fs))
            if half_len > 1:
                rep_dict = template_segments.setdefault(rep, {}).setdefault(speed, {"positive": [], "negative": []})
                for idx in peaks_pos:
                    start = idx - half_len
                    end = idx + half_len + 1
                    if start < 0 or end > len(signal):
                        continue
                    segment = signal[start:end]
                    segment = segment - float(np.mean(segment))
                    rep_dict["positive"].append(_resample_segment(segment, template_len))
                for idx in peaks_neg:
                    start = idx - half_len
                    end = idx + half_len + 1
                    if start < 0 or end > len(signal):
                        continue
                    segment = signal[start:end]
                    segment = segment - float(np.mean(segment))
                    rep_dict["negative"].append(_resample_segment(segment, template_len))

            filtered = _bandpass_filter(signal, fs, gait_band)
            if filtered is None:
                continue
            raw_peaks = _find_extrema_indices(signal, fs=fs, polarity="both", min_separation_sec=min_sep)
            band_peaks = _find_extrema_indices(filtered, fs=fs, polarity="both", min_separation_sec=min_sep)
            t_raw = t[raw_peaks] if len(raw_peaks) else np.array([])
            t_band = t[band_peaks] if len(band_peaks) else np.array([])
            median_diff, match_ratio = _match_peaks(t_band, t_raw, tol_sec=0.1)

            raw_rate = np.nan
            band_rate = np.nan
            if len(t_raw) > 1:
                raw_dt = np.diff(t_raw)
                raw_rate = float(1.0 / np.mean(raw_dt)) if np.mean(raw_dt) > 0 else np.nan
            if len(t_band) > 1:
                band_dt = np.diff(t_band)
                band_rate = float(1.0 / np.mean(band_dt)) if np.mean(band_dt) > 0 else np.nan

            bandpass_rows.append(
                {
                    "dataset": dataset,
                    "speed": speed,
                    "representation": rep,
                    "min_sep_sec": min_sep,
                    "bandpass_match_ratio": match_ratio,
                    "bandpass_median_diff_sec": median_diff,
                    "raw_event_rate_hz": raw_rate,
                    "bandpass_event_rate_hz": band_rate,
                }
            )

    bandpass_summary: Dict[str, object] = {"representations": {}}
    for rep in representations:
        rep_rows = [r for r in bandpass_rows if r["representation"] == rep]
        rep_summary: Dict[str, object] = {}
        ratios = [r["bandpass_match_ratio"] for r in rep_rows if np.isfinite(r["bandpass_match_ratio"])]
        diffs = [r["bandpass_median_diff_sec"] for r in rep_rows if np.isfinite(r["bandpass_median_diff_sec"])]
        rate_ratios = []
        for row in rep_rows:
            raw_rate = row["raw_event_rate_hz"]
            band_rate = row["bandpass_event_rate_hz"]
            if np.isfinite(raw_rate) and np.isfinite(band_rate) and band_rate > 0:
                rate_ratios.append(float(raw_rate / band_rate))
        rep_summary["bandpass_match_ratio_mean"] = float(np.mean(ratios)) if ratios else np.nan
        rep_summary["bandpass_median_diff_sec"] = float(np.median(diffs)) if diffs else np.nan
        rep_summary["raw_to_bandpass_rate_ratio_median"] = float(np.median(rate_ratios)) if rate_ratios else np.nan
        bandpass_summary["representations"][rep] = rep_summary

    templates_summary: Dict[str, object] = {"representations": {}}
    templates_dir = output_dir / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    time_axis = np.linspace(-template_window_sec, template_window_sec, template_len)
    for rep, speeds in template_segments.items():
        rep_info: Dict[str, object] = {}
        for speed, polarities in speeds.items():
            speed_info: Dict[str, object] = {}
            for polarity, segments in polarities.items():
                if not segments:
                    continue
                arr = np.vstack(segments)
                mean = np.mean(arr, axis=0)
                std = np.std(arr, axis=0)
                csv_name = f"template_{rep.replace(':', '_')}_{speed}_{polarity}.csv"
                csv_path = templates_dir / csv_name
                with csv_path.open("w", encoding="utf-8") as f:
                    f.write("time_sec,mean,std\n")
                    for i in range(template_len):
                        f.write(f"{time_axis[i]:.6f},{mean[i]:.6f},{std[i]:.6f}\n")
                speed_info[polarity] = {
                    "count": int(arr.shape[0]),
                    "csv": str(csv_path),
                }
            if speed_info:
                rep_info[speed] = speed_info
        if rep_info:
            templates_summary["representations"][rep] = rep_info

    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "phase2A_biomech_detail.json"
    summary_path = output_dir / "phase2A_biomech_summary.json"
    bandpass_detail_path = output_dir / "phase2A_biomech_bandpass_detail.json"
    bandpass_summary_path = output_dir / "phase2A_biomech_bandpass_summary.json"
    templates_summary_path = output_dir / "phase2A_biomech_templates_summary.json"
    detail_path.write_text(json.dumps(rows, ensure_ascii=True, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    bandpass_detail_path.write_text(json.dumps(bandpass_rows, ensure_ascii=True, indent=2), encoding="utf-8")
    bandpass_summary_path.write_text(json.dumps(bandpass_summary, ensure_ascii=True, indent=2), encoding="utf-8")
    templates_summary_path.write_text(json.dumps(templates_summary, ensure_ascii=True, indent=2), encoding="utf-8")

    summary_md = output_dir / "phase2A_biomech_summary.md"
    lines = [
        "# Phase 2-A Biomechanical Plausibility Check",
        "",
        "This report checks whether peak timing aligns with dominant gait-band frequencies (0.5-3 Hz),",
        "and whether each axis shows a monotonic frequency shift across speeds.",
        "",
        "## Key takeaways",
        "",
    ]
    for rep in representations:
        rep_summary = summary["representations"][rep]
        dom_slow = rep_summary.get("dom_freq_slow_hz")
        dom_normal = rep_summary.get("dom_freq_normal_hz")
        dom_fast = rep_summary.get("dom_freq_fast_hz")
        best_sep = rep_summary.get("best_min_sep_sec")
        corr = rep_summary.get("dom_freq_speed_correlation")
        band_ratio = rep_summary.get("band_ratio_median")
        rate_ratio = rep_summary.get("event_rate_ratio_median")
        lines.append(
            f"- {rep}: dom_freq slow/normal/fast = "
            f"{dom_slow:.2f}/{dom_normal:.2f}/{dom_fast:.2f} Hz; "
            f"best min_sep = {best_sep}; band_ratio = {band_ratio:.2f}; "
            f"event_rate/dom_freq = {rate_ratio:.2f}; speed correlation = {corr:.2f}"
        )
    lines.append("")
    lines.append("## Interpretation notes")
    lines.append("- A low alignment error means peak rate matches 1x or 2x the dominant gait-band frequency.")
    lines.append("- If min_sep is too small, event rates exceed gait-band frequencies (likely capturing noise).")
    lines.append("- If the dominant frequency does not increase from slow->fast, the axis is less gait-consistent.")
    lines.append("")
    lines.append("## Bandpass alignment (0.5-3 Hz)")
    for rep in representations:
        rep_summary = bandpass_summary["representations"].get(rep, {})
        match_ratio = rep_summary.get("bandpass_match_ratio_mean")
        median_diff = rep_summary.get("bandpass_median_diff_sec")
        rate_ratio = rep_summary.get("raw_to_bandpass_rate_ratio_median")
        lines.append(
            f"- {rep}: match_ratio = {match_ratio:.2f}, "
            f"median_diff_sec = {median_diff:.3f}, raw/bandpass_rate = {rate_ratio:.2f}"
        )
    lines.append("")
    lines.append("## Peak template outputs")
    lines.append(f"- Templates saved under: {templates_dir}")
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "detail_json": detail_path,
        "summary_json": summary_path,
        "bandpass_detail_json": bandpass_detail_path,
        "bandpass_summary_json": bandpass_summary_path,
        "templates_summary_json": templates_summary_path,
        "summary_md": summary_md,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2-A biomechanical plausibility check (dominant freq vs peak rate)."
    )
    parser.add_argument(
        "--output-dir",
        default="results/phase2/phase2A_biomech_validation",
        help="Output directory.",
    )
    parser.add_argument(
        "--min-sep",
        nargs="+",
        type=float,
        default=[0.10, 0.15, 0.20, 0.30, 0.40, 0.50],
        help="Min separation values to test (seconds).",
    )
    args = parser.parse_args()
    run_validation(Path(args.output_dir), args.min_sep)


if __name__ == "__main__":
    main()
