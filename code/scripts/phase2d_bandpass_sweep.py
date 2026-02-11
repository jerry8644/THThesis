#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
import warnings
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

from src.phase2_axis_stability import _load_signal, _sampling_rate, _speed_from_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Import proxy helpers from the benchmark script.
# These live in scripts/ so we import them directly; fall back to inline copies
# if the import fails for any reason.
# ---------------------------------------------------------------------------
try:
    from scripts.phase2d_event_proxy_benchmark import (  # noqa: E402
        _bandpass,
        _demean_and_scale,
        _method_bandpass_zero_crossings,
        _to_indices_from_times,
        _enforce_min_sep_indices,
        _template_eval,
        _corr,
        _ipi_stats,
    )
except Exception:
    # Inline fallbacks so the script is self-contained even if import fails.
    from scipy.signal import butter, filtfilt  # noqa: E402

    def _bandpass(sig: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:  # type: ignore[misc]
        if not (0 < low_hz < high_hz < fs / 2):
            raise ValueError("Invalid bandpass range.")
        b, a = butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="band")
        return filtfilt(b, a, sig.astype(float))

    def _demean_and_scale(sig: np.ndarray) -> np.ndarray:  # type: ignore[misc]
        out = sig.astype(float) - float(np.mean(sig))
        std = float(np.std(out))
        if std > 0:
            out = out / std
        return out

    def _interp_crossing_time_fb(t: np.ndarray, y: np.ndarray, i0: int, i1: int, y0: float = 0.0) -> float:
        x0 = float(t[i0])
        x1 = float(t[i1])
        v0 = float(y[i0] - y0)
        v1 = float(y[i1] - y0)
        if v1 == v0:
            return x0
        alpha = (0.0 - v0) / (v1 - v0)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return x0 + alpha * (x1 - x0)

    def _method_bandpass_zero_crossings(t: np.ndarray, sig: np.ndarray, fs: float, params: Dict) -> np.ndarray:  # type: ignore[misc]
        low, high = params["bandpass_hz"]
        x = _bandpass(_demean_and_scale(sig), fs, float(low), float(high))
        idxs_zc = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
        times: List[float] = []
        for i in idxs_zc:
            times.append(_interp_crossing_time_fb(t, x, int(i), int(i + 1), y0=0.0))
        return np.asarray(times, dtype=float)

    def _to_indices_from_times(t: np.ndarray, times: np.ndarray) -> np.ndarray:  # type: ignore[misc]
        if len(times) == 0:
            return np.array([], dtype=int)
        idxs = np.searchsorted(t, times, side="left")
        idxs = np.clip(idxs, 0, len(t) - 1)
        return idxs.astype(int)

    def _enforce_min_sep_indices(idxs: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:  # type: ignore[misc]
        if len(idxs) == 0:
            return idxs
        min_sep = max(1, int(round(min_sep_sec * fs)))
        kept: List[int] = [int(idxs[0])]
        last = kept[0]
        for i in idxs[1:]:
            ii = int(i)
            if ii - last >= min_sep:
                kept.append(ii)
                last = ii
        return np.asarray(kept, dtype=int)

    def _template_eval(  # type: ignore[misc]
        t: np.ndarray,
        target: np.ndarray,
        event_idxs: np.ndarray,
        fs: float,
        window_sec: float,
        template_len: int = 201,
    ) -> Tuple[np.ndarray, float]:
        half_len = int(round(window_sec * fs))
        if half_len < 2:
            return np.array([]), float("nan")
        segs: List[np.ndarray] = []
        for idx in event_idxs:
            start = int(idx) - half_len
            end = int(idx) + half_len + 1
            if start < 0 or end > len(target):
                continue
            s = target[start:end].astype(float)
            s = s - float(np.mean(s))
            x = np.linspace(0.0, 1.0, len(s))
            x_new = np.linspace(0.0, 1.0, template_len)
            segs.append(np.interp(x_new, x, s))
        if not segs:
            return np.array([]), float("nan")
        arr = np.vstack(segs)
        mean_tmpl = np.mean(arr, axis=0)
        rms = float(np.sqrt(float(np.mean(mean_tmpl**2))))
        return mean_tmpl, rms

    def _corr(a: np.ndarray, b: np.ndarray) -> float:  # type: ignore[misc]
        if len(a) != len(b) or len(a) == 0:
            return float("nan")
        if float(np.std(a)) == 0 or float(np.std(b)) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    def _ipi_stats(event_times: np.ndarray) -> Dict[str, float]:  # type: ignore[misc]
        if len(event_times) < 2:
            return {"count": 0.0, "mean": float("nan"), "median": float("nan"), "std": float("nan"), "cv": float("nan")}
        ipi = np.diff(np.asarray(event_times, dtype=float))
        mean = float(np.mean(ipi))
        std = float(np.std(ipi))
        cv = float(std / mean) if mean > 0 else float("nan")
        return {"count": float(len(ipi)), "mean": mean, "median": float(np.median(ipi)), "std": std, "cv": cv}


# ---------------------------------------------------------------------------
# Dataset scanning
# ---------------------------------------------------------------------------

def _scan_datasets() -> List[str]:
    """Scan data/raw for phyphox-format datasets."""
    data_root = Path("data/raw")
    if not data_root.exists():
        return []
    csvs = sorted(data_root.glob("*/Data */Raw Data.csv"))
    datasets: List[str] = []
    for csv_path in csvs:
        rel = csv_path.parent.relative_to(data_root)
        datasets.append(str(rel))
    return datasets


def _resolve_csv_path(dataset: str) -> Path:
    """Resolve a dataset identifier to a CSV path.

    Supports:
      - data/raw/FOLDER/Data N  -> data/raw/FOLDER/Data N/Raw Data.csv
      - data/public_datasets/... -> direct path if it ends with .csv, else look for Raw Data.csv
      - Bare relative path under data/raw (legacy format)
    """
    p = Path(dataset)

    # If it looks like an absolute or relative path with .csv, use directly
    if str(dataset).endswith(".csv"):
        return p

    # Check under data/public_datasets/
    pub = Path("data/public_datasets") / dataset
    if pub.exists():
        csv_in_pub = pub / "Raw Data.csv"
        if csv_in_pub.exists():
            return csv_in_pub
        # Try any .csv in the directory
        csvs = sorted(pub.glob("*.csv"))
        if csvs:
            return csvs[0]

    # Default: standard phyphox layout under data/raw
    return Path("data/raw") / dataset / "Raw Data.csv"


# ---------------------------------------------------------------------------
# Method dispatch
# ---------------------------------------------------------------------------

def _get_method_fn(method: str):
    """Return the callable for a given method name."""
    if method == "bandpass_zero_crossing":
        return _method_bandpass_zero_crossings
    # Attempt to import other methods from the benchmark dynamically
    try:
        import scripts.phase2d_event_proxy_benchmark as _bench
        reg = _bench._method_registry()
        if method in reg:
            return reg[method][0]
    except Exception:
        pass
    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Per-combination evaluation
# ---------------------------------------------------------------------------

def _evaluate_bandpass_combo(
    datasets: List[str],
    low_hz: float,
    high_hz: float,
    method_fn,
    anchor: str,
    target_repr: str,
    min_sep_sec: float,
    window_sec: float,
) -> Dict[str, object]:
    """Run the proxy method with a specific (low_hz, high_hz) on all datasets.

    Returns a dict with aggregate metrics:
      corr_mean, corr_slow_normal, corr_slow_fast, corr_normal_fast,
      ipi_monotonic_ok, n_events_total, per-speed IPI means, etc.
    """
    templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": []}
    ipi_means_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}
    peak_counts: Dict[str, int] = {"slow": 0, "normal": 0, "fast": 0}

    params: Dict[str, object] = {"bandpass_hz": (low_hz, high_hz)}

    for dataset in datasets:
        speed = _speed_from_dataset(dataset)
        if speed not in templates_by_speed:
            continue

        csv_path = _resolve_csv_path(dataset)
        if not csv_path.exists():
            warnings.warn(f"CSV not found: {csv_path}")
            continue

        t, sig_anchor = _load_signal(csv_path, anchor)
        _, sig_target = _load_signal(csv_path, target_repr)
        fs = _sampling_rate(t)

        # Validate that bandpass is feasible for this sampling rate
        if not (0 < low_hz < high_hz < fs / 2):
            continue

        try:
            t_events = method_fn(t, sig_anchor, fs, dict(params))
        except Exception:
            continue

        if len(t_events) == 0:
            continue

        idxs = _to_indices_from_times(t, np.asarray(t_events, dtype=float))
        idxs = _enforce_min_sep_indices(idxs, fs, min_sep_sec)
        if len(idxs) < 3:
            continue

        peak_counts[speed] += int(len(idxs))

        tmpl, rms = _template_eval(t, sig_target, idxs, fs=fs, window_sec=window_sec)
        if tmpl.size > 0:
            templates_by_speed[speed].append(tmpl)

        ipi = _ipi_stats(t[idxs])
        if np.isfinite(ipi["mean"]):
            ipi_means_by_speed[speed].append(float(ipi["mean"]))

    # Aggregate templates per speed
    mean_templates: Dict[str, np.ndarray] = {}
    for spd, segs in templates_by_speed.items():
        if segs:
            mean_templates[spd] = np.mean(np.vstack(segs), axis=0)

    # Cross-speed correlations
    pairs = [("slow", "normal"), ("slow", "fast"), ("normal", "fast")]
    corrs: Dict[str, float] = {}
    for a, b in pairs:
        if a in mean_templates and b in mean_templates:
            corrs[f"{a}-{b}"] = _corr(mean_templates[a], mean_templates[b])
        else:
            corrs[f"{a}-{b}"] = float("nan")

    corr_vals = [v for v in corrs.values() if np.isfinite(v)]
    corr_mean = float(np.mean(corr_vals)) if corr_vals else float("nan")

    # IPI monotonicity
    def _mean_finite(xs):
        vals = [float(v) for v in xs if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    ipi_s = _mean_finite(ipi_means_by_speed.get("slow", []))
    ipi_n = _mean_finite(ipi_means_by_speed.get("normal", []))
    ipi_f = _mean_finite(ipi_means_by_speed.get("fast", []))
    ipi_ok = bool(
        np.isfinite(ipi_s)
        and np.isfinite(ipi_n)
        and np.isfinite(ipi_f)
        and (ipi_s > ipi_n > ipi_f)
    )

    n_events_total = sum(peak_counts.values())

    return {
        "low_hz": low_hz,
        "high_hz": high_hz,
        "corr_mean": corr_mean,
        "corr_slow_normal": corrs.get("slow-normal", float("nan")),
        "corr_slow_fast": corrs.get("slow-fast", float("nan")),
        "corr_normal_fast": corrs.get("normal-fast", float("nan")),
        "ipi_monotonic_ok": ipi_ok,
        "ipi_slow_mean": ipi_s,
        "ipi_normal_mean": ipi_n,
        "ipi_fast_mean": ipi_f,
        "n_events_total": n_events_total,
        "peaks_slow": peak_counts.get("slow", 0),
        "peaks_normal": peak_counts.get("normal", 0),
        "peaks_fast": peak_counts.get("fast", 0),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase2D: bandpass sensitivity sweep for event proxy selection gates."
    )
    p.add_argument(
        "--low-hz-list",
        default="0.3,0.5,0.7,1.0",
        help="Comma-separated low cutoff frequencies (default: 0.3,0.5,0.7,1.0)",
    )
    p.add_argument(
        "--high-hz-list",
        default="2.5,3.0,4.0,5.0",
        help="Comma-separated high cutoff frequencies (default: 2.5,3.0,4.0,5.0)",
    )
    p.add_argument(
        "--method",
        default="bandpass_zero_crossing",
        help="Proxy method to use (default: bandpass_zero_crossing)",
    )
    p.add_argument(
        "--anchor",
        default="magnitude",
        help="Signal representation for the anchor (default: magnitude)",
    )
    p.add_argument(
        "--target",
        default="magnitude",
        help="Signal representation for the target template (default: magnitude)",
    )
    p.add_argument(
        "--min-sep-sec",
        type=float,
        default=0.40,
        help="Minimum separation between events in seconds (default: 0.40)",
    )
    p.add_argument(
        "--window-sec",
        type=float,
        default=0.50,
        help="Template window half-width in seconds (default: 0.50)",
    )
    p.add_argument(
        "--output-dir",
        default="results/phase2/phase2d_bandpass_sweep",
        help="Output directory (default: results/phase2/phase2d_bandpass_sweep)",
    )
    p.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Optional list of dataset paths; if empty, scan data/raw",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Parse frequency grids
    low_hz_list = [float(x.strip()) for x in args.low_hz_list.split(",") if x.strip()]
    high_hz_list = [float(x.strip()) for x in args.high_hz_list.split(",") if x.strip()]

    if not low_hz_list or not high_hz_list:
        raise ValueError("Must provide at least one low and one high frequency.")

    # Resolve datasets
    datasets = [d for d in (args.datasets or []) if d]
    if not datasets:
        datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found. Provide --datasets or place data under data/raw.")

    print(f"[bandpass_sweep] method={args.method}  anchor={args.anchor}  target={args.target}")
    print(f"[bandpass_sweep] low_hz grid: {low_hz_list}")
    print(f"[bandpass_sweep] high_hz grid: {high_hz_list}")
    print(f"[bandpass_sweep] datasets: {len(datasets)}")

    # Resolve method function
    method_fn = _get_method_fn(args.method)

    # Sweep
    all_results: List[Dict[str, object]] = []
    n_total = len(low_hz_list) * len(high_hz_list)
    n_done = 0

    for low_hz in sorted(low_hz_list):
        for high_hz in sorted(high_hz_list):
            n_done += 1

            # Skip invalid combos
            if low_hz >= high_hz:
                print(f"  [{n_done}/{n_total}] SKIP low={low_hz:.2f} >= high={high_hz:.2f}")
                continue

            print(f"  [{n_done}/{n_total}] low={low_hz:.2f}  high={high_hz:.2f} ...", end=" ", flush=True)

            try:
                result = _evaluate_bandpass_combo(
                    datasets=datasets,
                    low_hz=low_hz,
                    high_hz=high_hz,
                    method_fn=method_fn,
                    anchor=args.anchor,
                    target_repr=args.target,
                    min_sep_sec=args.min_sep_sec,
                    window_sec=args.window_sec,
                )
                result["method"] = args.method
                result["anchor"] = args.anchor
                result["target"] = args.target
                result["min_sep_sec"] = args.min_sep_sec
                result["window_sec"] = args.window_sec
                all_results.append(result)

                corr_str = f"{result['corr_mean']:.3f}" if np.isfinite(result["corr_mean"]) else "nan"
                print(
                    f"corr_mean={corr_str}  ipi_ok={result['ipi_monotonic_ok']}  "
                    f"n_events={result['n_events_total']}"
                )
            except Exception:
                print("ERROR")
                warnings.warn(
                    f"Bandpass combo low={low_hz}, high={high_hz} failed:\n"
                    + traceback.format_exc()
                )

    # ----- Save results -----

    # 1. sweep_results.json
    json_path = out_root / "sweep_results.json"
    json_path.write_text(json.dumps(all_results, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"\n[bandpass_sweep] Saved {len(all_results)} results to {json_path}")

    # 2. sweep_summary.csv
    csv_path = out_root / "sweep_summary.csv"
    csv_cols = [
        "low_hz",
        "high_hz",
        "corr_mean",
        "ipi_monotonic_ok",
        "n_events_total",
        "corr_slow_normal",
        "corr_slow_fast",
        "corr_normal_fast",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in all_results:
            writer.writerow({k: row.get(k, "") for k in csv_cols})
    print(f"[bandpass_sweep] Saved CSV to {csv_path}")

    # 3. sweep_summary.md
    md_lines = [
        "# Phase2D Bandpass Sensitivity Sweep",
        "",
        f"- method: {args.method}",
        f"- anchor: {args.anchor}",
        f"- target: {args.target}",
        f"- min_sep_sec: {args.min_sep_sec:.2f}",
        f"- window_sec: +/-{args.window_sec:.2f}s",
        f"- datasets: {len(datasets)}",
        "",
        "| low_hz | high_hz | corr_mean | ipi_ok | n_events | corr(S-N) | corr(S-F) | corr(N-F) |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]

    # Sort by corr_mean descending for the table
    sorted_results = sorted(
        all_results,
        key=lambda r: float(r.get("corr_mean", float("-inf")))
        if np.isfinite(float(r.get("corr_mean", float("nan"))))
        else -1e9,
        reverse=True,
    )

    def _fmt(v, decimals=3):
        fv = float(v)
        if not np.isfinite(fv):
            return "nan"
        return f"{fv:.{decimals}f}"

    for r in sorted_results:
        md_lines.append(
            "| {low} | {high} | {cm} | {ipi} | {ne} | {csn} | {csf} | {cnf} |".format(
                low=_fmt(r["low_hz"], 2),
                high=_fmt(r["high_hz"], 2),
                cm=_fmt(r["corr_mean"]),
                ipi="Yes" if r.get("ipi_monotonic_ok") else "No",
                ne=int(r.get("n_events_total", 0)),
                csn=_fmt(r.get("corr_slow_normal", float("nan"))),
                csf=_fmt(r.get("corr_slow_fast", float("nan"))),
                cnf=_fmt(r.get("corr_normal_fast", float("nan"))),
            )
        )

    md_path = out_root / "sweep_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[bandpass_sweep] Saved Markdown to {md_path}")
    print("[bandpass_sweep] Done.")


if __name__ == "__main__":
    main()
