#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert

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


def _scan_datasets() -> List[str]:
    data_root = Path("data/raw")
    csvs = sorted(data_root.glob("*/Data */Raw Data.csv"))
    datasets: List[str] = []
    for csv_path in csvs:
        rel = csv_path.parent.relative_to(data_root)
        datasets.append(str(rel))
    return datasets


def _stable_seed(*parts: str) -> int:
    h = hashlib.md5("||".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="little", signed=False)


def _shuffle_signal(sig: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sig))
    return sig[idx]


def _demean_and_scale(sig: np.ndarray) -> np.ndarray:
    out = sig.astype(float) - float(np.mean(sig))
    std = float(np.std(out))
    if std > 0:
        out = out / std
    return out


def _bandpass(sig: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    if not (0 < low_hz < high_hz < fs / 2):
        raise ValueError("Invalid bandpass range.")
    b, a = butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="band")
    return filtfilt(b, a, sig.astype(float))


def _interp_crossing_time(t: np.ndarray, y: np.ndarray, i0: int, i1: int, y0: float) -> float:
    x0 = float(t[i0])
    x1 = float(t[i1])
    v0 = float(y[i0] - y0)
    v1 = float(y[i1] - y0)
    if v1 == v0:
        return x0
    alpha = (0.0 - v0) / (v1 - v0)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return x0 + alpha * (x1 - x0)


def _events_from_unwrapped_phase(t: np.ndarray, phase_unwrapped: np.ndarray, phase0: float, cycle_radians: float) -> np.ndarray:
    if len(t) < 2:
        return np.array([], dtype=float)
    if cycle_radians <= 0:
        return np.array([], dtype=float)
    k = np.floor((phase_unwrapped - phase0) / cycle_radians).astype(int)
    changes = np.where(np.diff(k) != 0)[0]
    times: List[float] = []
    for i in changes:
        target = float((k[i] + 1) * cycle_radians + phase0)
        times.append(_interp_crossing_time(t, phase_unwrapped, int(i), int(i + 1), y0=target))
    return np.asarray(times, dtype=float)


def _to_indices_from_times(t: np.ndarray, times: np.ndarray) -> np.ndarray:
    if len(times) == 0:
        return np.array([], dtype=int)
    idxs = np.searchsorted(t, times, side="left")
    idxs = np.clip(idxs, 0, len(t) - 1)
    return idxs.astype(int)


def _enforce_min_sep_indices(idxs: np.ndarray, fs: float, min_sep_sec: float) -> np.ndarray:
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


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _template_eval(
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


def _ipi_mean(event_times: np.ndarray) -> float:
    if len(event_times) < 2:
        return float("nan")
    ipi = np.diff(np.asarray(event_times, dtype=float))
    return float(np.mean(ipi))


@dataclass(frozen=True)
class Row:
    method: str
    anchor: str
    bandpass_hz: Tuple[float, float]
    phase0: float
    cycle_radians: float
    min_sep_sec: float
    window_sec: float
    condition: str
    corr_mean: float
    ipi_ok: bool
    ctrl_anchor_abs: float
    ctrl_target_abs: float
    rms_real: float
    rms_ratio: float


def _evaluate_one(
    datasets: List[str],
    method: str,
    anchor: str,
    bandpass_hz: Tuple[float, float],
    phase0: float,
    cycle_radians: float,
    min_sep_sec: float,
    window_sec: float,
    seed: int,
) -> List[Dict[str, object]]:
    conditions = ["real", "shuffled_anchor", "shuffled_target"]
    results: Dict[str, Dict[str, object]] = {}

    for cond in conditions:
        templates_by_speed: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": []}
        rms_by_speed: Dict[str, float] = {}
        ipi_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}

        for dataset in datasets:
            speed = _speed_from_dataset(dataset)
            if speed not in templates_by_speed:
                continue
            csv_path = Path("data/raw") / dataset / "Raw Data.csv"
            t, sig_anchor = _load_signal(csv_path, anchor)
            _, sig_target = _load_signal(csv_path, "magnitude")
            fs = _sampling_rate(t)

            if cond == "shuffled_anchor":
                sig_anchor = _shuffle_signal(sig_anchor, _stable_seed("anchor", str(seed), dataset, anchor, method))
            if cond == "shuffled_target":
                sig_target = _shuffle_signal(sig_target, _stable_seed("target", str(seed), dataset, anchor, method))

            x = _bandpass(_demean_and_scale(sig_anchor), fs, float(bandpass_hz[0]), float(bandpass_hz[1]))
            if method == "hilbert_phase":
                analytic = hilbert(x)
                phase = np.unwrap(np.angle(analytic))
            elif method == "derivative_phase":
                vel = np.gradient(x)
                phase = np.unwrap(np.arctan2(vel, x))
            elif method == "poincare_crossing":
                # simple delay embedding angle as proxy phase
                f0 = float(0.5 * (bandpass_hz[0] + bandpass_hz[1]))
                tau = int(round((0.25 / f0) * fs))
                tau = int(np.clip(tau, 1, max(1, len(x) // 4)))
                x1 = x[tau:]
                x0 = x[:-tau]
                t = t[tau:]
                phase = np.unwrap(np.arctan2(x0, x1))
            else:
                raise ValueError(f"Unknown method: {method}")

            t_events = _events_from_unwrapped_phase(t, phase, phase0=phase0, cycle_radians=cycle_radians)
            idxs = _to_indices_from_times(t, t_events)
            idxs = _enforce_min_sep_indices(idxs, fs, float(min_sep_sec))
            if len(idxs) < 3:
                continue
            tmpl, rms = _template_eval(t, sig_target, idxs, fs=fs, window_sec=float(window_sec))
            if tmpl.size > 0:
                templates_by_speed[speed].append(tmpl)
            ipi = _ipi_mean(t[idxs])
            if np.isfinite(ipi):
                ipi_by_speed[speed].append(float(ipi))

        mean_templates: Dict[str, np.ndarray] = {}
        for spd, segs in templates_by_speed.items():
            if not segs:
                continue
            mean_templates[spd] = np.mean(np.vstack(segs), axis=0)
            rms_by_speed[spd] = float(np.sqrt(float(np.mean(mean_templates[spd] ** 2))))

        pairs = [("slow", "normal"), ("slow", "fast"), ("normal", "fast")]
        corrs = []
        for a, b in pairs:
            if a in mean_templates and b in mean_templates:
                corrs.append(_corr(mean_templates[a], mean_templates[b]))
        corr_mean = float(np.mean([v for v in corrs if np.isfinite(v)])) if corrs else float("nan")

        def _mean(xs: Iterable[float]) -> float:
            vals = [float(v) for v in xs if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        ipi_s = _mean(ipi_by_speed["slow"])
        ipi_n = _mean(ipi_by_speed["normal"])
        ipi_f = _mean(ipi_by_speed["fast"])
        ipi_ok = bool(np.isfinite(ipi_s) and np.isfinite(ipi_n) and np.isfinite(ipi_f) and (ipi_s > ipi_n > ipi_f))

        rms_mean = float(np.mean([v for v in rms_by_speed.values() if np.isfinite(v)])) if rms_by_speed else float("nan")
        results[cond] = {
            "corr_mean": corr_mean,
            "ipi_ok": ipi_ok,
            "rms_mean": rms_mean,
        }

    real = results.get("real", {})
    sa = results.get("shuffled_anchor", {})
    st = results.get("shuffled_target", {})
    rms_real = float(real.get("rms_mean", float("nan")))
    rms_ctrl = float(np.mean([float(sa.get("rms_mean", float("nan"))), float(st.get("rms_mean", float("nan")))]))
    rms_ratio = (rms_real / rms_ctrl) if (np.isfinite(rms_real) and np.isfinite(rms_ctrl) and rms_ctrl > 0) else float("nan")
    out = {
        "method": method,
        "anchor": anchor,
        "bandpass_hz": list(bandpass_hz),
        "phase0": float(phase0),
        "cycle_radians": float(cycle_radians),
        "min_sep_sec": float(min_sep_sec),
        "window_sec": float(window_sec),
        "corr_mean_real": float(real.get("corr_mean", float("nan"))),
        "ipi_ok_real": bool(real.get("ipi_ok", False)),
        "ctrl_anchor_abs": abs(float(sa.get("corr_mean", float("nan")))),
        "ctrl_target_abs": abs(float(st.get("corr_mean", float("nan")))),
        "rms_real": rms_real,
        "rms_ratio": rms_ratio,
    }
    return [out]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D: deeper sweep for phase-family methods (phase0/cycle).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--methods", nargs="+", default=["hilbert_phase", "derivative_phase", "poincare_crossing"])
    p.add_argument("--anchors", nargs="+", default=["axis:x", "magnitude"])
    p.add_argument("--min-sep-grid", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    p.add_argument("--window-grid", nargs="+", type=float, default=[0.30, 0.40, 0.50, 0.60])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(str(args.output_dir))
    out_root.mkdir(parents=True, exist_ok=True)
    datasets = _scan_datasets()
    if not datasets:
        raise ValueError("No datasets found under data/raw")

    phase0s = [0.0, 0.5 * math.pi, 1.0 * math.pi, 1.5 * math.pi]
    cycles = [2.0 * math.pi, 1.0 * math.pi]
    bandpasses = [(0.6, 3.0), (0.8, 2.5)]

    rows: List[Dict[str, object]] = []
    for method in args.methods:
        for anchor in args.anchors:
            for bandpass in bandpasses:
                for phase0 in phase0s:
                    for cycle in cycles:
                        for min_sep in args.min_sep_grid:
                            for window in args.window_grid:
                                for seed in args.seeds:
                                    rows.extend(
                                        _evaluate_one(
                                            datasets=datasets,
                                            method=str(method),
                                            anchor=str(anchor),
                                            bandpass_hz=bandpass,
                                            phase0=float(phase0),
                                            cycle_radians=float(cycle),
                                            min_sep_sec=float(min_sep),
                                            window_sec=float(window),
                                            seed=int(seed),
                                        )
                                    )

    (out_root / "all.json").write_text(json.dumps(rows, ensure_ascii=True, indent=2), encoding="utf-8")

    # summarize best per (method, anchor) using conservative gate
    gate = {"corr_min": 0.50, "ctrl_corr_max": 0.20, "rms_ratio_min": 3.0, "ipi_ok": True}
    best: Dict[Tuple[str, str], Tuple[float, Dict[str, object]]] = {}
    for r in rows:
        key = (str(r["method"]), str(r["anchor"]))
        cr = float(r["corr_mean_real"])
        if not np.isfinite(cr):
            continue
        ipi_ok = bool(r["ipi_ok_real"])
        ca = float(r["ctrl_anchor_abs"])
        ct = float(r["ctrl_target_abs"])
        rr = float(r["rms_ratio"])
        passed = (
            (cr >= gate["corr_min"])
            and ipi_ok
            and (ca <= gate["ctrl_corr_max"])
            and (ct <= gate["ctrl_corr_max"])
            and (rr >= gate["rms_ratio_min"])
        )
        # score encourages high corr, low controls, high rms_ratio
        score = cr - 0.5 * (ca + ct) + 0.05 * min(rr, 20.0) + (0.2 if ipi_ok else -0.2)
        if passed:
            score += 0.5
        if key not in best or score > best[key][0]:
            best[key] = (score, {**r, "score": score, "passed_gate": passed})

    best_rows = [v[1] for v in best.values()]
    best_rows.sort(key=lambda x: (not bool(x.get("passed_gate")), -float(x.get("score", -1e9))))
    (out_root / "best.json").write_text(json.dumps(best_rows, ensure_ascii=True, indent=2), encoding="utf-8")

    md = [
        "# Phase2D Phase-Family Sweep (phase0/cycle/min_sep/window)",
        "",
        "| method | anchor | passed | score | corr_real | ipi_ok | ctrlA | ctrlT | rms_ratio | bandpass | phase0 | cycle | min_sep | window |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in best_rows:
        md.append(
            "| {m} | {a} | {p} | {s:.3f} | {cr:.3f} | {io} | {ca:.3f} | {ct:.3f} | {rr:.2f} | {bp} | {ph:.2f} | {cy:.2f} | {ms:.2f} | {w:.2f} |".format(
                m=r["method"],
                a=r["anchor"],
                p="PASS" if r.get("passed_gate") else "FAIL",
                s=float(r.get("score", float("nan"))),
                cr=float(r.get("corr_mean_real", float("nan"))),
                io=str(bool(r.get("ipi_ok_real"))),
                ca=float(r.get("ctrl_anchor_abs", float("nan"))),
                ct=float(r.get("ctrl_target_abs", float("nan"))),
                rr=float(r.get("rms_ratio", float("nan"))),
                bp=str(r.get("bandpass_hz")),
                ph=float(r.get("phase0", 0.0)),
                cy=float(r.get("cycle_radians", 0.0)),
                ms=float(r.get("min_sep_sec", 0.0)),
                w=float(r.get("window_sec", 0.0)),
            )
        )
    (out_root / "best.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

