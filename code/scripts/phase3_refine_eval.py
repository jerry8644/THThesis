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
from scripts._dataset_selection import dataset_keys_to_csv_paths, select_datasets  # noqa: E402


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _template_mean(
    t: np.ndarray,
    sig: np.ndarray,
    event_idxs: np.ndarray,
    fs: float,
    window_sec: float,
    template_len: int = 201,
) -> Tuple[np.ndarray, float]:
    half_len = int(round(float(window_sec) * float(fs)))
    if half_len < 2:
        return np.array([], dtype=float), float("nan")
    segs: List[np.ndarray] = []
    for idx in event_idxs.astype(int):
        start = int(idx) - half_len
        end = int(idx) + half_len + 1
        if start < 0 or end > len(sig):
            continue
        s = sig[start:end].astype(float)
        s = s - float(np.mean(s))
        x = np.linspace(0.0, 1.0, len(s))
        x_new = np.linspace(0.0, 1.0, template_len)
        segs.append(np.interp(x_new, x, s))
    if not segs:
        return np.array([], dtype=float), float("nan")
    arr = np.vstack(segs)
    mean_tmpl = np.mean(arr, axis=0)
    rms = float(np.sqrt(float(np.mean(mean_tmpl**2))))
    return mean_tmpl, rms


def _ipi_mean(t: np.ndarray, idxs: np.ndarray) -> float:
    if len(idxs) < 2:
        return float("nan")
    ipi = np.diff(t[idxs].astype(float))
    return float(np.mean(ipi)) if ipi.size else float("nan")


def _ipi_monotonic_ok(ipi_slow: float, ipi_normal: float, ipi_fast: float) -> bool:
    if not (np.isfinite(ipi_slow) and np.isfinite(ipi_normal) and np.isfinite(ipi_fast)):
        return False
    return bool(ipi_slow > ipi_normal > ipi_fast)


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


def _load_events_csv(path: Path) -> np.ndarray:
    if not path.exists():
        return np.array([], dtype=int)
    df = pd.read_csv(path)
    if "event_index" not in df.columns:
        return np.array([], dtype=int)
    return df["event_index"].to_numpy(dtype=int)


@dataclass(frozen=True)
class Summary:
    name: str
    corr_slow_normal: float
    corr_slow_fast: float
    corr_normal_fast: float
    rms_mean: float
    ipi_slow_mean: float
    ipi_normal_mean: float
    ipi_fast_mean: float
    ipi_ok: bool
    rms_ratio_vs_random: float


def _summarize_event_source(
    *,
    name: str,
    data_root: Path,
    dataset_keys: List[str],
    signal: str,
    window_sec: float,
    event_loader: Any,
    rng_seed: int = 0,
) -> Summary:
    rng = np.random.default_rng(int(rng_seed))
    templates: Dict[str, List[np.ndarray]] = {"slow": [], "normal": [], "fast": []}
    rms_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}
    ipi_by_speed: Dict[str, List[float]] = {"slow": [], "normal": [], "fast": []}
    rms_real_all: List[float] = []
    rms_rand_all: List[float] = []

    csvs = dataset_keys_to_csv_paths(REPO_ROOT, dataset_keys)
    for csv_path in csvs:
        dataset = str(csv_path.parent.relative_to(data_root))
        speed = _speed_from_dataset(dataset)
        if speed not in templates:
            continue
        t, sig = _load_signal(csv_path, signal)
        fs = _sampling_rate(t)
        ev_idxs = np.asarray(event_loader(dataset), dtype=int)

        tmpl, rms = _template_mean(t, sig.astype(float), ev_idxs, fs=fs, window_sec=window_sec)
        if tmpl.size and np.isfinite(rms):
            templates[speed].append(tmpl)
            rms_by_speed[speed].append(float(rms))
            rms_real_all.append(float(rms))

        ipi_by_speed[speed].append(_ipi_mean(t, ev_idxs))

        # random baseline with same event count
        if len(ev_idxs) >= 3:
            half = int(round(float(window_sec) * float(fs)))
            lo = max(0, half)
            hi = max(lo + 1, len(t) - half - 1)
            rnd_idxs = _stratified_random_indices(rng, lo, hi, n_events=int(len(ev_idxs)))
            _, rms_r = _template_mean(t, sig.astype(float), rnd_idxs, fs=fs, window_sec=window_sec)
            if np.isfinite(rms_r):
                rms_rand_all.append(float(rms_r))

    def _mean_template(speed: str) -> np.ndarray:
        xs = templates[speed]
        if not xs:
            return np.array([], dtype=float)
        return np.mean(np.vstack(xs), axis=0)

    slow = _mean_template("slow")
    normal = _mean_template("normal")
    fast = _mean_template("fast")

    corr_sn = _corr(slow, normal)
    corr_sf = _corr(slow, fast)
    corr_nf = _corr(normal, fast)

    def _nanmean(xs: List[float]) -> float:
        arr = np.asarray(xs, dtype=float)
        arr = arr[np.isfinite(arr)]
        return float(np.mean(arr)) if arr.size else float("nan")

    ipi_slow = _nanmean(ipi_by_speed["slow"])
    ipi_normal = _nanmean(ipi_by_speed["normal"])
    ipi_fast = _nanmean(ipi_by_speed["fast"])
    ipi_ok = _ipi_monotonic_ok(ipi_slow, ipi_normal, ipi_fast)

    rms_mean = _nanmean([*rms_by_speed["slow"], *rms_by_speed["normal"], *rms_by_speed["fast"]])
    rms_real = _nanmean(rms_real_all)
    rms_rand = _nanmean(rms_rand_all)
    rms_ratio = float(rms_real / rms_rand) if np.isfinite(rms_real) and np.isfinite(rms_rand) and rms_rand > 0 else float("nan")

    return Summary(
        name=name,
        corr_slow_normal=float(corr_sn),
        corr_slow_fast=float(corr_sf),
        corr_normal_fast=float(corr_nf),
        rms_mean=float(rms_mean),
        ipi_slow_mean=float(ipi_slow),
        ipi_normal_mean=float(ipi_normal),
        ipi_fast_mean=float(ipi_fast),
        ipi_ok=bool(ipi_ok),
        rms_ratio_vs_random=float(rms_ratio),
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate refined events (student) vs teacher events with Phase2D-style gates.")
    p.add_argument("--events-dir", required=True, help="events dir root produced by phase3_prepare_event_labels.py")
    p.add_argument("--teacher-proxy", required=True, help="teacher proxy folder name in events-dir")
    p.add_argument("--refined-dir", required=True, help="refined dir produced by phase3_refine_logreg_events.py")
    p.add_argument("--signal", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument(
        "--manifest",
        default="",
        help=(
            "Path to a datasets manifest CSV (with dataset_key column). "
            "If provided, ONLY those datasets are evaluated. "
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
    p.add_argument("--window-sec", type=float, default=0.30)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_refine_eval_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    events_dir = Path(args.events_dir).expanduser().resolve()
    refined_dir = Path(args.refined_dir).expanduser().resolve()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_refine_eval_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    data_root = REPO_ROOT / "data" / "raw"
    sel = select_datasets(
        data_root=data_root,
        manifest=str(args.manifest),
        dataset_globs=list(args.dataset_glob or []),
        dataset_prefixes=list(args.dataset_prefix or []),
    )
    pd.DataFrame({"dataset_key": sel.dataset_keys}).to_csv(out_root / "datasets_used.csv", index=False)

    def load_teacher(dataset: str) -> np.ndarray:
        p = events_dir / args.teacher_proxy / dataset.replace("/", "__") / "events.csv"
        return _load_events_csv(p)

    def load_student(dataset: str) -> np.ndarray:
        p = refined_dir / "per_dataset" / dataset.replace("/", "__") / "events.csv"
        return _load_events_csv(p)

    teacher = _summarize_event_source(
        name=f"teacher:{args.teacher_proxy}",
        data_root=data_root,
        dataset_keys=sel.dataset_keys,
        signal=str(args.signal),
        window_sec=float(args.window_sec),
        event_loader=load_teacher,
        rng_seed=int(args.rng_seed),
    )
    student = _summarize_event_source(
        name="student:refined",
        data_root=data_root,
        dataset_keys=sel.dataset_keys,
        signal=str(args.signal),
        window_sec=float(args.window_sec),
        event_loader=load_student,
        rng_seed=int(args.rng_seed),
    )

    rows = [teacher.__dict__, student.__dict__]
    pd.DataFrame(rows).to_csv(out_root / "summary.csv", index=False)

    md = [
        "# Phase3 Refined Events Evaluation",
        "",
        f"- events_dir: `{events_dir}`",
        f"- refined_dir: `{refined_dir}`",
        f"- signal: `{args.signal}`",
        f"- template_window_sec: {float(args.window_sec):.2f}",
        "",
        "## Summary",
        "| source | corr(slow,normal) | corr(slow,fast) | corr(normal,fast) | ipi_ok | rms_ratio_vs_random |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| {teacher.name} | {teacher.corr_slow_normal:.3f} | {teacher.corr_slow_fast:.3f} | {teacher.corr_normal_fast:.3f} | {teacher.ipi_ok} | {teacher.rms_ratio_vs_random:.2f} |",
        f"| {student.name} | {student.corr_slow_normal:.3f} | {student.corr_slow_fast:.3f} | {student.corr_normal_fast:.3f} | {student.ipi_ok} | {student.rms_ratio_vs_random:.2f} |",
        "",
        "## Details (IPI means, sec)",
        "| source | slow | normal | fast |",
        "| --- | --- | --- | --- |",
        f"| {teacher.name} | {teacher.ipi_slow_mean:.3f} | {teacher.ipi_normal_mean:.3f} | {teacher.ipi_fast_mean:.3f} |",
        f"| {student.name} | {student.ipi_slow_mean:.3f} | {student.ipi_normal_mean:.3f} | {student.ipi_fast_mean:.3f} |",
        "",
        "## Files",
        f"- `{out_root / 'summary.csv'}`",
    ]
    (out_root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
