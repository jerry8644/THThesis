#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _percentile(values: List[float], q: float) -> float:
    vals = sorted([float(v) for v in values if v == v])
    if not vals:
        return float("nan")
    idx = int(round((q / 100.0) * (len(vals) - 1)))
    idx = max(0, min(len(vals) - 1, idx))
    return float(vals[idx])


def _extract_metrics(best_result: Dict[str, Any]) -> Dict[str, float]:
    real = best_result.get("real") if isinstance(best_result.get("real"), dict) else {}
    controls = best_result.get("controls") if isinstance(best_result.get("controls"), dict) else {}
    rnd = controls.get("random_events") if isinstance(controls.get("random_events"), dict) else {}

    corr_real = _safe_float(real.get("corr_mean"))
    corr_rnd = abs(_safe_float(rnd.get("corr_mean")))
    ipi_ok = 1.0 if bool(real.get("ipi_monotonic_ok")) else 0.0
    rms_real = _safe_float(real.get("template_rms_mean"))
    rms_rnd = _safe_float(rnd.get("template_rms_mean"))
    ratio = (rms_real / rms_rnd) if (rms_rnd and rms_rnd > 0 and rms_real == rms_real) else float("nan")
    return {
        "corr_real": corr_real,
        "corr_random_abs": corr_rnd,
        "ipi_ok": ipi_ok,
        "rms_real": rms_real,
        "rms_random": rms_rnd,
        "rms_ratio": ratio,
    }


def _run_one(
    *,
    out_root: Path,
    method: str,
    seed: int,
    anchor: str,
    target: str,
    min_sep_sec: float,
    window_sec: float,
    timeout_sec: float,
) -> Dict[str, Any]:
    run_dir = out_root / "invocations" / f"{method}__{anchor.replace(':','_')}__seed{seed:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / method / anchor.replace(":", "_") / "best_result.json"
    metrics_path = run_dir / "metrics.json"

    if metrics_path.exists():
        try:
            return {"status": "cached", "seed": seed, "metrics": json.loads(metrics_path.read_text(encoding="utf-8"))}
        except Exception:
            pass

    cmd = [
        str(VENV_PY),
        str(REPO_ROOT / "scripts" / "phase2d_event_proxy_benchmark.py"),
        "--methods",
        method,
        "--anchors",
        anchor,
        "--target",
        str(target),
        "--controls",
        "real",
        "random_events",
        "--min-sep-sec",
        f"{float(min_sep_sec):.2f}",
        "--window-sec",
        f"{float(window_sec):.2f}",
        "--seed",
        str(int(seed)),
        "--output-dir",
        str(run_dir),
        "--max-hours",
        "0.25",
    ]
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=f, stderr=subprocess.STDOUT, timeout=float(timeout_sec), check=False)
    if proc.returncode != 0:
        return {"status": "error", "seed": seed, "returncode": int(proc.returncode), "run_dir": str(run_dir)}

    if not best_path.exists():
        return {"status": "missing_best", "seed": seed, "run_dir": str(run_dir)}

    best_obj = json.loads(best_path.read_text(encoding="utf-8"))
    metrics = _extract_metrics(best_obj)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    return {"status": "ok", "seed": seed, "metrics": metrics, "run_dir": str(run_dir)}


def _summarize(method: str, records: List[Dict[str, float]]) -> Dict[str, Any]:
    corr_rnd = [float(r["corr_random_abs"]) for r in records]
    ratio = [float(r["rms_ratio"]) for r in records]
    corr_real = [float(r["corr_real"]) for r in records]
    ipi_ok = [float(r["ipi_ok"]) for r in records]
    return {
        "method": method,
        "n": len(records),
        "corr_real_mean": float(sum(corr_real) / len(corr_real)) if corr_real else float("nan"),
        "ipi_ok_rate": float(sum(ipi_ok) / len(ipi_ok)) if ipi_ok else float("nan"),
        "corr_random_abs_p95": _percentile(corr_rnd, 95.0),
        "corr_random_abs_p99": _percentile(corr_rnd, 99.0),
        "rms_ratio_p05": _percentile(ratio, 5.0),
        "rms_ratio_p50": _percentile(ratio, 50.0),
        "rms_ratio_p95": _percentile(ratio, 95.0),
    }


def _write_md(out_path: Path, summaries: List[Dict[str, Any]], *, meta: Dict[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# Phase2D Energy Proxy — Null Calibration (random_events)")
    lines.append("")
    for k, v in meta.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("| method | n | corr_real_mean | ipi_ok_rate | corr_random_abs_p95 | corr_random_abs_p99 | rms_ratio_p05 | rms_ratio_p50 | rms_ratio_p95 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in summaries:
        lines.append(
            f"| {s['method']} | {s['n']} | {s['corr_real_mean']:.3f} | {s['ipi_ok_rate']:.2f} | {s['corr_random_abs_p95']:.3f} | {s['corr_random_abs_p99']:.3f} | {s['rms_ratio_p05']:.3f} | {s['rms_ratio_p50']:.3f} | {s['rms_ratio_p95']:.3f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate null distributions for energy_ratio vs highband_energy_peaks (many seeds).")
    p.add_argument("--output-dir", default="", help="Default: results/phase2/phase2D_energy_null_calibration_<tag>")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--timeout-sec", type=float, default=180.0)
    p.add_argument("--anchor", default="axis:x")
    p.add_argument("--target", default="magnitude")
    p.add_argument("--min-sep-sec", type=float, default=0.20)
    p.add_argument("--window-sec", type=float, default=0.30)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase2D_energy_null_calibration_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "invocations").mkdir(parents=True, exist_ok=True)

    methods = ["energy_ratio", "highband_energy_peaks"]
    records_by_method: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    failures: List[Dict[str, Any]] = []

    seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.seeds)))
    jobs: List[Tuple[str, int]] = [(m, s) for m in methods for s in seeds]

    with ThreadPoolExecutor(max_workers=int(args.jobs)) as ex:
        futs = []
        for method, seed in jobs:
            futs.append(
                ex.submit(
                    _run_one,
                    out_root=out_root,
                    method=method,
                    seed=int(seed),
                    anchor=str(args.anchor),
                    target=str(args.target),
                    min_sep_sec=float(args.min_sep_sec),
                    window_sec=float(args.window_sec),
                    timeout_sec=float(args.timeout_sec),
                )
            )
        for fut in as_completed(futs):
            r = fut.result()
            if r.get("status") == "ok":
                method = str(r.get("run_dir", "")).split("/invocations/")[-1].split("__", 1)[0]
                # robust: derive method from payload when possible
                if "metrics" in r and isinstance(r["metrics"], dict):
                    # find which method by scanning for a key in run_dir; fallback to reported method in job mapping
                    pass
            # We already know which method per future, so re-map by run_dir prefix.
            if r.get("status") == "ok" and isinstance(r.get("metrics"), dict):
                # run_dir: .../invocations/<method>__...
                run_dir = str(r.get("run_dir", ""))
                m = run_dir.split("/invocations/")[-1].split("__", 1)[0] if "/invocations/" in run_dir else ""
                if m in records_by_method:
                    records_by_method[m].append({k: float(v) for k, v in r["metrics"].items()})
                else:
                    failures.append(r)
            else:
                failures.append(r)

    summaries = [_summarize(m, records_by_method[m]) for m in methods]
    (out_root / "null_summary.json").write_text(json.dumps({"summaries": summaries, "failures": failures}, indent=2), encoding="utf-8")
    _write_md(
        out_root / "null_summary.md",
        summaries,
        meta={
            "output_dir": str(out_root),
            "anchor": str(args.anchor),
            "target": str(args.target),
            "min_sep_sec": float(args.min_sep_sec),
            "window_sec": float(args.window_sec),
            "seeds": f"{seeds[0]}..{seeds[-1]} (n={len(seeds)})",
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
