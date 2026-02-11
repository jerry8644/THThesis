#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2), encoding="utf-8")


def _parse_refine_summary_controls(path: Path) -> List[Dict[str, Any]]:
    """
    Parse rows from refine_summary_controls.md:
    | method | anchor | best(min_sep,window) | corr_real_mean | ipi_ok_all | ctrl_any_abs_max | ctrl_random_abs_max | ... | rms_ratio_min |
    """
    rows: List[Dict[str, Any]] = []
    for ln in _read_text(path).splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.strip().strip("|").split("|")]
        if len(parts) < 10:
            continue
        if parts[0] in {"method", "---"}:
            continue
        method = parts[0]
        anchor = parts[1]
        best = parts[2].strip()
        try:
            sep_s, win_s = best.strip("()").split(",", 1)
            min_sep = float(sep_s)
            window = float(win_s)
        except Exception:
            min_sep = float("nan")
            window = float("nan")
        try:
            corr_real_mean = float(parts[3])
        except Exception:
            corr_real_mean = float("nan")
        ipi_ok_all = parts[4].lower() == "true"
        try:
            ctrl_random_abs_max = float(parts[6])
        except Exception:
            ctrl_random_abs_max = float("nan")
        try:
            rms_ratio_min = float(parts[9])
        except Exception:
            rms_ratio_min = float("nan")

        rows.append(
            {
                "method": method,
                "anchor": anchor,
                "min_sep_sec": min_sep,
                "window_sec": window,
                "corr_real_mean": corr_real_mean,
                "ipi_ok_all": ipi_ok_all,
                "ctrl_random_abs_max": ctrl_random_abs_max,
                "rms_ratio_min": rms_ratio_min,
            }
        )
    return rows


def _select_candidates(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Conservative "promising" filter: same as our Phase2D basic gate.
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not (r["corr_real_mean"] == r["corr_real_mean"] and r["corr_real_mean"] >= 0.50):
            continue
        if not (r["rms_ratio_min"] == r["rms_ratio_min"] and r["rms_ratio_min"] >= 3.0):
            continue
        if not (r["min_sep_sec"] == r["min_sep_sec"] and r["window_sec"] == r["window_sec"]):
            continue
        if not bool(r.get("allow_ipi_fail", False)) and not bool(r["ipi_ok_all"]):
            continue
        out.append(r)
    return out


@dataclass(frozen=True)
class Job:
    method: str
    anchor: str
    min_sep_sec: float
    window_sec: float
    seed: int
    out_dir: Path


def _job_dir(root: Path, job: Job) -> Path:
    return (
        root
        / "invocations"
        / f"{job.method}__{job.anchor.replace(':','_')}__sep{job.min_sep_sec:.2f}__win{job.window_sec:.2f}__seed{job.seed:03d}"
    )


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


def _run_one(job: Job, target: str, timeout_sec: float) -> Dict[str, Any]:
    run_dir = _job_dir(job.out_dir, job)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / job.method / job.anchor.replace(":", "_") / "best_result.json"
    metrics_path = run_dir / "metrics.json"

    if metrics_path.exists():
        try:
            return {"status": "cached", "metrics": json.loads(metrics_path.read_text(encoding="utf-8"))}
        except Exception:
            pass

    if not best_path.exists():
        cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_benchmark.py"),
            "--methods",
            job.method,
            "--anchors",
            job.anchor,
            "--target",
            str(target),
            "--controls",
            "real",
            "random_events",
            "--min-sep-sec",
            f"{job.min_sep_sec:.2f}",
            "--window-sec",
            f"{job.window_sec:.2f}",
            "--seed",
            str(int(job.seed)),
            "--output-dir",
            str(run_dir),
        ]
        log_path = run_dir / "run.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=f, stderr=subprocess.STDOUT, timeout=float(timeout_sec), check=False)
        if proc.returncode != 0:
            return {"status": "error", "returncode": int(proc.returncode), "run_dir": str(run_dir)}

    if not best_path.exists():
        return {"status": "missing_best", "run_dir": str(run_dir)}

    best_obj = json.loads(best_path.read_text(encoding="utf-8"))
    metrics = _extract_metrics(best_obj)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    return {"status": "ok", "metrics": metrics, "run_dir": str(run_dir)}


def _percentile(values: List[float], q: float) -> float:
    vals = sorted([float(v) for v in values if v == v])
    if not vals:
        return float("nan")
    idx = int(round((q / 100.0) * (len(vals) - 1)))
    idx = max(0, min(len(vals) - 1, idx))
    return float(vals[idx])


def _summarize(method: str, anchor: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    corr_rnd = [float(r["corr_random_abs"]) for r in records]
    ratio = [float(r["rms_ratio"]) for r in records]
    corr_real = [float(r["corr_real"]) for r in records]
    ipi_ok = [float(r["ipi_ok"]) for r in records]
    return {
        "method": method,
        "anchor": anchor,
        "n": len(records),
        "corr_real_mean": float(sum(corr_real) / len(corr_real)) if corr_real else float("nan"),
        "ipi_ok_rate": float(sum(ipi_ok) / len(ipi_ok)) if ipi_ok else float("nan"),
        "corr_random_abs_p95": _percentile(corr_rnd, 95.0),
        "corr_random_abs_p99": _percentile(corr_rnd, 99.0),
        "rms_ratio_p05": _percentile(ratio, 5.0),
        "rms_ratio_p50": _percentile(ratio, 50.0),
        "rms_ratio_p95": _percentile(ratio, 95.0),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D: calibrate thresholds using random-events null distributions (many seeds).")
    p.add_argument(
        "--input-summary",
        default="results/phase2/phase2D_random_only_fullscan_20260122_1/refine_summary_controls.md",
        help="Path to refine_summary_controls.md",
    )
    p.add_argument("--output-dir", default="", help="Output root dir (default auto-tagged under results/phase2/phase2D_null_calibration)")
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--methods", nargs="*", default=[], help="If set, only include these methods from the summary.")
    p.add_argument("--anchors", nargs="*", default=[], help="If set, only include these anchors from the summary.")
    p.add_argument("--allow-ipi-fail", action="store_true", help="Include candidates even if ipi_ok_all=false (for ablations/diagnostics).")
    p.add_argument("--num-seeds", type=int, default=30)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--timeout-sec", type=float, default=120.0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    summary_path = REPO_ROOT / str(args.input_summary)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing: {summary_path}")

    out_root = (
        Path(str(args.output_dir))
        if args.output_dir
        else (REPO_ROOT / "results" / "phase2" / "phase2D_null_calibration" / _now_tag())
    )
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "invocations").mkdir(parents=True, exist_ok=True)

    rows = _parse_refine_summary_controls(summary_path)
    allow_ipi_fail = bool(args.allow_ipi_fail)

    # Optional filtering (for targeted calibration runs).
    if args.methods:
        want = {m.strip() for m in args.methods if m.strip()}
        rows = [r for r in rows if r.get("method") in want]
    if args.anchors:
        want = {a.strip() for a in args.anchors if a.strip()}
        rows = [r for r in rows if r.get("anchor") in want]

    if allow_ipi_fail:
        for r in rows:
            r["allow_ipi_fail"] = True
    candidates = _select_candidates(rows)
    _write_json(out_root / "candidates.json", candidates)

    seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.num_seeds)))
    jobs: List[Job] = []
    for c in candidates:
        for seed in seeds:
            jobs.append(
                Job(
                    method=str(c["method"]),
                    anchor=str(c["anchor"]),
                    min_sep_sec=float(c["min_sep_sec"]),
                    window_sec=float(c["window_sec"]),
                    seed=int(seed),
                    out_dir=out_root,
                )
            )

    progress_path = out_root / "progress.jsonl"
    started = time.time()
    done = 0

    results: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(_run_one, j, str(args.target), float(args.timeout_sec)): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"status": "exception", "error": str(e)}
            done += 1
            progress_path.open("a", encoding="utf-8").write(
                json.dumps(
                    {
                        "method": j.method,
                        "anchor": j.anchor,
                        "seed": j.seed,
                        "status": res.get("status"),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            if res.get("status") == "ok":
                key = (j.method, j.anchor)
                results.setdefault(key, []).append(res["metrics"])
            if done % 50 == 0:
                elapsed = time.time() - started
                print(f"[null-cal] {done}/{len(jobs)} done elapsed_sec={elapsed:.1f}")

    summaries: List[Dict[str, Any]] = []
    for (method, anchor), recs in sorted(results.items()):
        summaries.append(_summarize(method, anchor, recs))
    _write_json(out_root / "null_summary.json", summaries)

    # Write a compact markdown.
    md = [
        "# Phase2D Null Calibration (random_events)",
        "",
        f"- source summary: `{summary_path}`",
        f"- output_dir: `{out_root}`",
        f"- target: `{args.target}`",
        f"- seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)})",
        "",
        "This report summarizes the distribution of random-events alignment for each promising method/anchor pair.",
        "",
        "| method | anchor | n | corr_random_abs_p95 | corr_random_abs_p99 | rms_ratio_p05 | rms_ratio_p50 | rms_ratio_p95 | ipi_ok_rate | corr_real_mean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        md.append(
            "| {m} | {a} | {n} | {c95:.3f} | {c99:.3f} | {r05:.2f} | {r50:.2f} | {r95:.2f} | {ipi:.2f} | {cr:.3f} |".format(
                m=s["method"],
                a=s["anchor"],
                n=int(s["n"]),
                c95=_safe_float(s.get("corr_random_abs_p95")),
                c99=_safe_float(s.get("corr_random_abs_p99")),
                r05=_safe_float(s.get("rms_ratio_p05")),
                r50=_safe_float(s.get("rms_ratio_p50")),
                r95=_safe_float(s.get("rms_ratio_p95")),
                ipi=_safe_float(s.get("ipi_ok_rate")),
                cr=_safe_float(s.get("corr_real_mean")),
            )
        )
    (out_root / "null_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
