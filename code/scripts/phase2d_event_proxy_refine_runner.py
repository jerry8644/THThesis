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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if not VENV_PY.exists():
    raise RuntimeError("Cannot find venv python under .venv/ or venv/")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D refinement runner (resume-safe, parallel).")
    p.add_argument("--base-run-dir", required=True, help="Baseline run dir (contains analysis_todo.json).")
    p.add_argument("--output-dir", required=True, help="Refinement output dir.")
    p.add_argument("--methods", nargs="+", default=[], help="If set, only run these methods (overrides baseline list).")
    p.add_argument(
        "--pairs",
        nargs="+",
        default=[],
        help="If set, only run these method/anchor pairs. Format: method@anchor (e.g., hilbert_phase@magnitude).",
    )
    p.add_argument("--anchors", nargs="+", default=["axis:x", "magnitude"])
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--min-sep-grid", nargs="+", type=float, default=[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    p.add_argument("--window-grid", nargs="+", type=float, default=[0.40, 0.50, 0.60])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--controls",
        nargs="+",
        default=["real", "shuffled_anchor", "shuffled_target"],
        help="Controls to pass to phase2d_event_proxy_benchmark.py (affects negative-control rigor and runtime).",
    )
    p.add_argument("--only-failed", action="store_true", help="Only refine methods that failed the baseline gate.")
    p.add_argument("--max-runs", type=int, default=0, help="If >0, cap NEW invocations (does not count cached).")
    p.add_argument("--jobs", type=int, default=0, help="Parallel workers (0=auto).")
    return p.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v == v]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _auto_jobs(requested: int) -> int:
    if requested and requested > 0:
        return int(requested)
    ncpu = os.cpu_count() or 4
    return max(1, min(10, ncpu - 2))


def _aggregate_controls(best_obj: Dict[str, Any]) -> Dict[str, float]:
    def _dict(x: Any) -> Dict[str, Any]:
        return x if isinstance(x, dict) else {}

    real = _dict(best_obj.get("real"))

    controls: Dict[str, Dict[str, Any]] = {}
    raw_controls = best_obj.get("controls")
    if isinstance(raw_controls, dict):
        for k, v in raw_controls.items():
            if isinstance(v, dict):
                controls[str(k)] = v
    # Back-compat: include legacy keys if present.
    sa = _dict(best_obj.get("shuffled_anchor"))
    st = _dict(best_obj.get("shuffled_target"))
    if sa:
        controls.setdefault("shuffled_anchor", sa)
    if st:
        controls.setdefault("shuffled_target", st)

    corr_real = _safe_float(real.get("corr_mean"))
    ipi_ok = bool(real.get("ipi_monotonic_ok", False))
    all_ctrl_corrs = [abs(_safe_float(v.get("corr_mean"))) for v in controls.values()]
    all_ctrl_corrs = [v for v in all_ctrl_corrs if v == v]
    ctrl_any = float(max(all_ctrl_corrs)) if all_ctrl_corrs else float("nan")

    random_payload = controls.get("random_events")
    ctrl_random = abs(_safe_float(random_payload.get("corr_mean"))) if isinstance(random_payload, dict) else float("nan")

    anchor_ctrls = [abs(_safe_float(v.get("corr_mean"))) for k, v in controls.items() if "anchor" in str(k)]
    target_ctrls = [abs(_safe_float(v.get("corr_mean"))) for k, v in controls.items() if "target" in str(k)]
    anchor_ctrls = [v for v in anchor_ctrls if v == v]
    target_ctrls = [v for v in target_ctrls if v == v]
    ctrl_a = float(max(anchor_ctrls)) if anchor_ctrls else float("nan")
    ctrl_t = float(max(target_ctrls)) if target_ctrls else float("nan")

    rms_real = _safe_float(real.get("template_rms_mean"))
    ctrl_rms = [_safe_float(v.get("template_rms_mean")) for v in controls.values()]
    ctrl_rms = [v for v in ctrl_rms if v == v]
    rms_ctrl = float(sum(ctrl_rms) / len(ctrl_rms)) if ctrl_rms else float("nan")
    rms_ratio = (rms_real / rms_ctrl) if (rms_ctrl and rms_ctrl > 0 and rms_real == rms_real) else float("nan")

    return {
        "corr_real": corr_real,
        "ipi_ok": ipi_ok,
        "ctrl_corr_any_abs": ctrl_any,
        "ctrl_corr_random_abs": ctrl_random,
        "ctrl_corr_anchor_abs": ctrl_a,
        "ctrl_corr_target_abs": ctrl_t,
        "rms_real": rms_real,
        "rms_ratio_real_over_ctrl": rms_ratio,
    }


@dataclass(frozen=True)
class Invocation:
    method: str
    anchor: str
    min_sep_sec: float
    window_sec: float
    seed: int
    run_dir: Path


def _invocation_dir(out_root: Path, method: str, anchor: str, min_sep: float, window: float, seed: int) -> Path:
    return (
        out_root
        / "invocations"
        / f"{method}__{anchor.replace(':','_')}__sep{min_sep:.2f}__win{window:.2f}__seed{seed}"
    )


def _best_result_path(inv: Invocation) -> Path:
    return inv.run_dir / inv.method / inv.anchor.replace(":", "_") / "best_result.json"


def _ensure_invocation(inv: Invocation, target: str, controls: List[str]) -> Dict[str, Any]:
    inv.run_dir.mkdir(parents=True, exist_ok=True)
    agg_path = inv.run_dir / "agg.json"
    if agg_path.exists():
        try:
            cached = _load_json(agg_path)
            # If schema evolved, rebuild agg from best_result.json without rerunning the benchmark.
            if isinstance(cached, dict) and "ctrl_corr_any_abs" in cached and "ctrl_corr_random_abs" in cached:
                return {"status": "cached", "agg": cached}
        except Exception:
            pass

    best_path = _best_result_path(inv)
    if not best_path.exists():
        cmd = [
            str(VENV_PY),
            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_benchmark.py"),
            "--methods",
            inv.method,
            "--anchors",
            inv.anchor,
            "--target",
            str(target),
            "--controls",
            *[c for c in controls if c],
            "--min-sep-sec",
            f"{inv.min_sep_sec:.2f}",
            "--window-sec",
            f"{inv.window_sec:.2f}",
            "--seed",
            str(int(inv.seed)),
            "--output-dir",
            str(inv.run_dir),
        ]
        log_path = inv.run_dir / "run.log"
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            return {"status": "error", "returncode": int(proc.returncode)}

    if not best_path.exists():
        return {"status": "missing_best"}

    best_obj = _load_json(best_path)
    agg = _aggregate_controls(best_obj)
    agg_path.write_text(json.dumps(agg, ensure_ascii=True, indent=2), encoding="utf-8")
    return {"status": "ok", "agg": agg}


def main() -> None:
    args = _parse_args()
    base_run = Path(str(args.base_run_dir))
    out_root = Path(str(args.output_dir))
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "invocations").mkdir(parents=True, exist_ok=True)

    todo_path = base_run / "analysis_todo.json"
    if not todo_path.exists():
        raise FileNotFoundError(f"Missing: {todo_path}")
    todo = _load_json(todo_path)
    failed_methods = sorted({t["method"] for t in todo if "method" in t})

    methods: List[str]
    if args.methods:
        methods = [m for m in args.methods if m]
    elif args.only_failed:
        methods = failed_methods
    else:
        best_path = base_run / "best_results.json"
        if not best_path.exists():
            raise FileNotFoundError(f"Missing: {best_path}")
        best = _load_json(best_path)
        methods = sorted({item.get("method") for item in best if item.get("method")})

    pairs: List[Tuple[str, str]] = []
    if args.pairs:
        for p in args.pairs:
            if "@" not in p:
                continue
            m, a = p.split("@", 1)
            m = m.strip()
            a = a.strip()
            if m and a:
                pairs.append((m, a))
    pair_set = set(pairs)

    invocations: List[Invocation] = []
    for method in methods:
        for anchor in args.anchors:
            if pair_set and (str(method), str(anchor)) not in pair_set:
                continue
            for min_sep in args.min_sep_grid:
                for window in args.window_grid:
                    for seed in args.seeds:
                        run_dir = _invocation_dir(out_root, str(method), str(anchor), float(min_sep), float(window), int(seed))
                        invocations.append(
                            Invocation(
                                method=str(method),
                                anchor=str(anchor),
                                min_sep_sec=float(min_sep),
                                window_sec=float(window),
                                seed=int(seed),
                                run_dir=run_dir,
                            )
                        )

    # Cap NEW work only
    if int(args.max_runs) > 0:
        remaining = int(args.max_runs)
        capped: List[Invocation] = []
        for inv in invocations:
            if (inv.run_dir / "agg.json").exists():
                capped.append(inv)
                continue
            if remaining <= 0:
                continue
            capped.append(inv)
            remaining -= 1
        invocations = capped

    jobs = _auto_jobs(int(args.jobs))
    progress_path = out_root / "progress.jsonl"
    started = time.time()
    done = 0

    controls = [c.strip() for c in (args.controls or []) if c.strip()]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(_ensure_invocation, inv, str(args.target), controls): inv for inv in invocations}
        for fut in as_completed(futs):
            inv = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"status": "exception", "error": str(e)}
            done += 1
            progress_path.open("a", encoding="utf-8").write(
                json.dumps(
                    {
                        "method": inv.method,
                        "anchor": inv.anchor,
                        "min_sep_sec": inv.min_sep_sec,
                        "window_sec": inv.window_sec,
                        "seed": inv.seed,
                        "status": res.get("status"),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            if done % 200 == 0:
                elapsed = time.time() - started
                print(f"[refine] {done}/{len(invocations)} done (jobs={jobs}) elapsed_sec={elapsed:.1f}")

    # Aggregate per config (method, anchor, min_sep, window)
    by_key: Dict[Tuple[str, str, float, float], List[Tuple[int, Dict[str, Any]]]] = {}
    for inv in invocations:
        agg_path = inv.run_dir / "agg.json"
        if not agg_path.exists():
            continue
        agg = _load_json(agg_path)
        by_key.setdefault((inv.method, inv.anchor, inv.min_sep_sec, inv.window_sec), []).append((inv.seed, agg))

    refine_rows: List[Dict[str, Any]] = []
    for (method, anchor, min_sep, window), items in sorted(by_key.items()):
        corr_real_vals = [_safe_float(a.get("corr_real")) for _, a in items]
        ipi_ok_all = all(bool(a.get("ipi_ok")) for _, a in items)
        ctrl_any = max((_safe_float(a.get("ctrl_corr_any_abs")) for _, a in items), default=float("nan"))
        ctrl_random = max((_safe_float(a.get("ctrl_corr_random_abs")) for _, a in items), default=float("nan"))
        ctrl_a = max((_safe_float(a.get("ctrl_corr_anchor_abs")) for _, a in items), default=float("nan"))
        ctrl_t = max((_safe_float(a.get("ctrl_corr_target_abs")) for _, a in items), default=float("nan"))
        rms_ratio_min = min((_safe_float(a.get("rms_ratio_real_over_ctrl")) for _, a in items), default=float("nan"))
        refine_rows.append(
            {
                "method": method,
                "anchor": anchor,
                "min_sep_sec": float(min_sep),
                "window_sec": float(window),
                "corr_real_mean": _mean(corr_real_vals),
                "corr_real_max": float(max((v for v in corr_real_vals if v == v), default=float("nan"))),
                "ipi_ok_all_seeds": bool(ipi_ok_all),
                "ctrl_corr_any_abs_max": float(ctrl_any),
                "ctrl_corr_random_abs_max": float(ctrl_random),
                "ctrl_corr_anchor_abs_max": float(ctrl_a),
                "ctrl_corr_target_abs_max": float(ctrl_t),
                "rms_ratio_min_over_seeds": float(rms_ratio_min),
                "seeds": [{"seed": seed, "agg": agg} for seed, agg in sorted(items)],
            }
        )

    (out_root / "refine_results.json").write_text(json.dumps(refine_rows, ensure_ascii=True, indent=2), encoding="utf-8")

    # Pick best config per (method, anchor)
    md = [
        "# Phase2D Refinement Summary",
        "",
        f"- base_run: `{base_run}`",
        f"- target: `{args.target}`",
        f"- anchors: {', '.join(args.anchors)}",
        f"- jobs: {jobs}",
        f"- min_sep_grid: {', '.join(f'{v:.2f}' for v in args.min_sep_grid)}",
        f"- window_grid: {', '.join(f'{v:.2f}' for v in args.window_grid)}",
        f"- seeds: {', '.join(str(s) for s in args.seeds)}",
        "",
        "| method | anchor | best(min_sep,window) | corr_real_mean | ipi_ok_all | ctrl_anchor_abs_max | ctrl_target_abs_max | rms_ratio_min |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in refine_rows:
        grouped.setdefault((str(r["method"]), str(r["anchor"])), []).append(r)

    for (method, anchor), rows in sorted(grouped.items()):
        # prefer ipi_ok_all_seeds then maximize corr_real_mean while minimizing control corr
        best_row: Optional[Dict[str, Any]] = None
        best_score = -1e18
        for r in rows:
            if not bool(r.get("ipi_ok_all_seeds")):
                continue
            cr = _safe_float(r.get("corr_real_mean"))
            ca = _safe_float(r.get("ctrl_corr_anchor_abs_max"))
            ct = _safe_float(r.get("ctrl_corr_target_abs_max"))
            rr = _safe_float(r.get("rms_ratio_min_over_seeds"))
            score = cr - 0.5 * (ca + ct) + 0.05 * min(rr, 20.0)
            if score > best_score:
                best_score = score
                best_row = r
        if best_row is None and rows:
            best_row = max(rows, key=lambda x: _safe_float(x.get("corr_real_mean")))

        if not best_row:
            continue
        md.append(
            "| {m} | {a} | ({sep:.2f},{win:.2f}) | {cr:.3f} | {ipi} | {ca:.3f} | {ct:.3f} | {rr:.2f} |".format(
                m=method,
                a=anchor,
                sep=float(best_row["min_sep_sec"]),
                win=float(best_row["window_sec"]),
                cr=_safe_float(best_row.get("corr_real_mean")),
                ipi=str(bool(best_row.get("ipi_ok_all_seeds"))),
                ca=_safe_float(best_row.get("ctrl_corr_anchor_abs_max")),
                ct=_safe_float(best_row.get("ctrl_corr_target_abs_max")),
                rr=_safe_float(best_row.get("rms_ratio_min_over_seeds")),
            )
        )

    (out_root / "refine_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    md2 = [
        "# Phase2D Refinement Summary (Controls)",
        "",
        f"- base_run: `{base_run}`",
        f"- target: `{args.target}`",
        f"- controls: {', '.join(controls) if controls else '(default)'}",
        "",
        "| method | anchor | best(min_sep,window) | corr_real_mean | ipi_ok_all | ctrl_any_abs_max | ctrl_random_abs_max | ctrl_anchor_abs_max | ctrl_target_abs_max | rms_ratio_min |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (method, anchor), rows in sorted(grouped.items()):
        best_row: Optional[Dict[str, Any]] = None
        best_score = -1e18
        for r in rows:
            if not bool(r.get("ipi_ok_all_seeds")):
                continue
            cr = _safe_float(r.get("corr_real_mean"))
            ca = _safe_float(r.get("ctrl_corr_anchor_abs_max"))
            ct = _safe_float(r.get("ctrl_corr_target_abs_max"))
            rr = _safe_float(r.get("rms_ratio_min_over_seeds"))
            score = cr - 0.5 * (ca + ct) + 0.05 * min(rr, 20.0)
            if score > best_score:
                best_score = score
                best_row = r
        if best_row is None and rows:
            best_row = max(rows, key=lambda x: _safe_float(x.get("corr_real_mean")))
        if not best_row:
            continue
        md2.append(
            "| {m} | {a} | ({sep:.2f},{win:.2f}) | {cr:.3f} | {ipi} | {cany:.3f} | {crnd:.3f} | {ca:.3f} | {ct:.3f} | {rr:.2f} |".format(
                m=method,
                a=anchor,
                sep=float(best_row["min_sep_sec"]),
                win=float(best_row["window_sec"]),
                cr=_safe_float(best_row.get("corr_real_mean")),
                ipi=str(bool(best_row.get("ipi_ok_all_seeds"))),
                cany=_safe_float(best_row.get("ctrl_corr_any_abs_max")),
                crnd=_safe_float(best_row.get("ctrl_corr_random_abs_max")),
                ca=_safe_float(best_row.get("ctrl_corr_anchor_abs_max")),
                ct=_safe_float(best_row.get("ctrl_corr_target_abs_max")),
                rr=_safe_float(best_row.get("rms_ratio_min_over_seeds")),
            )
        )
    (out_root / "refine_summary_controls.md").write_text("\n".join(md2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
