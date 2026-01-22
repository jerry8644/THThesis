#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if not VENV_PY.exists():
    raise RuntimeError("Cannot find venv python under .venv/ or venv/")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase2D refinement runner (grid search via repeated benchmark runs).")
    p.add_argument("--base-run-dir", required=True, help="Baseline run dir (contains analysis_todo.json).")
    p.add_argument("--output-dir", required=True, help="Refinement output dir.")
    p.add_argument("--anchors", nargs="+", default=["axis:x", "magnitude"])
    p.add_argument("--target", default="magnitude", choices=["axis:x", "axis:y", "axis:z", "magnitude"])
    p.add_argument("--min-sep-grid", nargs="+", type=float, default=[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    p.add_argument("--window-grid", nargs="+", type=float, default=[0.40, 0.50, 0.60])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--only-failed", action="store_true", help="Only refine methods that failed the baseline gate.")
    p.add_argument("--max-runs", type=int, default=0, help="If >0, cap total benchmark invocations.")
    return p.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _aggregate_controls(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    # rows are best_result "real/shuffled_*" dicts; we aggregate abs(control corr) and RMS ratio.
    ca = [_safe_float(r.get("corr_mean")) for r in rows if r.get("condition") == "shuffled_anchor"]
    ct = [_safe_float(r.get("corr_mean")) for r in rows if r.get("condition") == "shuffled_target"]
    real = next((r for r in rows if r.get("condition") == "real"), {})
    rms_real = _safe_float(real.get("template_rms_mean"))
    rms_ctrls = [_safe_float(r.get("template_rms_mean")) for r in rows if r.get("condition") in {"shuffled_anchor", "shuffled_target"}]
    rms_ctrl = float(sum(rms_ctrls) / len(rms_ctrls)) if rms_ctrls else float("nan")
    rms_ratio = (rms_real / rms_ctrl) if (rms_ctrl and rms_ctrl > 0 and rms_real == rms_real) else float("nan")
    return {
        "corr_real": _safe_float(real.get("corr_mean")),
        "ipi_ok": bool(real.get("ipi_monotonic_ok", False)),
        "ctrl_corr_anchor_abs_mean": float(sum(abs(v) for v in ca if v == v) / max(1, len([v for v in ca if v == v]))),
        "ctrl_corr_target_abs_mean": float(sum(abs(v) for v in ct if v == v) / max(1, len([v for v in ct if v == v]))),
        "rms_real": rms_real,
        "rms_ratio_real_over_ctrl": rms_ratio,
    }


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

    # If not only_failed: derive methods from baseline best_results.json
    methods: List[str]
    if args.only_failed:
        methods = failed_methods
    else:
        best_path = base_run / "best_results.json"
        if not best_path.exists():
            raise FileNotFoundError(f"Missing: {best_path}")
        best = _load_json(best_path)
        methods = sorted({item.get("method") for item in best if item.get("method")})

    run_count = 0
    results: List[Dict[str, Any]] = []

    for method in methods:
        for anchor in args.anchors:
            for min_sep in args.min_sep_grid:
                for window in args.window_grid:
                    # Evaluate multiple seeds to avoid a single control shuffle fluke.
                    seed_rows: List[Dict[str, Any]] = []
                    for seed in args.seeds:
                        run_dir = out_root / "invocations" / f"{method}__{anchor.replace(':','_')}__sep{min_sep:.2f}__win{window:.2f}__seed{seed}"
                        run_dir.mkdir(parents=True, exist_ok=True)
                        cmd = [
                            str(VENV_PY),
                            str(REPO_ROOT / "scripts" / "phase2d_event_proxy_benchmark.py"),
                            "--methods",
                            method,
                            "--anchors",
                            anchor,
                            "--target",
                            str(args.target),
                            "--min-sep-sec",
                            f"{min_sep:.2f}",
                            "--window-sec",
                            f"{window:.2f}",
                            "--seed",
                            str(int(seed)),
                            "--output-dir",
                            str(run_dir),
                        ]
                        log_path = run_dir / "run.log"
                        with log_path.open("w", encoding="utf-8") as f:
                            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
                        if proc.returncode != 0:
                            seed_rows.append({"seed": seed, "status": "error", "returncode": proc.returncode})
                            continue
                        # parse method/anchor best_result.json
                        best_file = run_dir / method / anchor.replace(":", "_") / "best_result.json"
                        if not best_file.exists():
                            seed_rows.append({"seed": seed, "status": "missing_best"})
                            continue
                        best_obj = _load_json(best_file)
                        # attach condition field so aggregators can work uniformly
                        def _tag(d: Any, condition: str) -> Dict[str, Any]:
                            if not isinstance(d, dict):
                                return {"condition": condition}
                            out = dict(d)
                            out["condition"] = condition
                            return out

                        pack = [
                            _tag(best_obj.get("real"), "real"),
                            _tag(best_obj.get("shuffled_anchor"), "shuffled_anchor"),
                            _tag(best_obj.get("shuffled_target"), "shuffled_target"),
                        ]
                        agg = _aggregate_controls(pack)
                        seed_rows.append({"seed": seed, "status": "ok", "best": best_obj, "agg": agg})

                        run_count += 1
                        if args.max_runs and run_count >= int(args.max_runs):
                            break
                    if args.max_runs and run_count >= int(args.max_runs):
                        break

                    # Aggregate across seeds: keep worst-case control correlations and best corr_real.
                    ok_rows = [r for r in seed_rows if r.get("status") == "ok"]
                    if not ok_rows:
                        results.append(
                            {
                                "method": method,
                                "anchor": anchor,
                                "min_sep_sec": float(min_sep),
                                "window_sec": float(window),
                                "status": "no_ok_runs",
                                "seeds": seed_rows,
                            }
                        )
                        continue
                    corr_real_vals = [_safe_float(r["agg"]["corr_real"]) for r in ok_rows]
                    ipi_ok_all = all(bool(r["agg"]["ipi_ok"]) for r in ok_rows)
                    ctrl_a = max((_safe_float(r["agg"]["ctrl_corr_anchor_abs_mean"]) for r in ok_rows), default=float("nan"))
                    ctrl_t = max((_safe_float(r["agg"]["ctrl_corr_target_abs_mean"]) for r in ok_rows), default=float("nan"))
                    rms_ratio_min = min((_safe_float(r["agg"]["rms_ratio_real_over_ctrl"]) for r in ok_rows), default=float("nan"))
                    results.append(
                        {
                            "method": method,
                            "anchor": anchor,
                            "min_sep_sec": float(min_sep),
                            "window_sec": float(window),
                            "corr_real_mean": float(sum(v for v in corr_real_vals if v == v) / max(1, len([v for v in corr_real_vals if v == v]))),
                            "corr_real_max": float(max((v for v in corr_real_vals if v == v), default=float("nan"))),
                            "ipi_ok_all_seeds": bool(ipi_ok_all),
                            "ctrl_corr_anchor_abs_max": float(ctrl_a),
                            "ctrl_corr_target_abs_max": float(ctrl_t),
                            "rms_ratio_min_over_seeds": float(rms_ratio_min),
                            "seeds": [{"seed": r.get("seed"), "status": r.get("status"), "agg": r.get("agg")} for r in seed_rows],
                        }
                    )

                if args.max_runs and run_count >= int(args.max_runs):
                    break
            if args.max_runs and run_count >= int(args.max_runs):
                break
        if args.max_runs and run_count >= int(args.max_runs):
            break

    (out_root / "refine_results.json").write_text(json.dumps(results, ensure_ascii=True, indent=2), encoding="utf-8")

    # Markdown overview: pick best config by corr_real_mean while controls small and ipi ok.
    md = [
        "# Phase2D Refinement Summary",
        "",
        f"- base_run: `{base_run}`",
        f"- target: `{args.target}`",
        f"- anchors: {', '.join(args.anchors)}",
        f"- min_sep_grid: {', '.join(f'{v:.2f}' for v in args.min_sep_grid)}",
        f"- window_grid: {', '.join(f'{v:.2f}' for v in args.window_grid)}",
        f"- seeds: {', '.join(str(s) for s in args.seeds)}",
        "",
        "Rows below show the best config found per (method, anchor) among tried grids, using a conservative gate:",
        "- require `ipi_ok_all_seeds=true`",
        "- minimize `ctrl_corr_*_abs_max`",
        "- keep `rms_ratio_min_over_seeds` high",
        "",
        "| method | anchor | best(min_sep,window) | corr_real_mean | ipi_ok_all | ctrl_anchor_abs_max | ctrl_target_abs_max | rms_ratio_min |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    # group by method+anchor
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in results:
        if r.get("status") == "no_ok_runs":
            continue
        key = (str(r["method"]), str(r["anchor"]))
        by_key.setdefault(key, []).append(r)

    for (method, anchor), rows in sorted(by_key.items()):
        # score: corr_real_mean - penalties for control, require ipi_ok_all
        best_row = None
        best_score = -1e18
        for r in rows:
            if not r.get("ipi_ok_all_seeds"):
                continue
            cr = _safe_float(r.get("corr_real_mean"))
            ca = _safe_float(r.get("ctrl_corr_anchor_abs_max"))
            ct = _safe_float(r.get("ctrl_corr_target_abs_max"))
            rr = _safe_float(r.get("rms_ratio_min_over_seeds"))
            score = cr - 0.5 * (ca + ct) + 0.05 * min(rr, 20.0)
            if score > best_score:
                best_score = score
                best_row = r
        if best_row is None:
            # fallback: best corr_real_mean even if ipi failed
            best_row = max(rows, key=lambda x: _safe_float(x.get("corr_real_mean")))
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


if __name__ == "__main__":
    main()

