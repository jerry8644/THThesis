#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Postprocess Phase2D benchmark outputs into a discussion-ready report.")
    p.add_argument("--run-dir", required=True, help="Benchmark run directory (contains best_results.json).")
    p.add_argument("--wait", action="store_true", help="Wait until best_results.json exists.")
    p.add_argument("--poll-sec", type=float, default=30.0)
    p.add_argument("--corr-threshold", type=float, default=0.50)
    p.add_argument("--ctrl-corr-max", type=float, default=0.20)
    p.add_argument("--rms-ratio-min", type=float, default=3.0)
    return p.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _decide_pass(
    real: Dict[str, Any],
    shuf_anchor: Dict[str, Any],
    shuf_target: Dict[str, Any],
    corr_threshold: float,
    ctrl_corr_max: float,
    rms_ratio_min: float,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    corr_real = _safe_float(real.get("corr_mean"))
    ipi_ok = bool(real.get("ipi_monotonic_ok"))
    corr_a = abs(_safe_float(shuf_anchor.get("corr_mean")))
    corr_t = abs(_safe_float(shuf_target.get("corr_mean")))
    rms_real = _safe_float(real.get("template_rms_mean"))
    rms_ctrl = float("nan")
    if shuf_anchor and shuf_target:
        rms_ctrl = float(
            (_safe_float(shuf_anchor.get("template_rms_mean")) + _safe_float(shuf_target.get("template_rms_mean")))
            / 2.0
        )
    rms_ratio = (rms_real / rms_ctrl) if (rms_ctrl and rms_ctrl > 0 and rms_real == rms_real) else float("nan")

    if not (corr_real == corr_real and corr_real >= corr_threshold):
        reasons.append(f"corr_mean(real) < {corr_threshold:.2f} or NaN")
    if not ipi_ok:
        reasons.append("IPI monotonicity failed (slow>normal>fast)")
    if not (corr_a == corr_a and corr_a <= ctrl_corr_max):
        reasons.append(f"control corr (shuffled_anchor) > {ctrl_corr_max:.2f} or NaN")
    if not (corr_t == corr_t and corr_t <= ctrl_corr_max):
        reasons.append(f"control corr (shuffled_target) > {ctrl_corr_max:.2f} or NaN")
    if not (rms_ratio == rms_ratio and rms_ratio >= rms_ratio_min):
        reasons.append(f"template RMS ratio (real/ctrl) < {rms_ratio_min:.1f} or NaN")
    return (len(reasons) == 0), reasons


def main() -> None:
    args = _parse_args()
    run_dir = Path(str(args.run_dir))
    best_path = run_dir / "best_results.json"
    if args.wait:
        while not best_path.exists():
            time.sleep(float(args.poll_sec))
    if not best_path.exists():
        raise FileNotFoundError(f"Missing: {best_path}")

    best = _load_json(best_path)
    rows: List[Dict[str, Any]] = []
    todo: List[Dict[str, Any]] = []

    for item in best:
        method = item.get("method")
        anchor = item.get("anchor")
        score = _safe_float(item.get("score"))
        real = item.get("real") or {}
        shuf_a = item.get("shuffled_anchor") or {}
        shuf_t = item.get("shuffled_target") or {}
        passed, reasons = _decide_pass(
            real,
            shuf_a,
            shuf_t,
            corr_threshold=float(args.corr_threshold),
            ctrl_corr_max=float(args.ctrl_corr_max),
            rms_ratio_min=float(args.rms_ratio_min),
        )
        row = {
            "method": method,
            "anchor": anchor,
            "score": score,
            "passed_gate": passed,
            "fail_reasons": reasons,
            "real": real,
            "shuffled_anchor": shuf_a,
            "shuffled_target": shuf_t,
            "best_params": item.get("best_params"),
        }
        rows.append(row)
        if not passed:
            todo.append(
                {
                    "method": method,
                    "anchor": anchor,
                    "best_params": item.get("best_params"),
                    "reasons": reasons,
                    "suggested_next": "parameter sweep or method-specific refinement (bandpass/window/definition)",
                }
            )

    rows_sorted = sorted(rows, key=lambda r: (not r["passed_gate"], -(r["score"] if r["score"] == r["score"] else -1e9)))
    (run_dir / "analysis_todo.json").write_text(json.dumps(todo, ensure_ascii=True, indent=2), encoding="utf-8")

    md = [
        "# Phase2D Benchmark: Gate Report",
        "",
        f"- run_dir: `{run_dir}`",
        f"- gate thresholds: corr_mean(real)≥{float(args.corr_threshold):.2f}, |corr(control)|≤{float(args.ctrl_corr_max):.2f}, RMS ratio≥{float(args.rms_ratio_min):.1f}, IPI monotonic OK",
        "",
        "## Ranked summary (pass first, then by score)",
        "| method | anchor | passed | score | corr(real) | ipi_ok | corr(shuf_anchor) | corr(shuf_target) | rms(real) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows_sorted:
        real = r["real"] or {}
        sa = r["shuffled_anchor"] or {}
        st = r["shuffled_target"] or {}
        md.append(
            "| {m} | {a} | {p} | {s:.3f} | {cr:.3f} | {io} | {ca:.3f} | {ct:.3f} | {rms:.6f} |".format(
                m=r["method"],
                a=r["anchor"],
                p="PASS" if r["passed_gate"] else "FAIL",
                s=float(r["score"]) if (r["score"] == r["score"]) else float("nan"),
                cr=_safe_float(real.get("corr_mean")),
                io=str(bool(real.get("ipi_monotonic_ok"))),
                ca=_safe_float(sa.get("corr_mean")),
                ct=_safe_float(st.get("corr_mean")),
                rms=_safe_float(real.get("template_rms_mean")),
            )
        )
        if not r["passed_gate"]:
            md.append(f"- FAIL `{r['method']}` / `{r['anchor']}`: " + "; ".join(r["fail_reasons"]))

    md.append("")
    md.append("## Next actions (auto-generated)")
    if todo:
        md.append(f"- `{run_dir / 'analysis_todo.json'}` lists methods that failed the gate and why.")
    else:
        md.append("- All evaluated method/anchor pairs passed the gate thresholds.")

    (run_dir / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

