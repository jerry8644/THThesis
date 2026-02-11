#!/usr/bin/env python3
"""Sensitivity analysis on refinement parameters (min_sep_sec, smooth_sec).

Sweeps a grid of (min_sep_sec, smooth_sec) values and for each combination:
  1. Loads the trained logreg model and applies it to an explicitly selected dataset set
     (fail-fast: must provide --manifest / --dataset-glob / --dataset-prefix; avoids accidental inclusion).
  2. Computes per-speed templates and cross-speed template correlations.
  3. Computes IPI statistics (mean, CV) per speed.
  4. Checks IPI monotonicity (slow > normal > fast).

Outputs:
  - param_sweep_results.json   -- full result dicts
  - param_sweep_summary.csv    -- tabular summary
  - README.md                  -- markdown report with key findings
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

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
# Reuse helpers from phase3_refine_logreg_events
# ---------------------------------------------------------------------------
from scripts.phase3_refine_logreg_events import (  # noqa: E402
    _corr,
    _events_from_probs,
    _events_from_probs_thresholded,
    _load_scaler,
    _load_weights,
    _sigmoid,
    _smooth_moving_average,
    _template_mean,
    _window_matrix,
)
from scripts._dataset_selection import dataset_keys_to_csv_paths, select_datasets  # noqa: E402


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _parse_float_list(s: str) -> List[float]:
    """Parse a comma-separated string into a list of floats."""
    return [float(x.strip()) for x in s.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sensitivity sweep over refinement parameters (min_sep_sec, smooth_sec).",
    )
    p.add_argument(
        "--model-dir",
        required=True,
        help="Path to trained model directory (scaler.npz + weights.npy + bias.txt)",
    )
    p.add_argument(
        "--signal",
        default="magnitude",
        choices=["axis:x", "axis:y", "axis:z", "magnitude"],
    )
    p.add_argument("--half-window-sec", type=float, default=0.30)
    p.add_argument(
        "--manifest",
        default="",
        help=(
            "Path to a datasets manifest CSV (with dataset_key column). "
            "If provided, ONLY those datasets are swept. "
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
    p.add_argument(
        "--min-sep-list",
        default="0.30,0.35,0.40,0.45,0.50",
        help="Comma-separated min_sep_sec values to sweep (default: 0.30,0.35,0.40,0.45,0.50)",
    )
    p.add_argument(
        "--smooth-list",
        default="0.00,0.03,0.05,0.08",
        help="Comma-separated smooth_sec values to sweep (default: 0.00,0.03,0.05,0.08)",
    )
    p.add_argument("--template-window-sec", type=float, default=0.30)
    p.add_argument(
        "--eval-data-dir",
        default="",
        help=(
            "Optional separate evaluation data directory (e.g. "
            "data/public_datasets/clinical_gait/converted). "
            "If provided, the sweep selects parameters on pilot data "
            "and reports independent evaluation on this directory, "
            "avoiding circular evaluation."
        ),
    )
    p.add_argument(
        "--output-dir",
        default="",
        help="Output directory (default: results/phase3/phase3_refine_param_sweep_<timestamp>)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Core sweep logic
# ---------------------------------------------------------------------------


def _run_single_combo(
    *,
    min_sep_sec: float,
    smooth_sec: float,
    csv_paths: List[Path],
    data_root: Path,
    mu: np.ndarray,
    sd: np.ndarray,
    w: np.ndarray,
    b: float,
    signal: str,
    half_window_sec: float,
    template_window_sec: float,
) -> Dict[str, Any]:
    """Run the model on all datasets for one (min_sep_sec, smooth_sec) pair.

    Returns a dict with summary metrics.
    """
    templates_by_speed: Dict[str, List[np.ndarray]] = {}
    ipi_by_speed: Dict[str, List[float]] = {}
    event_counts: Dict[str, int] = {}
    total_events = 0

    for csv_path in csv_paths:
        dataset = str(csv_path.parent.relative_to(data_root))
        speed = _speed_from_dataset(dataset)
        t, sig = _load_signal(csv_path, signal)
        fs = _sampling_rate(t)
        half = int(round(float(half_window_sec) * float(fs)))
        X = _window_matrix(sig.astype(float), half=half)

        if half > 0 and len(t) > 2 * half:
            sl = slice(half, len(t) - half)
            X = X[sl]
            t_use = t[sl]
            sig_use = sig[sl]
        else:
            continue

        X = (X - mu) / sd
        p = _sigmoid(X @ w + b)

        # Apply smoothing
        if smooth_sec > 0:
            k = int(round(smooth_sec * float(fs)))
            p = _smooth_moving_average(p, k=max(1, k))

        # Peak-picking
        ev_idxs = _events_from_probs(t_use, p, fs=fs, min_sep_sec=min_sep_sec)

        # Template
        tmpl = _template_mean(
            t_use, sig_use.astype(float), ev_idxs, fs=fs, window_sec=template_window_sec
        )
        if isinstance(tmpl, tuple):
            tmpl = tmpl[0]  # some versions return (template, score)
        if hasattr(tmpl, "size") and tmpl.size > 0:
            templates_by_speed.setdefault(speed, []).append(tmpl)

        # IPI
        if len(ev_idxs) >= 2:
            ipi = np.diff(t_use[ev_idxs].astype(float))
            ipi_by_speed.setdefault(speed, []).extend(ipi.tolist())

        n_ev = int(len(ev_idxs))
        event_counts[dataset] = n_ev
        total_events += n_ev

    # ------------------------------------------------------------------
    # Per-speed template correlation
    # ------------------------------------------------------------------
    speed_templates: Dict[str, np.ndarray] = {}
    for spd, tmpls in templates_by_speed.items():
        if tmpls:
            speed_templates[spd] = np.mean(np.vstack(tmpls), axis=0)

    ordered = ["slow", "normal", "fast"]
    corr_pairs: List[Dict[str, Any]] = []
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            a = speed_templates.get(ordered[i], np.array([], dtype=float))
            b2 = speed_templates.get(ordered[j], np.array([], dtype=float))
            corr_pairs.append({"a": ordered[i], "b": ordered[j], "corr": _corr(a, b2)})

    corr_vals = [cp["corr"] for cp in corr_pairs if np.isfinite(cp["corr"])]
    corr_mean = float(np.mean(corr_vals)) if corr_vals else float("nan")

    # ------------------------------------------------------------------
    # IPI statistics per speed
    # ------------------------------------------------------------------
    ipi_stats: Dict[str, Dict[str, float]] = {}
    for spd in ordered:
        vals = ipi_by_speed.get(spd, [])
        if vals:
            arr = np.asarray(vals, dtype=float)
            m = float(np.mean(arr))
            s = float(np.std(arr))
            cv = s / m if m > 0 else float("nan")
            ipi_stats[spd] = {"mean": m, "std": s, "cv": cv, "count": len(vals)}
        else:
            ipi_stats[spd] = {
                "mean": float("nan"),
                "std": float("nan"),
                "cv": float("nan"),
                "count": 0,
            }

    # ------------------------------------------------------------------
    # IPI monotonicity: slow > normal > fast
    # ------------------------------------------------------------------
    ipi_means = {spd: ipi_stats[spd]["mean"] for spd in ordered}
    mono_ok = True
    for k in range(len(ordered) - 1):
        a_mean = ipi_means[ordered[k]]
        b_mean = ipi_means[ordered[k + 1]]
        if not (np.isfinite(a_mean) and np.isfinite(b_mean)):
            mono_ok = False
            break
        if a_mean <= b_mean:
            mono_ok = False
            break

    # Aggregate IPI CV
    cv_vals = [
        ipi_stats[spd]["cv"] for spd in ordered if np.isfinite(ipi_stats[spd]["cv"])
    ]
    ipi_cv_mean = float(np.mean(cv_vals)) if cv_vals else float("nan")

    return {
        "min_sep_sec": min_sep_sec,
        "smooth_sec": smooth_sec,
        "corr_mean": corr_mean,
        "corr_pairs": corr_pairs,
        "ipi_monotonic_ok": mono_ok,
        "ipi_stats": ipi_stats,
        "ipi_cv_mean": ipi_cv_mean,
        "total_events": total_events,
        "event_counts": event_counts,
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _write_readme(
    out_root: Path,
    model_dir: Path,
    signal: str,
    half_window_sec: float,
    template_window_sec: float,
    min_sep_list: List[float],
    smooth_list: List[float],
    results: List[Dict[str, Any]],
) -> None:
    lines: List[str] = [
        "# Phase3 Refinement Parameter Sweep",
        "",
        "Sensitivity analysis over `min_sep_sec` and `smooth_sec` parameters used",
        "in Phase3 logreg event refinement.",
        "",
        "## Configuration",
        "",
        "- **model_dir**: `%s`" % model_dir,
        "- **signal**: `%s`" % signal,
        "- **half_window_sec**: %.2f" % half_window_sec,
        "- **template_window_sec**: %.2f" % template_window_sec,
        "- **min_sep_list**: %s" % min_sep_list,
        "- **smooth_list**: %s" % smooth_list,
        "- **grid size**: %d x %d = %d combos" % (len(min_sep_list), len(smooth_list), len(min_sep_list) * len(smooth_list)),
        "",
        "## Parameter Grid",
        "",
        "| min_sep_sec | smooth_sec | corr_mean | ipi_cv_mean | ipi_monotonic | total_events |",
        "|-------------|------------|-----------|-------------|---------------|--------------|",
    ]

    for r in results:
        mono_str = "YES" if r["ipi_monotonic_ok"] else "no"
        corr_str = "%.3f" % r["corr_mean"] if np.isfinite(r["corr_mean"]) else "NaN"
        cv_str = "%.3f" % r["ipi_cv_mean"] if np.isfinite(r["ipi_cv_mean"]) else "NaN"
        lines.append(
            "| %.2f | %.2f | %s | %s | %s | %d |"
            % (r["min_sep_sec"], r["smooth_sec"], corr_str, cv_str, mono_str, r["total_events"])
        )

    lines.append("")

    # Key findings
    finite_results = [r for r in results if np.isfinite(r["corr_mean"])]
    if finite_results:
        best_corr = max(finite_results, key=lambda r: r["corr_mean"])
        lines.extend([
            "## Key Findings",
            "",
            "- **Best template correlation** (corr_mean=%.3f): min_sep=%.2f, smooth=%.2f"
            % (best_corr["corr_mean"], best_corr["min_sep_sec"], best_corr["smooth_sec"]),
        ])

    mono_count = sum(1 for r in results if r["ipi_monotonic_ok"])
    lines.append("- **IPI monotonicity preserved**: %d/%d combos" % (mono_count, len(results)))

    cv_finite = [r for r in results if np.isfinite(r["ipi_cv_mean"])]
    if cv_finite:
        best_cv = min(cv_finite, key=lambda r: r["ipi_cv_mean"])
        lines.append(
            "- **Lowest IPI CV** (cv_mean=%.3f): min_sep=%.2f, smooth=%.2f"
            % (best_cv["ipi_cv_mean"], best_cv["min_sep_sec"], best_cv["smooth_sec"])
        )

    lines.extend([
        "",
        "## Artifacts",
        "",
        "- `param_sweep_results.json` -- full result dicts for every grid point",
        "- `param_sweep_summary.csv` -- tabular summary",
        "- `README.md` -- this file",
    ])

    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()

    tag = _now_tag()
    out_root = (
        Path(args.output_dir)
        if args.output_dir
        else (REPO_ROOT / "results" / "phase3" / ("phase3_refine_param_sweep_" + tag))
    )
    out_root.mkdir(parents=True, exist_ok=True)

    # Parse sweep grids
    min_sep_list = _parse_float_list(args.min_sep_list)
    smooth_list = _parse_float_list(args.smooth_list)
    if not min_sep_list:
        raise ValueError("--min-sep-list must contain at least one value")
    if not smooth_list:
        raise ValueError("--smooth-list must contain at least one value")

    # Load model once
    mu, sd = _load_scaler(model_dir)
    w, b = _load_weights(model_dir)

    # Discover datasets
    data_root = REPO_ROOT / "data" / "raw"
    sel = select_datasets(
        data_root=data_root,
        manifest=str(args.manifest),
        dataset_globs=list(args.dataset_glob or []),
        dataset_prefixes=list(args.dataset_prefix or []),
    )
    csv_paths = dataset_keys_to_csv_paths(REPO_ROOT, sel.dataset_keys)
    (out_root / "datasets_used.csv").write_text(
        "dataset_key\n" + "\n".join(sel.dataset_keys) + "\n",
        encoding="utf-8",
    )

    n_combos = len(min_sep_list) * len(smooth_list)
    print("[param_sweep] %d combos  (%d min_sep x %d smooth)" % (n_combos, len(min_sep_list), len(smooth_list)))
    print("[param_sweep] %d datasets, model_dir=%s" % (len(csv_paths), model_dir))
    print("[param_sweep] output -> %s" % out_root)

    # ------------------------------------------------------------------
    # Run sweep
    # ------------------------------------------------------------------
    results: List[Dict[str, Any]] = []
    for idx, min_sep in enumerate(min_sep_list):
        for jdx, smooth in enumerate(smooth_list):
            combo_num = idx * len(smooth_list) + jdx + 1
            sys.stdout.write(
                "  [%d/%d] min_sep=%.2f  smooth=%.2f ..." % (combo_num, n_combos, min_sep, smooth)
            )
            sys.stdout.flush()
            res = _run_single_combo(
                min_sep_sec=min_sep,
                smooth_sec=smooth,
                csv_paths=csv_paths,
                data_root=data_root,
                mu=mu,
                sd=sd,
                w=w,
                b=b,
                signal=args.signal,
                half_window_sec=float(args.half_window_sec),
                template_window_sec=float(args.template_window_sec),
            )
            mono_tag = "mono=YES" if res["ipi_monotonic_ok"] else "mono=no"
            if np.isfinite(res["corr_mean"]):
                corr_tag = "corr=%.3f" % res["corr_mean"]
            else:
                corr_tag = "corr=NaN"
            print("  events=%d  %s  %s" % (res["total_events"], corr_tag, mono_tag))
            results.append(res)

    # ------------------------------------------------------------------
    # Write param_sweep_results.json
    # ------------------------------------------------------------------
    json_safe: List[Dict[str, Any]] = []
    for r in results:
        entry: Dict[str, Any] = {
            "min_sep_sec": r["min_sep_sec"],
            "smooth_sec": r["smooth_sec"],
            "corr_mean": r["corr_mean"] if np.isfinite(r["corr_mean"]) else None,
            "corr_pairs": [
                {
                    "a": cp["a"],
                    "b": cp["b"],
                    "corr": cp["corr"] if np.isfinite(cp["corr"]) else None,
                }
                for cp in r["corr_pairs"]
            ],
            "ipi_monotonic_ok": r["ipi_monotonic_ok"],
            "ipi_stats": {
                spd: {
                    k: (v if np.isfinite(v) else None) if isinstance(v, float) else v
                    for k, v in stats.items()
                }
                for spd, stats in r["ipi_stats"].items()
            },
            "ipi_cv_mean": r["ipi_cv_mean"] if np.isfinite(r["ipi_cv_mean"]) else None,
            "total_events": r["total_events"],
            "event_counts": r["event_counts"],
        }
        json_safe.append(entry)

    (out_root / "param_sweep_results.json").write_text(
        json.dumps(json_safe, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Write param_sweep_summary.csv
    # ------------------------------------------------------------------
    summary_rows: List[Dict[str, Any]] = []
    for r in results:
        summary_rows.append({
            "min_sep_sec": r["min_sep_sec"],
            "smooth_sec": r["smooth_sec"],
            "corr_mean": r["corr_mean"],
            "ipi_cv_mean": r["ipi_cv_mean"],
            "ipi_monotonic_ok": r["ipi_monotonic_ok"],
            "total_events": r["total_events"],
            "ipi_slow_mean": r["ipi_stats"].get("slow", {}).get("mean", float("nan")),
            "ipi_normal_mean": r["ipi_stats"].get("normal", {}).get("mean", float("nan")),
            "ipi_fast_mean": r["ipi_stats"].get("fast", {}).get("mean", float("nan")),
            "ipi_slow_cv": r["ipi_stats"].get("slow", {}).get("cv", float("nan")),
            "ipi_normal_cv": r["ipi_stats"].get("normal", {}).get("cv", float("nan")),
            "ipi_fast_cv": r["ipi_stats"].get("fast", {}).get("cv", float("nan")),
        })
    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "param_sweep_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Write README.md
    # ------------------------------------------------------------------
    _write_readme(
        out_root=out_root,
        model_dir=model_dir,
        signal=args.signal,
        half_window_sec=float(args.half_window_sec),
        template_window_sec=float(args.template_window_sec),
        min_sep_list=min_sep_list,
        smooth_list=smooth_list,
        results=results,
    )

    # ------------------------------------------------------------------
    # Independent evaluation on held-out data (if provided)
    # ------------------------------------------------------------------
    eval_data_dir = str(args.eval_data_dir).strip()
    if eval_data_dir:
        eval_root = Path(eval_data_dir).expanduser().resolve()
        eval_csvs = sorted(eval_root.glob("*/Raw Data.csv"))
        if not eval_csvs:
            # Try one level deeper (converted public datasets)
            eval_csvs = sorted(eval_root.glob("*/Data */Raw Data.csv"))
        if eval_csvs:
            print("\n[param_sweep] Independent evaluation on %d datasets from %s" % (len(eval_csvs), eval_root))

            # Pick best combo from pilot: highest corr_mean among monotonic combos
            mono_results = [r for r in results if r["ipi_monotonic_ok"]]
            if not mono_results:
                mono_results = results  # fallback: use all if none is monotonic
            best_pilot = max(
                [r for r in mono_results if np.isfinite(r["corr_mean"])],
                key=lambda r: r["corr_mean"],
            )
            best_min_sep = best_pilot["min_sep_sec"]
            best_smooth = best_pilot["smooth_sec"]
            print("[param_sweep] Best pilot params: min_sep=%.2f, smooth=%.2f (corr=%.3f)"
                  % (best_min_sep, best_smooth, best_pilot["corr_mean"]))

            eval_res = _run_single_combo(
                min_sep_sec=best_min_sep,
                smooth_sec=best_smooth,
                csv_paths=eval_csvs,
                data_root=eval_root,
                mu=mu,
                sd=sd,
                w=w,
                b=b,
                signal=args.signal,
                half_window_sec=float(args.half_window_sec),
                template_window_sec=float(args.template_window_sec),
            )

            eval_summary = {
                "eval_data_dir": str(eval_root),
                "n_eval_datasets": len(eval_csvs),
                "best_pilot_min_sep": best_min_sep,
                "best_pilot_smooth": best_smooth,
                "pilot_corr_mean": best_pilot["corr_mean"],
                "eval_corr_mean": eval_res["corr_mean"],
                "eval_ipi_monotonic_ok": eval_res["ipi_monotonic_ok"],
                "eval_ipi_cv_mean": eval_res["ipi_cv_mean"],
                "eval_total_events": eval_res["total_events"],
            }
            (out_root / "independent_eval.json").write_text(
                json.dumps(eval_summary, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            print("[param_sweep] Independent eval: corr=%.3f  ipi_mono=%s  events=%d"
                  % (eval_res["corr_mean"], eval_res["ipi_monotonic_ok"], eval_res["total_events"]))
        else:
            print("\n[param_sweep] WARNING: --eval-data-dir provided but no CSVs found in %s" % eval_root)

    print("")
    print("[param_sweep] Done.  %d combos written to %s" % (len(results), out_root))


if __name__ == "__main__":
    main()
