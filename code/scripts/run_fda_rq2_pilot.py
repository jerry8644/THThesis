#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

import numpy as np  # noqa: E402

from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    SCENARIO_METRIC_FIELDS,
    RecordData,
    _aggregate_scenario_metrics,
    _evaluate_rows,
    _load_record,
    _parse_offsets,
    _read_csv_dicts,
    _safe_mean,
    _target_placement,
    _train_source_model,
    _window_features,
    _write_csv,
)


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq2_pilot" / "split_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "rq2_pilot"

MODEL_VARIANTS = [
    "placement_specific_raw",
    "pooled_raw",
    "normalized_pooled_proxy",
]

RQ2_STABILITY_FIELDS = [
    "scenario_id",
    "model_variant",
    "target_placement",
    "within_baseline_scenario_id",
    "scenario_timing_mae_sec",
    "within_timing_mae_sec",
    "generalization_gap_sec",
    "scenario_event_f1",
    "within_event_f1",
    "event_f1_delta",
    "interpretation",
]

RQ2_DIAGNOSTIC_FIELDS = [
    "scenario_id",
    "model_variant",
    "feature_mode",
    "n_train_records",
    "n_train_subjects",
    "n_train_placements",
    "placement_centroid_distance",
    "subject_centroid_distance_mean",
    "diagnostic_interpretation",
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _limit_rows_by_role(rows: Sequence[Dict[str, str]], max_records_per_role: int) -> List[Dict[str, str]]:
    if max_records_per_role <= 0:
        return list(rows)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scenario_id"], row["role"], row.get("model_variant", ""))].append(row)
    out: List[Dict[str, str]] = []
    for key in sorted(grouped):
        out.extend(grouped[key][: int(max_records_per_role)])
    return out


def _feature_mode(model_variant: str) -> str:
    return "record_normalized_temporal_window" if model_variant == "normalized_pooled_proxy" else "raw_temporal_window"


def _record_normalized_cache(
    rows: Sequence[Dict[str, str]],
    *,
    event: str,
    raw_cache: Dict[Tuple[str, str], RecordData],
) -> Dict[Tuple[str, str], RecordData]:
    out: Dict[Tuple[str, str], RecordData] = {}
    for row in rows:
        key = (row["record_id"], event)
        if key in out:
            continue
        rec = _load_record(row, event, raw_cache)
        mu = np.mean(rec.base_features, axis=0, keepdims=True)
        sd = np.std(rec.base_features, axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        base = (rec.base_features - mu) / sd
        out[key] = replace(rec, base_features=base.astype(float))
    return out


def _cache_for_variant(
    model_variant: str,
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    raw_cache: Dict[Tuple[str, str], RecordData],
) -> Dict[Tuple[str, str], RecordData]:
    if model_variant == "normalized_pooled_proxy":
        return _record_normalized_cache(rows, event=str(args.event), raw_cache=raw_cache)
    return raw_cache


def _sample_feature_rows(
    rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, List[str], List[str]]:
    offsets_sec = _parse_offsets(str(args.feature_offsets_sec))
    x_parts: List[np.ndarray] = []
    placements: List[str] = []
    subjects: List[str] = []
    per_record = int(args.max_probe_samples_per_record)
    for row in rows:
        rec = _load_record(row, str(args.event), cache)
        x = _window_features(rec.base_features, rec.sampling_rate_hz, offsets_sec)
        if x.size == 0:
            continue
        step = max(1, int(np.ceil(len(x) / max(1, per_record))))
        xs = x[::step][:per_record]
        x_parts.append(xs)
        placements.extend([row["placement"]] * len(xs))
        subjects.extend([row["subject_id"]] * len(xs))
    if not x_parts:
        return np.empty((0, 0), dtype=float), [], []
    return np.vstack(x_parts).astype(float), placements, subjects


def _centroid_distance(x: np.ndarray, labels: Sequence[str]) -> float:
    unique = sorted(set(labels))
    if x.size == 0 or len(unique) < 2:
        return float("nan")
    sd = np.std(x, axis=0)
    denom = float(np.sqrt(np.sum(sd**2)))
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    centroids = []
    y = np.asarray(labels, dtype=str)
    for label in unique:
        centroids.append(np.mean(x[y == label], axis=0))
    dists: List[float] = []
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            dists.append(float(np.linalg.norm(centroids[i] - centroids[j]) / denom))
    return _safe_mean(dists)


def _diagnostic_row(
    scenario_id: str,
    model_variant: str,
    train_rows: Sequence[Dict[str, str]],
    *,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> Dict[str, Any]:
    x, placements, subjects = _sample_feature_rows(train_rows, args=args, cache=cache)
    placement_dist = _centroid_distance(x, placements)
    subject_dist = _centroid_distance(x, subjects)
    if np.isfinite(placement_dist):
        if placement_dist < 0.25:
            interp = "placement signal is comparatively weak in sampled features"
        elif placement_dist < 0.75:
            interp = "placement signal remains visible but not dominant in sampled features"
        else:
            interp = "placement signal remains strong in sampled features"
    else:
        interp = "single-placement training data; placement nuisance cannot be probed"
    return {
        "scenario_id": scenario_id,
        "model_variant": model_variant,
        "feature_mode": _feature_mode(model_variant),
        "n_train_records": len(train_rows),
        "n_train_subjects": len({row["subject_id"] for row in train_rows}),
        "n_train_placements": len({row["placement"] for row in train_rows}),
        "placement_centroid_distance": placement_dist,
        "subject_centroid_distance_mean": subject_dist,
        "diagnostic_interpretation": interp,
    }


def _build_stability_rows(scenario_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metrics = {
        (str(r["scenario_id"]), str(r["model_variant"])): r
        for r in scenario_rows
        if str(r["eval_role"]) == "test"
    }
    out: List[Dict[str, Any]] = []
    for (scenario_id, model_variant), row in sorted(metrics.items()):
        if scenario_id.startswith("rq2_within_"):
            continue
        target = _target_placement(scenario_id)
        within_id = f"rq2_within_{target}" if target else ""
        within = metrics.get((within_id, model_variant))
        scenario_mae = float(row["timing_mae_sec"])
        scenario_f1 = float(row["event_f1"])
        within_mae = float(within["timing_mae_sec"]) if within is not None else float("nan")
        within_f1 = float(within["event_f1"]) if within is not None else float("nan")
        gap = scenario_mae - within_mae if np.isfinite(scenario_mae) and np.isfinite(within_mae) else float("nan")
        f1_delta = scenario_f1 - within_f1 if np.isfinite(scenario_f1) and np.isfinite(within_f1) else float("nan")
        if np.isfinite(gap):
            interp = "cross-domain timing error is higher than within-setting" if gap > 0 else "cross-domain timing error is not higher than within-setting"
        else:
            interp = "within-setting baseline missing"
        out.append(
            {
                "scenario_id": scenario_id,
                "model_variant": model_variant,
                "target_placement": target,
                "within_baseline_scenario_id": within_id,
                "scenario_timing_mae_sec": scenario_mae,
                "within_timing_mae_sec": within_mae,
                "generalization_gap_sec": gap,
                "scenario_event_f1": scenario_f1,
                "within_event_f1": within_f1,
                "event_f1_delta": f1_delta,
                "interpretation": interp,
            }
        )
    return out


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    stability_rows: Sequence[Dict[str, Any]],
) -> None:
    proxy_rows = [r for r in stability_rows if r["model_variant"] == "normalized_pooled_proxy"]
    proxy_positive = sum(
        1
        for r in proxy_rows
        if np.isfinite(float(r["generalization_gap_sec"])) and float(r["generalization_gap_sec"]) > 0
    )
    lines = [
        "# RQ2 FDA Normalized-Pooled Proxy Experiment",
        "",
        "This legacy runner evaluates raw temporal-window baselines and the normalized pooled proxy.",
        "",
        "## Method",
        "",
        f"- event target: `{args.event}` (`ic` means contact 0->1 IC/HS-like timing; `to` means contact 1->0 TO-like timing)",
        "- base model: temporal-window logistic regression over phone IMU features",
        "- `placement_specific_raw`: source-placement training only",
        "- `pooled_raw`: source-subject training across both FDA placements",
        "- `normalized_pooled_proxy`: same pooled records with record-normalized temporal-window features",
        f"- feature offsets (sec): `{args.feature_offsets_sec}`",
        f"- label tolerance (sec): `{float(args.label_tol_sec):.3f}`",
        f"- event match tolerance (sec): `{float(args.match_tol_sec):.3f}`",
        "",
        "## Interpretation",
        "",
        "- RQ2 does not use target adaptation.",
        "- Timing MAE/RMSE and event F1 are the primary evidence. Step time, stride time, and cadence errors are downstream checks.",
        "- This runner does not test the formal shared-backbone claim. Use `run_fda_rq2_shared_backbone.py` for the actual frozen-representation RQ2 experiment.",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'rq2_model_comparison.csv'}`",
        f"- `{out_dir / 'rq2_generalization_stability.csv'}`",
        f"- `{out_dir / 'rq2_representation_diagnostic.csv'}`",
        f"- `{out_dir / 'record_metrics.csv'}`",
        "",
        "## Quick Reading",
        "",
        f"- scenario metric rows: `{len(scenario_rows)}`",
        f"- normalized pooled proxy cross-domain rows with positive generalization gap: `{proxy_positive}` / `{len(proxy_rows)}`",
        "",
        "A positive generalization gap means the cross-domain setting is harder than the matching within-setting baseline. If the normalized proxy has a smaller gap than `pooled_raw`, it only supports record normalization as a diagnostic; it does not prove a shared backbone representation.",
        "",
        "## Command",
        "",
        "```bash",
        " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the FDA RQ2 shared-representation pilot experiment.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario", action="append", default=[], help="Scenario id to run. Repeatable. Default: all scenarios.")
    p.add_argument("--model-variant", action="append", default=[], choices=MODEL_VARIANTS, help="Model variant to run. Repeatable. Default: all variants.")
    p.add_argument("--event", choices=["ic", "to"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--peak-threshold", type=float, default=0.5)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=150000)
    p.add_argument("--max-records-per-role", type=int, default=0)
    p.add_argument("--max-probe-samples-per-record", type=int, default=200)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_dir = Path(str(args.output_dir)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_dicts(manifest)
    wanted_scenarios = {str(s) for s in (args.scenario or []) if str(s).strip()}
    if wanted_scenarios:
        rows = [r for r in rows if r["scenario_id"] in wanted_scenarios]
    wanted_variants = {str(s) for s in (args.model_variant or []) if str(s).strip()}
    if wanted_variants:
        rows = [r for r in rows if r["role"] == "test" or r.get("model_variant", "") in wanted_variants]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No manifest rows selected")

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    rng = np.random.default_rng(int(args.seed))
    raw_cache: Dict[Tuple[str, str], RecordData] = {}
    record_rows: List[Dict[str, Any]] = []
    diagnostic_rows: List[Dict[str, Any]] = []

    for scenario_id in sorted(by_scenario):
        scenario_rows = by_scenario[scenario_id]
        test_rows = [row for row in scenario_rows if row["role"] == "test"]
        if not test_rows:
            raise ValueError(f"{scenario_id} has no test rows")
        train_by_variant: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in scenario_rows:
            if row["role"] == "train":
                train_by_variant[row["model_variant"]].append(row)

        for model_variant in MODEL_VARIANTS:
            if wanted_variants and model_variant not in wanted_variants:
                continue
            train_rows = train_by_variant.get(model_variant, [])
            if not train_rows:
                raise ValueError(f"{scenario_id}/{model_variant} has no train rows")
            variant_rows = [*train_rows, *test_rows]
            cache = _cache_for_variant(model_variant, variant_rows, args=args, raw_cache=raw_cache)
            print(f"[{_now_tag()}] {scenario_id}/{model_variant}: train={len(train_rows)} test={len(test_rows)} feature={_feature_mode(model_variant)}")
            model = _train_source_model(train_rows, args, rng, cache)
            record_rows.extend(
                _evaluate_rows(
                    test_rows,
                    model,
                    model_variant=model_variant,
                    eval_role="test",
                    args=args,
                    cache=cache,
                )
            )
            diagnostic_rows.append(_diagnostic_row(scenario_id, model_variant, train_rows, args=args, cache=cache))

    scenario_metric_rows = _aggregate_scenario_metrics(record_rows)
    stability_rows = _build_stability_rows(scenario_metric_rows)

    _write_csv(out_dir / "record_metrics.csv", RECORD_METRIC_FIELDS, record_rows)
    _write_csv(out_dir / "rq2_model_comparison.csv", SCENARIO_METRIC_FIELDS, scenario_metric_rows)
    _write_csv(out_dir / "rq2_generalization_stability.csv", RQ2_STABILITY_FIELDS, stability_rows)
    _write_csv(out_dir / "rq2_representation_diagnostic.csv", RQ2_DIAGNOSTIC_FIELDS, diagnostic_rows)
    _write_readme(out_dir, args, scenario_metric_rows, stability_rows)

    run_summary = {
        "manifest": str(manifest),
        "output_dir": str(out_dir),
        "event": str(args.event),
        "selected_scenarios": sorted(by_scenario.keys()),
        "selected_model_variants": sorted(wanted_variants) if wanted_variants else MODEL_VARIANTS,
        "n_manifest_rows_selected": int(len(rows)),
        "n_record_metric_rows": int(len(record_rows)),
        "n_model_comparison_rows": int(len(scenario_metric_rows)),
        "n_generalization_stability_rows": int(len(stability_rows)),
        "n_representation_diagnostic_rows": int(len(diagnostic_rows)),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
