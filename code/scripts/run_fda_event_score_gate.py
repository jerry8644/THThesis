#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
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
    ModelState,
    RecordData,
    _adapt_model,
    _aggregate_scenario_metrics,
    _evaluate_rows,
    _read_csv_dicts,
    _safe_mean,
    _train_source_model,
    _write_csv,
)


DEFAULT_MANIFEST = (
    REPO_ROOT
    / "results"
    / "fda_splits"
    / "rq3_split_sensitivity"
    / "seed_20260501"
    / "split_manifest.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "event_score_gate_c_route"

GAIN_FIELDS = [
    "scenario_id",
    "support_k",
    "source_only_timing_mae_sec",
    "event_score_adapted_timing_mae_sec",
    "adaptation_gain_sec",
    "source_only_event_f1",
    "event_score_adapted_event_f1",
    "event_f1_delta",
    "source_only_sample_auc_mean",
    "event_score_adapted_sample_auc_mean",
    "interpretation",
]

LEAKAGE_FIELDS = [
    "scenario_id",
    "train_sessions",
    "support_sessions",
    "query_sessions",
    "train_support_overlap",
    "train_query_overlap",
    "support_query_overlap",
    "status",
]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _limit_rows_by_role(rows: Sequence[Dict[str, str]], max_records_per_role: int) -> List[Dict[str, str]]:
    if max_records_per_role <= 0:
        return list(rows)
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scenario_id"], row["role"])].append(row)
    out: List[Dict[str, str]] = []
    for key in sorted(grouped):
        out.extend(grouped[key][: int(max_records_per_role)])
    return out


def _clone_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    out = copy.copy(args)
    for key, value in updates.items():
        setattr(out, key, value)
    return out


def _support_fit_args(args: argparse.Namespace) -> argparse.Namespace:
    return _clone_args(
        args,
        max_support_samples=int(args.max_support_samples),
        adapt_epochs=int(args.adapt_epochs),
        adapt_lr=float(args.adapt_lr),
    )


def _roles_for_scenarios(rows: Sequence[Dict[str, str]]) -> Dict[str, Dict[str, List[Dict[str, str]]]]:
    by_scenario: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_scenario[row["scenario_id"]][row["role"]].append(row)
    return by_scenario


def _leakage_rows(by_scenario: Dict[str, Dict[str, List[Dict[str, str]]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for scenario_id, roles in sorted(by_scenario.items()):
        train = {r["session_id"] for r in roles.get("train", [])}
        support = {r["session_id"] for r in roles.get("support", [])}
        query = {r["session_id"] for r in roles.get("query", [])}
        train_support = sorted(train & support)
        train_query = sorted(train & query)
        support_query = sorted(support & query)
        ok = not train_support and not train_query and not support_query
        out.append(
            {
                "scenario_id": scenario_id,
                "train_sessions": len(train),
                "support_sessions": len(support),
                "query_sessions": len(query),
                "train_support_overlap": ";".join(train_support),
                "train_query_overlap": ";".join(train_query),
                "support_query_overlap": ";".join(support_query),
                "status": "ok" if ok else "leakage_risk",
            }
        )
    return out


def _build_gain_rows(scenario_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metrics = {
        (str(r["scenario_id"]), str(r["model_variant"])): r
        for r in scenario_rows
        if str(r["eval_role"]) == "query"
    }
    out: List[Dict[str, Any]] = []
    scenario_ids = sorted({sid for sid, _variant in metrics})
    for scenario_id in scenario_ids:
        src = metrics.get((scenario_id, "source_only_event_score"))
        adapted = metrics.get((scenario_id, "support_adapted_event_score"))
        if src is None or adapted is None:
            continue
        src_mae = float(src["timing_mae_sec"])
        adapted_mae = float(adapted["timing_mae_sec"])
        gain = src_mae - adapted_mae if np.isfinite(src_mae) and np.isfinite(adapted_mae) else float("nan")
        src_f1 = float(src["event_f1"])
        adapted_f1 = float(adapted["event_f1"])
        f1_delta = adapted_f1 - src_f1 if np.isfinite(src_f1) and np.isfinite(adapted_f1) else float("nan")
        if np.isfinite(gain) and np.isfinite(f1_delta):
            interp = (
                "adaptation improves timing and event F1"
                if gain > 0 and f1_delta > 0
                else "adaptation does not jointly improve timing and event F1"
            )
        elif np.isfinite(gain):
            interp = "adaptation improves timing MAE" if gain > 0 else "adaptation does not improve timing MAE"
        else:
            interp = "source-only or adapted timing metric missing"
        out.append(
            {
                "scenario_id": scenario_id,
                "support_k": adapted.get("support_k", src.get("support_k", "")),
                "source_only_timing_mae_sec": src_mae,
                "event_score_adapted_timing_mae_sec": adapted_mae,
                "adaptation_gain_sec": gain,
                "source_only_event_f1": src_f1,
                "event_score_adapted_event_f1": adapted_f1,
                "event_f1_delta": f1_delta,
                "source_only_sample_auc_mean": float(src["sample_auc_mean"]),
                "event_score_adapted_sample_auc_mean": float(adapted["sample_auc_mean"]),
                "interpretation": interp,
            }
        )
    return out


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    gain_rows: Sequence[Dict[str, Any]],
    leakage: Sequence[Dict[str, Any]],
) -> None:
    positive_gain = sum(
        1 for row in gain_rows if np.isfinite(float(row["adaptation_gain_sec"])) and float(row["adaptation_gain_sec"]) > 0
    )
    leak_ok = sum(1 for row in leakage if row["status"] == "ok")
    lines = [
        "# Event-Score Gate, C Route",
        "",
        "This is the minimal gate for the binary IC event-score route.",
        "",
        "## Fixed Model And Decoder",
        "",
        f"- event target: `{args.event}`",
        "- binary target: samples within a fixed tolerance around the FDA contact-edge IC are positive; all other sampled training points are negative",
        "- model: temporal-window logistic regression over phone IMU features",
        f"- label tolerance: `{float(args.label_tol_sec):.3f}` sec",
        f"- feature offsets: `{args.feature_offsets_sec}` sec",
        f"- decoder: strict local maxima of the event score, then score threshold `{float(args.peak_threshold):.3f}`, then greedy non-maximum suppression with minimum separation `{float(args.min_sep_sec):.3f}` sec",
        f"- event matching tolerance for metrics: `{float(args.match_tol_sec):.3f}` sec",
        "- decoder parameters are fixed from the command/config and are not tuned on query/test records",
        "",
        "## Fairness Boundary",
        "",
        "- `train` is source-domain training data.",
        "- `support` is used only for adaptation.",
        "- `query` is used only for evaluation.",
        "- Source-only and adapted variants share exactly the same query rows per scenario.",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'record_metrics.csv'}`",
        f"- `{out_dir / 'scenario_metrics.csv'}`",
        f"- `{out_dir / 'c_route_adaptation_gain.csv'}`",
        f"- `{out_dir / 'leakage_check.csv'}`",
        f"- `{out_dir / 'run_summary.json'}`",
        "",
        "## Quick Reading",
        "",
        f"- scenario metric rows: `{len(scenario_rows)}`",
        f"- scenarios with positive timing gain: `{positive_gain}` / `{len(gain_rows)}`",
        f"- leakage checks passing: `{leak_ok}` / `{len(leakage)}`",
        "",
        "Positive timing gain means support-set adaptation lowered held-out query timing MAE compared with the same binary event-score model without target adaptation. If event F1 falls while MAE improves, the route is partially useful but the peak rule may be trading count quality for timing quality.",
        "",
        "## Command",
        "",
        "```bash",
        " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the minimal FDA binary IC event-score gate with a fixed peak decoder.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario", action="append", default=[], help="Scenario id to run. Repeatable. Default: all manifest scenarios.")
    p.add_argument("--event", choices=["ic"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--peak-threshold", type=float, default=0.5)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=80000)
    p.add_argument("--max-support-samples", type=int, default=20000)
    p.add_argument("--max-records-per-role", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--adapt-epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--adapt-lr", type=float, default=0.04)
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
    rows = [row for row in rows if row.get("rq") == "RQ3"]
    wanted = {str(s) for s in (args.scenario or []) if str(s).strip()}
    if wanted:
        rows = [row for row in rows if row["scenario_id"] in wanted]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No RQ3 manifest rows selected")

    by_scenario = _roles_for_scenarios(rows)
    leakage = _leakage_rows(by_scenario)
    bad_leakage = [row for row in leakage if row["status"] != "ok"]
    if bad_leakage:
        raise ValueError(f"Support/query fairness check failed: {bad_leakage[:3]}")

    rng = np.random.default_rng(int(args.seed))
    cache: Dict[Tuple[str, str], RecordData] = {}
    record_rows: List[Dict[str, Any]] = []

    for scenario_id in sorted(by_scenario):
        roles = by_scenario[scenario_id]
        if not roles.get("train") or not roles.get("support") or not roles.get("query"):
            raise ValueError(f"{scenario_id} must have train/support/query rows")
        print(
            f"[{_now_tag()}] {scenario_id}: "
            f"train={len(roles['train'])} support={len(roles['support'])} query={len(roles['query'])}"
        )
        source_model: ModelState = _train_source_model(roles["train"], args, rng, cache)
        record_rows.extend(
            _evaluate_rows(
                roles["query"],
                source_model,
                model_variant="source_only_event_score",
                eval_role="query",
                args=args,
                cache=cache,
            )
        )
        adapted_model = _adapt_model(source_model, roles["support"], _support_fit_args(args), rng, cache)
        record_rows.extend(
            _evaluate_rows(
                roles["query"],
                adapted_model,
                model_variant="support_adapted_event_score",
                eval_role="query",
                args=args,
                cache=cache,
            )
        )

    scenario_metric_rows = _aggregate_scenario_metrics(record_rows)
    gain_rows = _build_gain_rows(scenario_metric_rows)

    _write_csv(out_dir / "record_metrics.csv", RECORD_METRIC_FIELDS, record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SCENARIO_METRIC_FIELDS, scenario_metric_rows)
    _write_csv(out_dir / "c_route_adaptation_gain.csv", GAIN_FIELDS, gain_rows)
    _write_csv(out_dir / "leakage_check.csv", LEAKAGE_FIELDS, leakage)
    _write_readme(out_dir, args, scenario_metric_rows, gain_rows, leakage)

    run_summary = {
        "manifest": str(manifest),
        "output_dir": str(out_dir),
        "route": "C_binary_ic_event_score_fixed_peak_decoder",
        "event": str(args.event),
        "selected_scenarios": sorted(by_scenario.keys()),
        "n_manifest_rows_selected": int(len(rows)),
        "n_record_metric_rows": int(len(record_rows)),
        "n_scenario_metric_rows": int(len(scenario_metric_rows)),
        "n_gain_rows": int(len(gain_rows)),
        "decoder": {
            "rule": "strict local maxima -> fixed score threshold -> greedy min-separation non-maximum suppression",
            "peak_threshold": float(args.peak_threshold),
            "min_sep_sec": float(args.min_sep_sec),
            "match_tol_sec": float(args.match_tol_sec),
            "query_test_tuning": "forbidden",
        },
        "label": {
            "target": "binary IC event score",
            "positive_window_sec": float(args.label_tol_sec),
        },
        "fairness": {
            "support_usage": "adaptation only",
            "query_usage": "evaluation only",
            "shared_query_across_variants": True,
            "leakage_rows": int(len(leakage)),
        },
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
