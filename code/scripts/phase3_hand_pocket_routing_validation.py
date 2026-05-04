#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _infer_placement(dataset: str) -> str:
    name = str(dataset)
    if "handheld" in name:
        return "handheld"
    if "left_pocket" in name:
        return "left_pocket"
    if "bag" in name:
        return "bag"
    return "right_pocket"


def _placement_family(placement: str) -> str:
    if placement == "handheld":
        return "hand"
    if placement in {"left_pocket", "right_pocket"}:
        return "pocket"
    return "other"


def _load_summary(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    keep = ["dataset", "speed", "event_count", "ipi_mean", "ipi_cv"]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} missing columns: {missing}")
    return df[keep].copy()


def _mean_prob_majority(clf_df: pd.DataFrame) -> pd.DataFrame:
    prob_cols = [c for c in clf_df.columns if c.startswith("p_")]
    if not prob_cols:
        raise ValueError("Classifier CSV does not contain p_* probability columns.")
    agg = (
        clf_df.groupby("dataset", observed=False)
        .agg(
            placement_true=("placement_true", "first"),
            speed=("speed", "first"),
            **{col: (col, "mean") for col in prob_cols},
        )
        .reset_index()
    )
    agg["predicted_placement"] = (
        agg[prob_cols]
        .idxmax(axis=1)
        .str.replace("p_", "", regex=False)
    )
    agg["predicted_confidence"] = agg[prob_cols].max(axis=1)
    return agg


def _event_count_consistency(df: pd.DataFrame, count_col: str) -> pd.Series:
    med = df.groupby(["placement", "speed"], observed=False)[count_col].transform("median")
    return (pd.to_numeric(df[count_col], errors="coerce") - med).abs()


def _speed_monotonic_rows(df: pd.DataFrame, ipi_col: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for placement, sdf in df.groupby("placement", observed=False):
        means = sdf.groupby("speed", observed=False)[ipi_col].mean()
        ok = all(x in means.index for x in ["fast", "normal", "slow"])
        monotonic = bool(ok and means["fast"] < means["normal"] < means["slow"])
        rows.append(
            {
                "placement": str(placement),
                "family": _placement_family(str(placement)),
                "metric": ipi_col,
                "has_all_speeds": bool(ok),
                "monotonic_fast_lt_normal_lt_slow": monotonic,
                "fast_mean": float(means["fast"]) if "fast" in means.index else float("nan"),
                "normal_mean": float(means["normal"]) if "normal" in means.index else float("nan"),
                "slow_mean": float(means["slow"]) if "slow" in means.index else float("nan"),
            }
        )
    return rows


def _summarize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    work = df.copy()
    work[f"{label}_count_abs_dev"] = _event_count_consistency(work, f"{label}_event_count")
    grouped = (
        work.groupby(["placement", "family"], observed=False)
        .agg(
            n_datasets=("dataset", "count"),
            mean_ipi_cv=(f"{label}_ipi_cv", "mean"),
            median_ipi_cv=(f"{label}_ipi_cv", "median"),
            mean_event_count=(f"{label}_event_count", "mean"),
            mean_event_count_abs_dev=(f"{label}_count_abs_dev", "mean"),
            mean_ipi_mean=(f"{label}_ipi_mean", "mean"),
        )
        .reset_index()
    )
    grouped["route"] = label
    return grouped


def _overall_summary(df: pd.DataFrame) -> Dict[str, object]:
    out: Dict[str, object] = {
        "n_compared_datasets": int(len(df)),
        "oracle_better_ipi_cv_count": int(np.sum(df["oracle_delta_ipi_cv"] > 0)),
        "oracle_worse_ipi_cv_count": int(np.sum(df["oracle_delta_ipi_cv"] < 0)),
        "oracle_tied_ipi_cv_count": int(np.sum(np.isclose(df["oracle_delta_ipi_cv"], 0.0, atol=1e-12))),
        "mean_global_ipi_cv": float(df["global_ipi_cv"].mean()),
        "mean_oracle_ipi_cv": float(df["oracle_ipi_cv"].mean()),
        "mean_oracle_ipi_cv_gain": float(df["oracle_delta_ipi_cv"].mean()),
    }
    if "predicted_ipi_cv" in df.columns:
        out.update(
            {
                "n_predicted_routing_datasets": int(df["predicted_ipi_cv"].notna().sum()),
                "predicted_better_ipi_cv_count": int(np.sum(pd.to_numeric(df["predicted_delta_ipi_cv"], errors="coerce") > 0)),
                "predicted_worse_ipi_cv_count": int(np.sum(pd.to_numeric(df["predicted_delta_ipi_cv"], errors="coerce") < 0)),
                "mean_predicted_ipi_cv": float(pd.to_numeric(df["predicted_ipi_cv"], errors="coerce").mean()),
                "mean_predicted_ipi_cv_gain": float(pd.to_numeric(df["predicted_delta_ipi_cv"], errors="coerce").mean()),
            }
        )
    if "family_oracle_ipi_cv" in df.columns:
        out.update(
            {
                "family_oracle_better_ipi_cv_count": int(np.sum(pd.to_numeric(df["family_oracle_delta_ipi_cv"], errors="coerce") > 0)),
                "family_oracle_worse_ipi_cv_count": int(np.sum(pd.to_numeric(df["family_oracle_delta_ipi_cv"], errors="coerce") < 0)),
                "mean_family_oracle_ipi_cv": float(pd.to_numeric(df["family_oracle_ipi_cv"], errors="coerce").mean()),
                "mean_family_oracle_ipi_cv_gain": float(pd.to_numeric(df["family_oracle_delta_ipi_cv"], errors="coerce").mean()),
            }
        )
    if "family_predicted_ipi_cv" in df.columns:
        out.update(
            {
                "n_family_predicted_routing_datasets": int(df["family_predicted_ipi_cv"].notna().sum()),
                "family_predicted_better_ipi_cv_count": int(np.sum(pd.to_numeric(df["family_predicted_delta_ipi_cv"], errors="coerce") > 0)),
                "family_predicted_worse_ipi_cv_count": int(np.sum(pd.to_numeric(df["family_predicted_delta_ipi_cv"], errors="coerce") < 0)),
                "mean_family_predicted_ipi_cv": float(pd.to_numeric(df["family_predicted_ipi_cv"], errors="coerce").mean()),
                "mean_family_predicted_ipi_cv_gain": float(pd.to_numeric(df["family_predicted_delta_ipi_cv"], errors="coerce").mean()),
            }
        )
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate whether hand/pocket placement-aware routing improves smartphone gait anchor regularity over a single global route."
    )
    p.add_argument(
        "--global-summary",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_refined_global_20260131_2128__derivative_phase_magnitude" / "refined_events_summary.csv"),
    )
    p.add_argument(
        "--right-pocket-summary",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_crossplacement_refined_20260127_203644" / "right_pocket_baseline_all__derivative_phase_magnitude" / "refined_events_summary.csv"),
    )
    p.add_argument(
        "--left-pocket-summary",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_crossplacement_refined_20260127_203644" / "left_pocket__derivative_phase_magnitude" / "refined_events_summary.csv"),
    )
    p.add_argument(
        "--handheld-summary",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_crossplacement_refined_20260127_203644" / "handheld__derivative_phase_magnitude" / "refined_events_summary.csv"),
    )
    p.add_argument(
        "--classifier-step-predictions",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_placement_logreg_eng_3class" / "test_step_predictions.csv"),
    )
    p.add_argument(
        "--include-bag",
        action="store_true",
        help="Keep bag rows in the global summary. Default is to exclude bag because this validation focuses on hand vs pocket.",
    )
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def _write_summary(
    out_dir: Path,
    overall: Dict[str, object],
    placement_summary: pd.DataFrame,
    family_summary: pd.DataFrame,
    monotonic_df: pd.DataFrame,
    routed_df: pd.DataFrame,
    predicted_available: bool,
) -> None:
    lines = [
        "# Phase3 Hand vs Pocket Routing Validation",
        "",
        "## Design",
        "",
        "- `global`: all datasets use the same right-pocket-derived Phase3 mainline.",
        "- `oracle`: each dataset is routed to its matching placement-specific run (`handheld`, `left_pocket`, `right_pocket`).",
        "- `family_oracle`: only `handheld` gets a dedicated route; all pocket data stays on the global mainline.",
    ]
    if predicted_available:
        lines.append("- `predicted`: routing follows the placement classifier's per-dataset mean-probability winner.")
        lines.append("- `family_predicted`: routing follows the classifier only at the `hand vs non-hand` level.")
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- This validation uses anchor regularity surrogates (`IPI`, `IPI CV`, event-count consistency), not direct double-support / single-support ground truth.",
            "- In this context, `IPI` means the interval between successive candidate gait anchors; lower `IPI CV` means the anchor stream is more rhythmically stable within a recording.",
            "- So this experiment answers whether placement-aware routing makes the gait anchor sequence cleaner, which is supportive evidence for downstream support-aware estimation, but not a direct proof of support-parameter accuracy.",
            "",
            "## Headline",
            "",
            f"- compared datasets: `{overall['n_compared_datasets']}`",
            f"- mean global IPI CV: `{float(overall['mean_global_ipi_cv']):.4f}`",
            f"- mean oracle IPI CV: `{float(overall['mean_oracle_ipi_cv']):.4f}`",
            f"- mean oracle gain (global - oracle): `{float(overall['mean_oracle_ipi_cv_gain']):.4f}`",
            f"- oracle better / worse / tied by dataset: `{int(overall['oracle_better_ipi_cv_count'])}` / `{int(overall['oracle_worse_ipi_cv_count'])}` / `{int(overall['oracle_tied_ipi_cv_count'])}`",
            f"- mean family-oracle IPI CV: `{float(overall['mean_family_oracle_ipi_cv']):.4f}`",
            f"- mean family-oracle gain (global - family_oracle): `{float(overall['mean_family_oracle_ipi_cv_gain']):.4f}`",
            f"- family-oracle better / worse by dataset: `{int(overall['family_oracle_better_ipi_cv_count'])}` / `{int(overall['family_oracle_worse_ipi_cv_count'])}`",
        ]
    )
    if predicted_available:
        lines.extend(
            [
                f"- predicted routing datasets: `{int(overall['n_predicted_routing_datasets'])}`",
                f"- mean predicted IPI CV: `{float(overall['mean_predicted_ipi_cv']):.4f}`",
                f"- mean predicted gain (global - predicted): `{float(overall['mean_predicted_ipi_cv_gain']):.4f}`",
                f"- predicted better / worse by dataset: `{int(overall['predicted_better_ipi_cv_count'])}` / `{int(overall['predicted_worse_ipi_cv_count'])}`",
                f"- mean family-predicted IPI CV: `{float(overall['mean_family_predicted_ipi_cv']):.4f}`",
                f"- mean family-predicted gain (global - family_predicted): `{float(overall['mean_family_predicted_ipi_cv_gain']):.4f}`",
                f"- family-predicted better / worse by dataset: `{int(overall['family_predicted_better_ipi_cv_count'])}` / `{int(overall['family_predicted_worse_ipi_cv_count'])}`",
                "- predicted routing is only available on the classifier test subset, so treat it as a small realism check rather than the main result.",
            ]
        )
    lines.extend(
        [
            "",
            "## Placement Summary",
            "",
            "| placement | family | route | n | mean IPI CV | median IPI CV | mean abs event-count deviation |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in placement_summary.to_dict(orient="records"):
        lines.append(
            f"| {row['placement']} | {row['family']} | {row['route']} | {int(row['n_datasets'])} | {float(row['mean_ipi_cv']):.4f} | {float(row['median_ipi_cv']):.4f} | {float(row['mean_event_count_abs_dev']):.4f} |"
        )
    lines.extend(["", "## Family Summary", "", "| family | route | n | mean IPI CV | mean abs event-count deviation |", "| --- | --- | ---: | ---: | ---: |"])
    for row in family_summary.to_dict(orient="records"):
        lines.append(
            f"| {row['family']} | {row['route']} | {int(row['n_datasets'])} | {float(row['mean_ipi_cv']):.4f} | {float(row['mean_event_count_abs_dev']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Speed-Order Check",
            "",
            "`IPI` is the interval between consecutive candidate anchors; if anchors track gait rhythm sensibly, `fast < normal < slow` should hold on average.",
            "",
            "| placement | route | monotonic | fast mean | normal mean | slow mean |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in monotonic_df.to_dict(orient="records"):
        lines.append(
            f"| {row['placement']} | {row['route']} | {str(bool(row['monotonic_fast_lt_normal_lt_slow'])).lower()} | {float(row['fast_mean']):.4f} | {float(row['normal_mean']):.4f} | {float(row['slow_mean']):.4f} |"
        )
    improved = routed_df[routed_df["oracle_delta_ipi_cv"] > 0].sort_values("oracle_delta_ipi_cv", ascending=False)
    worsened = routed_df[routed_df["oracle_delta_ipi_cv"] < 0].sort_values("oracle_delta_ipi_cv")
    lines.extend(["", "## Notable Datasets", ""])
    if improved.empty:
        lines.append("- No datasets improved under oracle routing.")
    else:
        lines.append("| dataset | placement | global IPI CV | oracle IPI CV | gain |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for row in improved.head(5).to_dict(orient="records"):
            lines.append(
                f"| {row['dataset']} | {row['placement']} | {float(row['global_ipi_cv']):.4f} | {float(row['oracle_ipi_cv']):.4f} | {float(row['oracle_delta_ipi_cv']):.4f} |"
            )
    lines.append("")
    if worsened.empty:
        lines.append("- No datasets worsened under oracle routing.")
    else:
        lines.append("| dataset | placement | global IPI CV | oracle IPI CV | gain |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for row in worsened.head(5).to_dict(orient="records"):
            lines.append(
                f"| {row['dataset']} | {row['placement']} | {float(row['global_ipi_cv']):.4f} | {float(row['oracle_ipi_cv']):.4f} | {float(row['oracle_delta_ipi_cv']):.4f} |"
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT / "results" / "phase3" / f"phase3_hand_pocket_routing_validation_{_now_tag()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    global_df = _load_summary(Path(args.global_summary).expanduser().resolve())
    global_df["placement"] = global_df["dataset"].map(_infer_placement)
    global_df["family"] = global_df["placement"].map(_placement_family)
    if not bool(args.include_bag):
        global_df = global_df[global_df["placement"] != "bag"].copy()

    per_placement = {
        "right_pocket": _load_summary(Path(args.right_pocket_summary).expanduser().resolve()),
        "left_pocket": _load_summary(Path(args.left_pocket_summary).expanduser().resolve()),
        "handheld": _load_summary(Path(args.handheld_summary).expanduser().resolve()),
    }
    for placement, df in per_placement.items():
        df["placement"] = placement

    rows: List[Dict[str, object]] = []
    for rec in global_df.to_dict(orient="records"):
        placement = str(rec["placement"])
        if placement not in per_placement:
            continue
        routed_match = per_placement[placement].loc[per_placement[placement]["dataset"] == rec["dataset"]]
        if routed_match.empty:
            continue
        routed = routed_match.iloc[0]
        rows.append(
            {
                "dataset": rec["dataset"],
                "speed": rec["speed"],
                "placement": placement,
                "family": rec["family"],
                "global_event_count": int(rec["event_count"]),
                "global_ipi_mean": float(rec["ipi_mean"]),
                "global_ipi_cv": float(rec["ipi_cv"]),
                "oracle_event_count": int(routed["event_count"]),
                "oracle_ipi_mean": float(routed["ipi_mean"]),
                "oracle_ipi_cv": float(routed["ipi_cv"]),
            }
        )
    routed_df = pd.DataFrame(rows).sort_values(["family", "placement", "speed", "dataset"]).reset_index(drop=True)
    routed_df["oracle_delta_ipi_cv"] = routed_df["global_ipi_cv"] - routed_df["oracle_ipi_cv"]
    routed_df["oracle_delta_event_count"] = routed_df["oracle_event_count"] - routed_df["global_event_count"]
    routed_df["family_oracle_event_count"] = np.where(
        routed_df["family"] == "hand",
        routed_df["oracle_event_count"],
        routed_df["global_event_count"],
    )
    routed_df["family_oracle_ipi_mean"] = np.where(
        routed_df["family"] == "hand",
        routed_df["oracle_ipi_mean"],
        routed_df["global_ipi_mean"],
    )
    routed_df["family_oracle_ipi_cv"] = np.where(
        routed_df["family"] == "hand",
        routed_df["oracle_ipi_cv"],
        routed_df["global_ipi_cv"],
    )
    routed_df["family_oracle_delta_ipi_cv"] = routed_df["global_ipi_cv"] - routed_df["family_oracle_ipi_cv"]

    predicted_available = False
    clf_path = Path(args.classifier_step_predictions).expanduser().resolve()
    if clf_path.exists():
        clf_df = pd.read_csv(clf_path)
        if {"dataset", "placement_true", "placement_pred"}.issubset(clf_df.columns):
            routed_pred = _mean_prob_majority(clf_df)
            routed_df = routed_df.merge(
                routed_pred[["dataset", "placement_true", "predicted_placement", "predicted_confidence"]],
                on="dataset",
                how="left",
            )
            pred_event_counts: List[float] = []
            pred_ipi_means: List[float] = []
            pred_ipi_cvs: List[float] = []
            for rec in routed_df.to_dict(orient="records"):
                pred_pl = rec.get("predicted_placement")
                if pred_pl not in per_placement:
                    pred_event_counts.append(float("nan"))
                    pred_ipi_means.append(float("nan"))
                    pred_ipi_cvs.append(float("nan"))
                    continue
                match = per_placement[str(pred_pl)].loc[per_placement[str(pred_pl)]["dataset"] == rec["dataset"]]
                if match.empty:
                    pred_event_counts.append(float("nan"))
                    pred_ipi_means.append(float("nan"))
                    pred_ipi_cvs.append(float("nan"))
                    continue
                row = match.iloc[0]
                pred_event_counts.append(float(row["event_count"]))
                pred_ipi_means.append(float(row["ipi_mean"]))
                pred_ipi_cvs.append(float(row["ipi_cv"]))
            routed_df["predicted_event_count"] = pred_event_counts
            routed_df["predicted_ipi_mean"] = pred_ipi_means
            routed_df["predicted_ipi_cv"] = pred_ipi_cvs
            routed_df["predicted_delta_ipi_cv"] = routed_df["global_ipi_cv"] - routed_df["predicted_ipi_cv"]
            routed_df["predicted_family"] = routed_df["predicted_placement"].map(_placement_family)
            routed_df["family_predicted_event_count"] = np.where(
                routed_df["predicted_family"] == "hand",
                routed_df["oracle_event_count"],
                routed_df["global_event_count"],
            )
            routed_df["family_predicted_ipi_mean"] = np.where(
                routed_df["predicted_family"] == "hand",
                routed_df["oracle_ipi_mean"],
                routed_df["global_ipi_mean"],
            )
            routed_df["family_predicted_ipi_cv"] = np.where(
                routed_df["predicted_family"] == "hand",
                routed_df["oracle_ipi_cv"],
                routed_df["global_ipi_cv"],
            )
            routed_df["family_predicted_delta_ipi_cv"] = routed_df["global_ipi_cv"] - routed_df["family_predicted_ipi_cv"]
            predicted_available = True

    placement_frames = [
        _summarize(routed_df, "global"),
        _summarize(routed_df, "oracle"),
        _summarize(routed_df, "family_oracle"),
    ]
    if predicted_available:
        placement_frames.append(_summarize(routed_df.dropna(subset=["predicted_ipi_cv"]).copy(), "predicted"))
        placement_frames.append(_summarize(routed_df.dropna(subset=["family_predicted_ipi_cv"]).copy(), "family_predicted"))
    placement_summary = pd.concat(placement_frames, ignore_index=True)

    family_summary = (
        placement_summary.groupby(["family", "route"], observed=False)
        .agg(
            n_datasets=("n_datasets", "sum"),
            mean_ipi_cv=("mean_ipi_cv", "mean"),
            mean_event_count_abs_dev=("mean_event_count_abs_dev", "mean"),
        )
        .reset_index()
        .sort_values(["family", "route"])
        .reset_index(drop=True)
    )

    mono_rows = []
    for route in ["global", "oracle", "family_oracle"]:
        subset = routed_df.rename(
            columns={
                f"{route}_ipi_mean": "route_ipi_mean",
            }
        )
        for row in _speed_monotonic_rows(subset, "route_ipi_mean"):
            row["route"] = route
            mono_rows.append(row)
    if predicted_available:
        for route in ["predicted", "family_predicted"]:
            subset = routed_df.dropna(subset=[f"{route}_ipi_mean"]).rename(columns={f"{route}_ipi_mean": "route_ipi_mean"})
            for row in _speed_monotonic_rows(subset, "route_ipi_mean"):
                row["route"] = route
                mono_rows.append(row)
    monotonic_df = pd.DataFrame(mono_rows)

    overall = _overall_summary(routed_df)

    routed_df.to_csv(out_dir / "per_dataset_comparison.csv", index=False)
    placement_summary.to_csv(out_dir / "placement_summary.csv", index=False)
    family_summary.to_csv(out_dir / "family_summary.csv", index=False)
    monotonic_df.to_csv(out_dir / "speed_monotonicity.csv", index=False)
    (out_dir / "aggregate.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    _write_summary(out_dir, overall, placement_summary, family_summary, monotonic_df, routed_df, predicted_available)
    print(out_dir)


if __name__ == "__main__":
    main()
