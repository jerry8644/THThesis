#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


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

from build_fda_rq1_rq3_split_manifest import (  # noqa: E402
    DEFAULT_SEED,
    SOURCE_SUBJECTS,
    TARGET_SUBJECTS,
    _append_role_rows,
    _enrich_phone_rows,
    _read_csv,
    _rows_for,
    _session_split,
    _write_csv,
)


FIELDNAMES = [
    "scenario_id",
    "rq",
    "role",
    "model_variant",
    "record_id",
    "leakage_group",
    "subject_id",
    "session_id",
    "phone",
    "placement",
    "orientation_deg",
    "task",
    "pair_config",
    "relative_path",
    "signal_prefix",
    "n_rows",
    "duration_sec",
    "all_ic",
    "all_to",
    "source_subject_group",
    "target_subject_group",
    "support_k",
]

LEGACY_MODEL_VARIANTS = [
    "placement_specific_raw",
    "pooled_raw",
    "pooled_neural",
    "pooled_neural_sequence",
    "shared_backbone_supervised",
    "shared_backbone_domain_invariant",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
    "normalized_pooled_proxy",
]
REUSE_MODEL_VARIANTS = [
    "placement_specific_raw",
    "pooled_raw",
    "pooled_neural",
    "pooled_neural_sequence",
    "pooled_sequence_frozen_head",
    "domain_invariant_sequence_frozen_head",
    "shared_backbone_sequence_supervised",
    "shared_backbone_sequence_domain_invariant",
    "normalized_pooled_proxy",
]
MODEL_VARIANTS = LEGACY_MODEL_VARIANTS


def _tag_variant(rows: Sequence[Dict[str, object]], model_variant: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for row in rows:
        tagged = dict(row)
        tagged["model_variant"] = model_variant
        out.append(tagged)
    return out


def _role_rows(
    rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    role: str,
    model_variant: str,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    _append_role_rows(out, rows, scenario_id=scenario_id, rq="RQ2", role=role)
    return _tag_variant(out, model_variant)


def _both_placements(rows: Sequence[Dict[str, str]], subjects: Sequence[str], sessions: Iterable[str] | None = None) -> List[Dict[str, str]]:
    subject_set = set(subjects)
    session_set = set(sessions) if sessions is not None else None
    return [
        row
        for row in rows
        if row["subject_id"] in subject_set
        and row["placement"] in {"back", "thigh"}
        and (session_set is None or row["session_id"] in session_set)
    ]


def _variant_train_rows(
    rows: Sequence[Dict[str, str]],
    *,
    source_placement: str,
    target_placement: str,
    train_sessions: Iterable[str] | None,
    model_variants: Sequence[str],
    strict_source_only: bool = False,
) -> Dict[str, List[Dict[str, str]]]:
    train_session_set = set(train_sessions) if train_sessions is not None else None
    placement_specific = _rows_for(
        rows,
        subjects=SOURCE_SUBJECTS,
        placement=source_placement,
        sessions=train_session_set,
    )
    pooled = _both_placements(rows, SOURCE_SUBJECTS, sessions=train_session_set)
    out: Dict[str, List[Dict[str, str]]] = {}
    for model_variant in model_variants:
        if model_variant == "placement_specific_raw" or strict_source_only:
            out[model_variant] = placement_specific
        else:
            out[model_variant] = pooled
    return out


def _add_scenario(
    out: List[Dict[str, object]],
    rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    source_placement: str,
    target_placement: str,
    test_rows: Sequence[Dict[str, str]],
    train_sessions: Iterable[str] | None,
    model_variants: Sequence[str],
    strict_source_only: bool = False,
) -> None:
    for model_variant, train_rows in _variant_train_rows(
        rows,
        source_placement=source_placement,
        target_placement=target_placement,
        train_sessions=train_sessions,
        model_variants=model_variants,
        strict_source_only=strict_source_only,
    ).items():
        if not train_rows:
            raise ValueError(f"{scenario_id}/{model_variant}: no train rows")
        out.extend(
            _role_rows(
                train_rows,
                scenario_id=scenario_id,
                role="train",
                model_variant=model_variant,
            )
        )

    if not test_rows:
        raise ValueError(f"{scenario_id}: no test rows")
    out.extend(_role_rows(test_rows, scenario_id=scenario_id, role="test", model_variant="all"))


def _build_rq2(
    rows: Sequence[Dict[str, str]],
    seed: str,
    *,
    model_variants: Sequence[str] = MODEL_VARIANTS,
    include_strict_placement: bool = False,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []

    for placement in ["back", "thigh"]:
        scenario_id = f"rq2_within_{placement}"
        source_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=placement)
        train_sessions, test_sessions = _session_split(source_rows, scenario_id, seed)
        _add_scenario(
            out,
            rows,
            scenario_id=scenario_id,
            source_placement=placement,
            target_placement=placement,
            test_rows=_rows_for(source_rows, sessions=test_sessions),
            train_sessions=train_sessions,
            model_variants=model_variants,
        )

        scenario_id = f"rq2_cross_user_{placement}"
        _add_scenario(
            out,
            rows,
            scenario_id=scenario_id,
            source_placement=placement,
            target_placement=placement,
            test_rows=_rows_for(rows, subjects=TARGET_SUBJECTS, placement=placement),
            train_sessions=None,
            model_variants=model_variants,
        )

    for source_placement, target_placement in [("back", "thigh"), ("thigh", "back")]:
        scenario_id = f"rq2_cross_placement_{source_placement}_to_{target_placement}"
        source_sessions = {
            row["session_id"]
            for row in _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
        }
        train_sessions, test_sessions = _session_split(
            [row for row in rows if row["session_id"] in source_sessions],
            scenario_id,
            seed,
        )
        _add_scenario(
            out,
            rows,
            scenario_id=scenario_id,
            source_placement=source_placement,
            target_placement=target_placement,
            test_rows=_rows_for(rows, subjects=SOURCE_SUBJECTS, placement=target_placement, sessions=test_sessions),
            train_sessions=train_sessions,
            model_variants=model_variants,
        )

        scenario_id = f"rq2_cross_user_placement_{source_placement}_to_{target_placement}"
        _add_scenario(
            out,
            rows,
            scenario_id=scenario_id,
            source_placement=source_placement,
            target_placement=target_placement,
            test_rows=_rows_for(rows, subjects=TARGET_SUBJECTS, placement=target_placement),
            train_sessions=None,
            model_variants=model_variants,
        )

        if include_strict_placement:
            scenario_id = f"strict_{source_placement}_to_{target_placement}"
            source_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
            train_sessions, test_sessions = _session_split(source_rows, scenario_id, seed)
            _add_scenario(
                out,
                rows,
                scenario_id=scenario_id,
                source_placement=source_placement,
                target_placement=target_placement,
                test_rows=_rows_for(rows, subjects=SOURCE_SUBJECTS, placement=target_placement, sessions=test_sessions),
                train_sessions=train_sessions,
                model_variants=model_variants,
                strict_source_only=True,
            )

    return out


def _validate(rows: Sequence[Dict[str, object]], *, model_variants: Sequence[str] = MODEL_VARIANTS) -> None:
    if not rows:
        raise ValueError("RQ2 split manifest is empty")
    by_scenario: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)

    expected = {
        "rq2_within_back",
        "rq2_within_thigh",
        "rq2_cross_user_back",
        "rq2_cross_user_thigh",
        "rq2_cross_placement_back_to_thigh",
        "rq2_cross_placement_thigh_to_back",
        "rq2_cross_user_placement_back_to_thigh",
        "rq2_cross_user_placement_thigh_to_back",
    }
    if "strict_back_to_thigh" in by_scenario or "strict_thigh_to_back" in by_scenario:
        expected |= {"strict_back_to_thigh", "strict_thigh_to_back"}
    missing = expected - set(by_scenario)
    if missing:
        raise ValueError(f"missing RQ2 scenarios: {sorted(missing)}")

    for scenario_id, scenario_rows in by_scenario.items():
        roles = {str(row["role"]) for row in scenario_rows}
        if roles != {"train", "test"}:
            raise ValueError(f"{scenario_id}: expected train/test roles, got {sorted(roles)}")
        variants = {str(row["model_variant"]) for row in scenario_rows if row["role"] == "train"}
        if variants != set(model_variants):
            raise ValueError(f"{scenario_id}: expected train variants {list(model_variants)}, got {sorted(variants)}")

        if str(scenario_id).startswith("strict_"):
            train_placements = {str(row["placement"]) for row in scenario_rows if row["role"] == "train"}
            test_placements = {str(row["placement"]) for row in scenario_rows if row["role"] == "test"}
            if len(train_placements) != 1 or len(test_placements) != 1 or train_placements & test_placements:
                raise ValueError(
                    f"{scenario_id}: strict placement diagnostic expected disjoint single-placement train/test, "
                    f"got train={sorted(train_placements)} test={sorted(test_placements)}"
                )

        test_sessions = {str(row["session_id"]) for row in scenario_rows if row["role"] == "test"}
        for model_variant in model_variants:
            train_sessions = {
                str(row["session_id"])
                for row in scenario_rows
                if row["role"] == "train" and row["model_variant"] == model_variant
            }
            overlap = train_sessions & test_sessions
            if overlap:
                preview = sorted(overlap)[:5]
                raise ValueError(f"{scenario_id}/{model_variant}: train/test session overlap: {preview}")


def _summary_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str, str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["scenario_id"]),
                str(row["role"]),
                str(row["model_variant"]),
                str(row["placement"]),
                str(row["task"]),
                str(row["orientation_deg"]),
            )
        ].append(row)

    out: List[Dict[str, object]] = []
    for (scenario_id, role, model_variant, placement, task, orientation_deg), group_rows in sorted(grouped.items()):
        out.append(
            {
                "scenario_id": scenario_id,
                "rq": "RQ2",
                "role": role,
                "model_variant": model_variant,
                "placement": placement,
                "task": task,
                "orientation_deg": orientation_deg,
                "n_records": len(group_rows),
                "n_sessions": len({row["session_id"] for row in group_rows}),
                "n_subjects": len({row["subject_id"] for row in group_rows}),
                "n_ios": sum(1 for row in group_rows if row["phone"] == "ios"),
                "n_android": sum(1 for row in group_rows if row["phone"] == "android"),
            }
        )
    return out


def _write_readme(out_dir: Path, rows: Sequence[Dict[str, object]], seed: str, model_variants: Sequence[str]) -> None:
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)
    role_counts = Counter((row["role"], row["model_variant"]) for row in rows)
    lines = [
        "# RQ2 FDA Shared-Backbone Split Manifest",
        "",
        "This split manifest supports the RQ2 learned shared-backbone comparison on the FDA smartphone gait dataset.",
        "",
        "## Purpose",
        "",
        "- RQ2 asks whether a learned, frozen shared backbone representation supports unseen users and placements more robustly than raw placement-specific or ordinary pooled training.",
        "- No target support/query split is created here. RQ2 measures representation generalization before target adaptation.",
        "- `session_id` is the leakage group. No scenario places the same session in train and test for any model variant.",
        "",
        "## Model Variant Meanings",
        "",
        "- `placement_specific_raw`: raw temporal-window event model trained on the source placement only.",
        "- `pooled_raw`: raw temporal-window event model trained on source subjects across both FDA placements.",
        "- `pooled_neural`: neural event model trained end-to-end on the same pooled source records.",
        "- `pooled_neural_sequence`: V2 sequence neural event model trained end-to-end on pooled source records.",
        "- `pooled_sequence_frozen_head`: V2 sequence backbone trained with event loss, frozen, then reused through a simple per-sample event head on `Z[t]`.",
        "- `domain_invariant_sequence_frozen_head`: V2 sequence backbone trained with event loss plus placement-confusion, frozen, then reused through the same simple event head.",
        "- `shared_backbone_supervised`: event-supervised neural backbone, frozen before fitting a simple event head on representation `z`.",
        "- `shared_backbone_domain_invariant`: event-supervised neural backbone with domain-confusion training, frozen before fitting a simple event head on `z`.",
        "- `shared_backbone_sequence_supervised`: legacy alias for the supervised frozen sequence-backbone ablation.",
        "- `shared_backbone_sequence_domain_invariant`: legacy alias for the domain-invariant frozen sequence-backbone proposed method.",
        "- `normalized_pooled_proxy`: legacy normalized pooled diagnostic; this is not the formal shared-representation arm.",
        "",
        "## Files",
        "",
        "- `split_manifest.csv`: row-level train/test assignment by scenario and model variant.",
        "- `scenario_summary.csv`: counts by scenario, role, model variant, placement, task, and orientation.",
        "",
        "## Fixed Defaults",
        "",
        f"- seed: `{seed}`",
        f"- source subjects: `{', '.join(SOURCE_SUBJECTS)}`",
        f"- target subjects: `{', '.join(TARGET_SUBJECTS)}`",
        "",
        "## Scale Check",
        "",
        f"- scenarios: `{len(by_scenario)}`",
        f"- manifest rows: `{len(rows)}`",
    ]
    for model_variant in ["all", *model_variants]:
        n = role_counts.get(("train", model_variant), 0) + role_counts.get(("test", model_variant), 0)
        if n:
            lines.append(f"- rows for `{model_variant}`: `{n}`")
    lines.extend(
        [
            "",
            "## Important Interpretation",
            "",
            "`normalized_pooled_proxy` preserves the old RQ2 pilot idea but is downgraded to a preliminary diagnostic. The formal RQ2 evidence must come from the frozen-backbone variants because they define an explicit representation `z = f_theta(x)`.",
            "",
            "Scenarios with `strict_` in the name are placement-transfer diagnostics: train rows contain only the source placement and test rows contain only the target placement. Non-strict scenarios may train pooled/shared variants on both FDA placements and should be interpreted as known-placement source-domain reuse.",
            "",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FDA RQ2 pilot split manifests.")
    parser.add_argument(
        "--phone-index",
        default=str(REPO_ROOT / "results" / "fda_audit" / "phone_record_index.csv"),
    )
    parser.add_argument(
        "--fda-index",
        default=str(REPO_ROOT / "data" / "public_datasets" / "fda" / "index.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "results" / "fda_splits" / "rq2_pilot"),
    )
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--variant-set", choices=["legacy", "reuse"], default="legacy")
    parser.add_argument("--include-strict-placement", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    phone_index = Path(args.phone_index).expanduser().resolve()
    fda_index = Path(args.fda_index).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_variants = REUSE_MODEL_VARIANTS if str(args.variant_set) == "reuse" else LEGACY_MODEL_VARIANTS

    rows = _enrich_phone_rows(_read_csv(phone_index), _read_csv(fda_index))
    split_rows = _build_rq2(
        rows,
        str(args.seed),
        model_variants=model_variants,
        include_strict_placement=bool(args.include_strict_placement),
    )
    _validate(split_rows, model_variants=model_variants)
    summary_rows = _summary_rows(split_rows)

    _write_csv(out_dir / "split_manifest.csv", FIELDNAMES, split_rows)
    _write_csv(
        out_dir / "scenario_summary.csv",
        [
            "scenario_id",
            "rq",
            "role",
            "model_variant",
            "placement",
            "task",
            "orientation_deg",
            "n_records",
            "n_sessions",
            "n_subjects",
            "n_ios",
            "n_android",
        ],
        summary_rows,
    )
    _write_readme(out_dir, split_rows, str(args.seed), model_variants)

    print(out_dir / "split_manifest.csv")
    print("manifest_rows", len(split_rows))
    print("scenarios", len({row["scenario_id"] for row in split_rows}))
    print(out_dir / "scenario_summary.csv")
    print(out_dir / "README.md")


if __name__ == "__main__":
    main()
