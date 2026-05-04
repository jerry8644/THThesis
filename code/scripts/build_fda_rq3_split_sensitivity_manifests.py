#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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
    FIELDNAMES,
    SOURCE_SUBJECTS,
    SUPPORT_KS,
    TARGET_SUBJECTS,
    _append_role_rows,
    _enrich_phone_rows,
    _read_csv,
    _role_row,
    _rows_for,
    _session_split,
    _stable_score,
    _write_csv,
)


DEFAULT_SPLIT_SEEDS = ["20260501", "20260502", "20260503", "20260504", "20260505"]


def _support_query_nested(
    target_rows: Sequence[Dict[str, str]],
    *,
    family_id: str,
    support_k: int,
    max_support_k: int,
    seed: str,
    group_by_subject: bool,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in target_rows:
        group = row["subject_id"] if group_by_subject else "target_domain"
        groups[group].append(row)

    support_ids: set[str] = set()
    max_support_ids: set[str] = set()
    for group, group_rows in groups.items():
        ordered = sorted(
            group_rows,
            key=lambda r: _stable_score("rq3_split_sensitivity", family_id, group, r["session_id"], r["phone"], seed=seed),
        )
        if len(ordered) <= max_support_k:
            raise ValueError(f"{family_id}: group {group} has only {len(ordered)} rows for max_support_k={max_support_k}")
        for row in ordered[:support_k]:
            support_ids.add(row["record_id"])
        for row in ordered[:max_support_k]:
            max_support_ids.add(row["record_id"])

    support = [row for row in target_rows if row["record_id"] in support_ids]
    query = [row for row in target_rows if row["record_id"] not in max_support_ids]
    if not support or not query:
        raise ValueError(f"{family_id}: support/query split is empty")
    return support, query


def _append_rq3_family(
    out: List[Dict[str, object]],
    *,
    rows: Sequence[Dict[str, str]],
    family_id: str,
    train_rows: Sequence[Dict[str, str]],
    target_rows: Sequence[Dict[str, str]],
    seed: str,
    group_by_subject: bool,
) -> None:
    max_k = max(SUPPORT_KS)
    for support_k in SUPPORT_KS:
        scenario_id = f"{family_id}_k{support_k}"
        support, query = _support_query_nested(
            target_rows,
            family_id=family_id,
            support_k=int(support_k),
            max_support_k=max_k,
            seed=seed,
            group_by_subject=group_by_subject,
        )
        _append_role_rows(out, train_rows, scenario_id=scenario_id, rq="RQ3", role="train", support_k=str(support_k))
        _append_role_rows(out, support, scenario_id=scenario_id, rq="RQ3", role="support", support_k=str(support_k))
        _append_role_rows(out, query, scenario_id=scenario_id, rq="RQ3", role="query", support_k=str(support_k))


def _build_rows(rows: Sequence[Dict[str, str]], seed: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for source_placement, target_placement in [("back", "thigh"), ("thigh", "back")]:
        family_id = f"rq3_placement_{source_placement}_to_{target_placement}"
        source_sessions = {
            row["session_id"] for row in _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
        }
        train_sessions, target_sessions = _session_split(
            [row for row in rows if row["session_id"] in source_sessions],
            family_id,
            seed,
        )
        train_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement, sessions=train_sessions)
        target_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=target_placement, sessions=target_sessions)
        _append_rq3_family(
            out,
            rows=rows,
            family_id=family_id,
            train_rows=train_rows,
            target_rows=target_rows,
            seed=seed,
            group_by_subject=False,
        )

        family_id = f"rq3_user_placement_{source_placement}_to_{target_placement}"
        train_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
        target_rows = _rows_for(rows, subjects=TARGET_SUBJECTS, placement=target_placement)
        _append_rq3_family(
            out,
            rows=rows,
            family_id=family_id,
            train_rows=train_rows,
            target_rows=target_rows,
            seed=seed,
            group_by_subject=True,
        )
    return out


def _validate(rows: Sequence[Dict[str, object]]) -> None:
    by_scenario: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)
    expected = {
        f"rq3_placement_back_to_thigh_k{k}" for k in SUPPORT_KS
    } | {
        f"rq3_placement_thigh_to_back_k{k}" for k in SUPPORT_KS
    } | {
        f"rq3_user_placement_back_to_thigh_k{k}" for k in SUPPORT_KS
    } | {
        f"rq3_user_placement_thigh_to_back_k{k}" for k in SUPPORT_KS
    }
    missing = expected - set(by_scenario)
    if missing:
        raise ValueError(f"missing scenarios: {sorted(missing)}")
    for scenario_id, scenario_rows in by_scenario.items():
        roles = {str(row["role"]) for row in scenario_rows}
        if roles != {"train", "support", "query"}:
            raise ValueError(f"{scenario_id}: expected train/support/query, got {sorted(roles)}")
        by_session: Dict[str, set[str]] = defaultdict(set)
        for row in scenario_rows:
            by_session[str(row["session_id"])].add(str(row["role"]))
        conflicts = {session: roles for session, roles in by_session.items() if len(roles) > 1}
        if conflicts:
            raise ValueError(f"{scenario_id}: session_id appears in conflicting roles: {list(conflicts.items())[:5]}")


def _summary_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scenario_id"]), str(row["role"]), str(row["placement"]))].append(row)
    out: List[Dict[str, object]] = []
    for (scenario_id, role, placement), group_rows in sorted(grouped.items()):
        out.append(
            {
                "scenario_id": scenario_id,
                "rq": "RQ3",
                "role": role,
                "placement": placement,
                "n_records": len(group_rows),
                "n_sessions": len({row["session_id"] for row in group_rows}),
                "n_subjects": len({row["subject_id"] for row in group_rows}),
                "n_ios": sum(1 for row in group_rows if row["phone"] == "ios"),
                "n_android": sum(1 for row in group_rows if row["phone"] == "android"),
            }
        )
    return out


def _write_readme(out_dir: Path, rows: Sequence[Dict[str, object]], seed: str) -> None:
    role_counts = Counter((row["rq"], row["role"]) for row in rows)
    lines = [
        "# RQ3 Split-Sensitivity Manifest",
        "",
        "This manifest is for checking whether RQ3 target adaptation remains stable under different support/query splits.",
        "",
        "## Design",
        "",
        "- Main RQ3 scenarios only: cross-placement and cross-user + cross-placement.",
        "- Train and query are fixed across k within each scenario family.",
        "- Support is nested: `k=2` is a subset of `k=4`, and `k=4` is a subset of `k=8`.",
        "- Query excludes all records used by the maximum support tier, so k sensitivity is not confounded by changing query records.",
        "",
        "## Scale",
        "",
        f"- split seed: `{seed}`",
        f"- scenarios: `{len({row['scenario_id'] for row in rows})}`",
        f"- manifest rows: `{len(rows)}`",
        f"- train rows: `{role_counts.get(('RQ3', 'train'), 0)}`",
        f"- support rows: `{role_counts.get(('RQ3', 'support'), 0)}`",
        f"- query rows: `{role_counts.get(('RQ3', 'query'), 0)}`",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build nested RQ3 split-sensitivity manifests for FDA.")
    parser.add_argument("--phone-index", default=str(REPO_ROOT / "results" / "fda_audit" / "phone_record_index.csv"))
    parser.add_argument("--fda-index", default=str(REPO_ROOT / "data" / "public_datasets" / "fda" / "index.csv"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "fda_splits" / "rq3_split_sensitivity"))
    parser.add_argument("--split-seed", action="append", default=[], help="Repeatable split seed. Default: five deterministic seeds.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_root = Path(str(args.output_dir)).expanduser().resolve()
    rows = _enrich_phone_rows(_read_csv(Path(args.phone_index).expanduser().resolve()), _read_csv(Path(args.fda_index).expanduser().resolve()))
    seeds = [str(s) for s in args.split_seed if str(s).strip()] or DEFAULT_SPLIT_SEEDS
    for seed in seeds:
        out_dir = out_root / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        split_rows = _build_rows(rows, seed)
        _validate(split_rows)
        _write_csv(out_dir / "split_manifest.csv", FIELDNAMES, split_rows)
        _write_csv(
            out_dir / "scenario_summary.csv",
            ["scenario_id", "rq", "role", "placement", "n_records", "n_sessions", "n_subjects", "n_ios", "n_android"],
            _summary_rows(split_rows),
        )
        _write_readme(out_dir, split_rows, seed)
        print(out_dir / "split_manifest.csv")
        print("manifest_rows", len(split_rows), "scenarios", len({row["scenario_id"] for row in split_rows}))


if __name__ == "__main__":
    main()
