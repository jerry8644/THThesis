#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

DEFAULT_SEED = "20260424"
SOURCE_SUBJECTS = [f"S{i:03d}" for i in range(1, 16)]
TARGET_SUBJECTS = [f"S{i:03d}" for i in range(16, 21)]
SUPPORT_KS = [2, 4, 8]
WITHIN_TRAIN_FRACTION = 0.8

FIELDNAMES = [
    "scenario_id",
    "rq",
    "role",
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


def _stable_score(*parts: object, seed: str = DEFAULT_SEED) -> float:
    text = "|".join([seed, *[str(p) for p in parts]])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(16**16 - 1)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _phone_signal_prefix(phone: str) -> str:
    if phone == "ios":
        return "ios"
    if phone == "android":
        return "and"
    raise ValueError(f"Unsupported phone value: {phone}")


def _enrich_phone_rows(phone_rows: List[Dict[str, str]], fda_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    by_session = {row["session_id"]: row for row in fda_rows}
    out: List[Dict[str, str]] = []
    for row in phone_rows:
        session_id = str(row["session_id"]).strip()
        meta = by_session.get(session_id)
        if meta is None:
            raise ValueError(f"phone_record_index row has no FDA index match: {session_id}")
        phone = str(row["phone"]).strip()
        merged = dict(row)
        merged["relative_path"] = meta["relative_path"]
        merged["signal_prefix"] = _phone_signal_prefix(phone)
        merged["record_id"] = f'fda/{session_id}/{phone}'
        merged["leakage_group"] = session_id
        out.append(merged)
    return out


def _subject_group(subject_id: str) -> str:
    if subject_id in SOURCE_SUBJECTS:
        return "source"
    if subject_id in TARGET_SUBJECTS:
        return "target"
    return "other"


def _rows_for(
    rows: Iterable[Dict[str, str]],
    *,
    subjects: Sequence[str] | None = None,
    placement: str | None = None,
    sessions: Iterable[str] | None = None,
) -> List[Dict[str, str]]:
    subject_set = set(subjects) if subjects is not None else None
    session_set = set(sessions) if sessions is not None else None
    out: List[Dict[str, str]] = []
    for row in rows:
        if subject_set is not None and row["subject_id"] not in subject_set:
            continue
        if placement is not None and row["placement"] != placement:
            continue
        if session_set is not None and row["session_id"] not in session_set:
            continue
        out.append(row)
    return out


def _session_split(rows: Sequence[Dict[str, str]], scenario_id: str, seed: str) -> Tuple[set[str], set[str]]:
    sessions = sorted({row["session_id"] for row in rows})
    train: set[str] = set()
    test: set[str] = set()
    for session_id in sessions:
        score = _stable_score(scenario_id, session_id, seed=seed)
        if score < WITHIN_TRAIN_FRACTION:
            train.add(session_id)
        else:
            test.add(session_id)
    if sessions and (not train or not test):
        ordered = sorted(sessions, key=lambda s: _stable_score("fallback", scenario_id, s, seed=seed))
        n_train = max(1, min(len(ordered) - 1, round(len(ordered) * WITHIN_TRAIN_FRACTION)))
        train = set(ordered[:n_train])
        test = set(ordered[n_train:])
    return train, test


def _role_row(
    row: Dict[str, str],
    *,
    scenario_id: str,
    rq: str,
    role: str,
    support_k: str = "",
) -> Dict[str, object]:
    subject_group = _subject_group(row["subject_id"])
    return {
        "scenario_id": scenario_id,
        "rq": rq,
        "role": role,
        "record_id": row["record_id"],
        "leakage_group": row["leakage_group"],
        "subject_id": row["subject_id"],
        "session_id": row["session_id"],
        "phone": row["phone"],
        "placement": row["placement"],
        "orientation_deg": row["orientation_deg"],
        "task": row["task"],
        "pair_config": row["pair_config"],
        "relative_path": row["relative_path"],
        "signal_prefix": row["signal_prefix"],
        "n_rows": row["n_rows"],
        "duration_sec": row["duration_sec"],
        "all_ic": row["all_ic"],
        "all_to": row["all_to"],
        "source_subject_group": "source" if subject_group == "source" else "",
        "target_subject_group": "target" if subject_group == "target" else "",
        "support_k": support_k,
    }


def _append_role_rows(
    out: List[Dict[str, object]],
    rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    rq: str,
    role: str,
    support_k: str = "",
) -> None:
    for row in sorted(rows, key=lambda r: (r["subject_id"], r["session_id"], r["phone"], r["placement"])):
        out.append(_role_row(row, scenario_id=scenario_id, rq=rq, role=role, support_k=support_k))


def _build_rq1(rows: Sequence[Dict[str, str]], seed: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []

    for placement in ["back", "thigh"]:
        scenario_id = f"rq1_within_{placement}"
        source_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=placement)
        train_sessions, test_sessions = _session_split(source_rows, scenario_id, seed)
        _append_role_rows(
            out,
            _rows_for(source_rows, sessions=train_sessions),
            scenario_id=scenario_id,
            rq="RQ1",
            role="train",
        )
        _append_role_rows(
            out,
            _rows_for(source_rows, sessions=test_sessions),
            scenario_id=scenario_id,
            rq="RQ1",
            role="test",
        )

        scenario_id = f"rq1_cross_user_{placement}"
        _append_role_rows(
            out,
            _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=placement),
            scenario_id=scenario_id,
            rq="RQ1",
            role="train",
        )
        _append_role_rows(
            out,
            _rows_for(rows, subjects=TARGET_SUBJECTS, placement=placement),
            scenario_id=scenario_id,
            rq="RQ1",
            role="test",
        )

    for source_placement, target_placement in [("back", "thigh"), ("thigh", "back")]:
        scenario_id = f"rq1_cross_placement_{source_placement}_to_{target_placement}"
        source_sessions = {
            row["session_id"] for row in _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
        }
        train_sessions, test_sessions = _session_split(
            [row for row in rows if row["session_id"] in source_sessions],
            scenario_id,
            seed,
        )
        _append_role_rows(
            out,
            _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement, sessions=train_sessions),
            scenario_id=scenario_id,
            rq="RQ1",
            role="train",
        )
        _append_role_rows(
            out,
            _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=target_placement, sessions=test_sessions),
            scenario_id=scenario_id,
            rq="RQ1",
            role="test",
        )

        scenario_id = f"rq1_cross_user_placement_{source_placement}_to_{target_placement}"
        _append_role_rows(
            out,
            _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement),
            scenario_id=scenario_id,
            rq="RQ1",
            role="train",
        )
        _append_role_rows(
            out,
            _rows_for(rows, subjects=TARGET_SUBJECTS, placement=target_placement),
            scenario_id=scenario_id,
            rq="RQ1",
            role="test",
        )

    return out


def _support_query_split(
    target_rows: Sequence[Dict[str, str]],
    *,
    scenario_id: str,
    support_k: int,
    seed: str,
    group_by_subject: bool,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in target_rows:
        group = row["subject_id"] if group_by_subject else "target_domain"
        groups[group].append(row)

    support_ids: set[str] = set()
    for group, group_rows in groups.items():
        ordered = sorted(
            group_rows,
            key=lambda r: _stable_score(scenario_id, support_k, group, r["session_id"], r["phone"], seed=seed),
        )
        if len(ordered) <= support_k:
            raise ValueError(f"{scenario_id}: group {group} has only {len(ordered)} rows for support_k={support_k}")
        for row in ordered[:support_k]:
            support_ids.add(row["record_id"])

    support = [row for row in target_rows if row["record_id"] in support_ids]
    query = [row for row in target_rows if row["record_id"] not in support_ids]
    if not support or not query:
        raise ValueError(f"{scenario_id}: support/query split is empty")
    return support, query


def _build_rq3(rows: Sequence[Dict[str, str]], seed: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []

    for support_k in SUPPORT_KS:
        support_k_str = str(support_k)
        for placement in ["back", "thigh"]:
            scenario_id = f"rq3_user_{placement}_k{support_k}"
            train_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=placement)
            target_rows = _rows_for(rows, subjects=TARGET_SUBJECTS, placement=placement)
            support, query = _support_query_split(
                target_rows,
                scenario_id=scenario_id,
                support_k=support_k,
                seed=seed,
                group_by_subject=True,
            )
            _append_role_rows(out, train_rows, scenario_id=scenario_id, rq="RQ3", role="train", support_k=support_k_str)
            _append_role_rows(out, support, scenario_id=scenario_id, rq="RQ3", role="support", support_k=support_k_str)
            _append_role_rows(out, query, scenario_id=scenario_id, rq="RQ3", role="query", support_k=support_k_str)

        for source_placement, target_placement in [("back", "thigh"), ("thigh", "back")]:
            scenario_id = f"rq3_placement_{source_placement}_to_{target_placement}_k{support_k}"
            source_sessions = {
                row["session_id"] for row in _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
            }
            train_sessions, target_sessions = _session_split(
                [row for row in rows if row["session_id"] in source_sessions],
                scenario_id,
                seed,
            )
            train_rows = _rows_for(
                rows,
                subjects=SOURCE_SUBJECTS,
                placement=source_placement,
                sessions=train_sessions,
            )
            target_rows = _rows_for(
                rows,
                subjects=SOURCE_SUBJECTS,
                placement=target_placement,
                sessions=target_sessions,
            )
            support, query = _support_query_split(
                target_rows,
                scenario_id=scenario_id,
                support_k=support_k,
                seed=seed,
                group_by_subject=False,
            )
            _append_role_rows(out, train_rows, scenario_id=scenario_id, rq="RQ3", role="train", support_k=support_k_str)
            _append_role_rows(out, support, scenario_id=scenario_id, rq="RQ3", role="support", support_k=support_k_str)
            _append_role_rows(out, query, scenario_id=scenario_id, rq="RQ3", role="query", support_k=support_k_str)

            scenario_id = f"rq3_user_placement_{source_placement}_to_{target_placement}_k{support_k}"
            train_rows = _rows_for(rows, subjects=SOURCE_SUBJECTS, placement=source_placement)
            target_rows = _rows_for(rows, subjects=TARGET_SUBJECTS, placement=target_placement)
            support, query = _support_query_split(
                target_rows,
                scenario_id=scenario_id,
                support_k=support_k,
                seed=seed,
                group_by_subject=True,
            )
            _append_role_rows(out, train_rows, scenario_id=scenario_id, rq="RQ3", role="train", support_k=support_k_str)
            _append_role_rows(out, support, scenario_id=scenario_id, rq="RQ3", role="support", support_k=support_k_str)
            _append_role_rows(out, query, scenario_id=scenario_id, rq="RQ3", role="query", support_k=support_k_str)

    return out


def _validate(rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError("split_manifest is empty")

    required = ["relative_path", "signal_prefix", "leakage_group"]
    for row in rows:
        for key in required:
            if not str(row.get(key, "")).strip():
                raise ValueError(f"row missing {key}: {row}")

    by_scenario: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)

    expected_rq1 = {
        "rq1_within_back",
        "rq1_within_thigh",
        "rq1_cross_user_back",
        "rq1_cross_user_thigh",
        "rq1_cross_placement_back_to_thigh",
        "rq1_cross_placement_thigh_to_back",
        "rq1_cross_user_placement_back_to_thigh",
        "rq1_cross_user_placement_thigh_to_back",
    }
    expected_rq3 = set()
    for k in SUPPORT_KS:
        expected_rq3.update(
            {
                f"rq3_user_back_k{k}",
                f"rq3_user_thigh_k{k}",
                f"rq3_placement_back_to_thigh_k{k}",
                f"rq3_placement_thigh_to_back_k{k}",
                f"rq3_user_placement_back_to_thigh_k{k}",
                f"rq3_user_placement_thigh_to_back_k{k}",
            }
        )
    missing = (expected_rq1 | expected_rq3) - set(by_scenario)
    if missing:
        raise ValueError(f"missing scenarios: {sorted(missing)}")

    for scenario_id, scenario_rows in by_scenario.items():
        roles = {str(row["role"]) for row in scenario_rows}
        expected_roles = {"train", "test"} if scenario_id.startswith("rq1_") else {"train", "support", "query"}
        if roles != expected_roles:
            raise ValueError(f"{scenario_id}: expected roles {sorted(expected_roles)}, got {sorted(roles)}")

        role_by_session: Dict[str, set[str]] = defaultdict(set)
        for row in scenario_rows:
            role_by_session[str(row["session_id"])].add(str(row["role"]))
        conflicts = {session: roles for session, roles in role_by_session.items() if len(roles) > 1}
        if conflicts:
            preview = list(conflicts.items())[:5]
            raise ValueError(f"{scenario_id}: session_id appears in conflicting roles: {preview}")

        if scenario_id.startswith("rq3_"):
            support_sessions = {str(row["session_id"]) for row in scenario_rows if row["role"] == "support"}
            query_sessions = {str(row["session_id"]) for row in scenario_rows if row["role"] == "query"}
            if not support_sessions or not query_sessions:
                raise ValueError(f"{scenario_id}: support/query cannot be empty")
            if support_sessions & query_sessions:
                raise ValueError(f"{scenario_id}: support/query session overlap")


def _summary_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["scenario_id"]),
            str(row["role"]),
            str(row["placement"]),
            str(row["task"]),
            str(row["orientation_deg"]),
        )
        grouped[key].append(row)

    out: List[Dict[str, object]] = []
    for (scenario_id, role, placement, task, orientation_deg), group_rows in sorted(grouped.items()):
        out.append(
            {
                "scenario_id": scenario_id,
                "rq": group_rows[0]["rq"],
                "role": role,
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


def _write_readme(out_dir: Path, rows: Sequence[Dict[str, object]], seed: str) -> None:
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)
    role_counts = Counter((row["rq"], row["role"]) for row in rows)
    lines = [
        "# RQ1/RQ3 FDA Pilot Split Manifest",
        "",
        "This split manifest is for the FDA smartphone gait dataset pilot.",
        "",
        "## Purpose",
        "",
        "- RQ1 measures the generalization gap under cross-user and cross-placement domain shift.",
        "- RQ3 measures whether few-shot target adaptation can recover the RQ1 drop.",
        "- `session_id` is the leakage group. No scenario places the same session in more than one role.",
        "",
        "## Files",
        "",
        "- `split_manifest.csv`: row-level train/support/query/test assignment for each scenario.",
        "- `scenario_summary.csv`: counts by scenario, role, placement, task, and orientation.",
        "",
        "## Fixed Defaults",
        "",
        f"- seed: `{seed}`",
        f"- source subjects: `{', '.join(SOURCE_SUBJECTS)}`",
        f"- target subjects: `{', '.join(TARGET_SUBJECTS)}`",
        f"- support tiers: `{', '.join(str(k) for k in SUPPORT_KS)}` records per target subject/domain",
        "",
        "## Role Meanings",
        "",
        "- `train`: source-domain training records.",
        "- `test`: held-out evaluation records without target adaptation.",
        "- `support`: few-shot target adaptation records.",
        "- `query`: held-out target evaluation records after adaptation.",
        "",
        "## Scale Check",
        "",
        f"- scenarios: `{len(by_scenario)}`",
        f"- manifest rows: `{len(rows)}`",
        f"- RQ1 train rows: `{role_counts.get(('RQ1', 'train'), 0)}`",
        f"- RQ1 test rows: `{role_counts.get(('RQ1', 'test'), 0)}`",
        f"- RQ3 train rows: `{role_counts.get(('RQ3', 'train'), 0)}`",
        f"- RQ3 support rows: `{role_counts.get(('RQ3', 'support'), 0)}`",
        f"- RQ3 query rows: `{role_counts.get(('RQ3', 'query'), 0)}`",
        "",
        "## Important Interpretation",
        "",
        "The reference target should be described as `contact-edge reference`: contact 0->1 is IC / HS-like timing, and contact 1->0 is TO-like timing. This is not a force-plate GRF gold standard.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FDA RQ1/RQ3 pilot split manifests.")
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
        default=str(REPO_ROOT / "results" / "fda_splits" / "rq1_rq3_pilot"),
    )
    parser.add_argument("--seed", default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    phone_index = Path(args.phone_index).expanduser().resolve()
    fda_index = Path(args.fda_index).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _enrich_phone_rows(_read_csv(phone_index), _read_csv(fda_index))
    split_rows = _build_rq1(rows, str(args.seed)) + _build_rq3(rows, str(args.seed))
    _validate(split_rows)

    summary_rows = _summary_rows(split_rows)
    _write_csv(out_dir / "split_manifest.csv", FIELDNAMES, split_rows)
    _write_csv(
        out_dir / "scenario_summary.csv",
        [
            "scenario_id",
            "rq",
            "role",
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
    _write_readme(out_dir, split_rows, str(args.seed))

    print(out_dir / "split_manifest.csv")
    print("manifest_rows", len(split_rows))
    print("scenarios", len({row["scenario_id"] for row in split_rows}))
    print(out_dir / "scenario_summary.csv")
    print(out_dir / "README.md")


if __name__ == "__main__":
    main()
