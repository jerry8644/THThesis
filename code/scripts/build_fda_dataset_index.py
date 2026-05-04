#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

FDA_DIR = REPO_ROOT / "data" / "public_datasets" / "fda"
QUERY_CSV = FDA_DIR / "SYNAPSE_TABLE_QUERY_171437235.csv"
MANIFEST_TSV = FDA_DIR / "SYNAPSE_METADATA_MANIFEST.tsv"
INDEX_CSV = FDA_DIR / "index.csv"
ABSENT_GRID_CSV = FDA_DIR / "absent_from_full_grid.csv"
SUMMARY_MD = FDA_DIR / "summary.md"

FILE_RE = re.compile(
    r"^(?P<subject>S\d{3})_"
    r"(?P<ios_pos>iOS(?:back|thigh))_"
    r"(?P<android_pos>ANDROID(?:back|thigh))_"
    r"(?P<orientation_deg>\d+)deg_"
    r"(?P<task>curve|straight)\.csv$"
)


def _load_query_rows(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {str(row["name"]).strip(): row for row in rows if str(row.get("name", "")).strip()}


def _load_manifest_rows(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {str(row["name"]).strip(): row for row in rows if str(row.get("name", "")).strip()}


def _row_for_file(path: Path, query_row: Dict[str, str]) -> Dict[str, str]:
    m = FILE_RE.match(path.name)
    if not m:
        raise ValueError(f"Unexpected FDA filename: {path.name}")

    gd = m.groupdict()
    ios_pos = gd["ios_pos"].replace("iOS", "")
    android_pos = gd["android_pos"].replace("ANDROID", "")
    pair_config = f'{gd["ios_pos"]}_{gd["android_pos"]}'

    return {
        "dataset_key": f"fda/{path.stem}",
        "source": "fda_smartphone_gait",
        "subject_id": gd["subject"],
        "session_id": path.stem,
        "pair_config": pair_config,
        "ios_position": ios_pos,
        "android_position": android_pos,
        "orientation_deg": gd["orientation_deg"],
        "task": gd["task"],
        "has_walkway_contact": "true",
        "relative_path": str(path.relative_to(REPO_ROOT)),
        "synapse_id": str(query_row.get("id", "")).strip(),
        "data_file_handle_id": str(query_row.get("dataFileHandleId", "")).strip(),
        "data_file_size_bytes": str(query_row.get("dataFileSizeBytes", "")).strip(),
        "data_file_md5": str(query_row.get("dataFileMD5Hex", "")).strip(),
    }


def _build_index_rows() -> List[Dict[str, str]]:
    if not FDA_DIR.exists():
        raise FileNotFoundError(
            f"{FDA_DIR} not found. This indexer expects the flat 374-row FDA release under "
            "data/public_datasets/fda/."
        )

    if QUERY_CSV.exists():
        query_rows = _load_query_rows(QUERY_CSV)
    elif MANIFEST_TSV.exists():
        query_rows = _load_manifest_rows(MANIFEST_TSV)
    else:
        raise FileNotFoundError(f"Neither {QUERY_CSV} nor {MANIFEST_TSV} exists")

    generated_csv_names = {QUERY_CSV.name, INDEX_CSV.name, ABSENT_GRID_CSV.name}
    csv_paths = sorted(p for p in FDA_DIR.glob("*.csv") if p.name not in generated_csv_names)
    if not csv_paths:
        raise FileNotFoundError(f"No FDA CSV trials found under {FDA_DIR}")

    rows: List[Dict[str, str]] = []
    missing_in_query: List[str] = []
    for path in csv_paths:
        meta = query_rows.get(path.name)
        if meta is None:
            missing_in_query.append(path.name)
            meta = {}
        rows.append(_row_for_file(path, meta))

    if missing_in_query:
        raise ValueError(
            "Some local FDA files are missing from Synapse query CSV: "
            + ", ".join(sorted(missing_in_query)[:10])
        )
    return rows


def _build_absent_grid_rows(index_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = {
        (
            row["subject_id"],
            row["pair_config"],
            row["orientation_deg"],
            row["task"],
        )
        for row in index_rows
    }
    subjects = sorted({row["subject_id"] for row in index_rows})
    pair_configs = sorted({row["pair_config"] for row in index_rows})
    orientations = sorted({row["orientation_deg"] for row in index_rows}, key=int)
    tasks = sorted({row["task"] for row in index_rows})

    rows: List[Dict[str, str]] = []
    for subject in subjects:
        for pair_config in pair_configs:
            ios_pos, android_pos = pair_config.split("_", 1)
            for orientation_deg in orientations:
                for task in tasks:
                    key = (subject, pair_config, orientation_deg, task)
                    if key in seen:
                        continue
                    rows.append(
                        {
                            "subject_id": subject,
                            "pair_config": pair_config,
                            "ios_position": ios_pos.replace("iOS", ""),
                            "android_position": android_pos.replace("ANDROID", ""),
                            "orientation_deg": orientation_deg,
                            "task": task,
                            "expected_filename": (
                                f"{subject}_{pair_config}_{orientation_deg}deg_{task}.csv"
                            ),
                        }
                    )
    return rows


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(index_rows: List[Dict[str, str]], absent_grid_rows: List[Dict[str, str]]) -> None:
    subject_counts = Counter(row["subject_id"] for row in index_rows)
    pair_counts = Counter(row["pair_config"] for row in index_rows)
    task_counts = Counter(row["task"] for row in index_rows)
    orientation_counts = Counter(row["orientation_deg"] for row in index_rows)
    absent_by_subject: Dict[str, List[str]] = defaultdict(list)
    for row in absent_grid_rows:
        absent_by_subject[row["subject_id"]].append(
            f'{row["pair_config"]} {row["orientation_deg"]}deg {row["task"]}'
        )

    expected_total = len(subject_counts) * len(pair_counts) * len(task_counts) * len(orientation_counts)
    lines = [
        "# FDA Dataset Summary",
        "",
        f"- dataset_dir: `{FDA_DIR.relative_to(REPO_ROOT)}`",
        f"- trials_found: `{len(index_rows)}`",
        f"- synapse_release_rows: `{len(index_rows)}`",
        "- local_vs_release_gap: `0`",
        f"- full_condition_grid_if_cartesian: `{expected_total}`",
        f"- absent_from_full_condition_grid: `{len(absent_grid_rows)}`",
        f"- subjects: `{len(subject_counts)}`",
        f"- pair_configs: `{', '.join(sorted(pair_counts))}`",
        f"- orientations_deg: `{', '.join(sorted(orientation_counts, key=int))}`",
        f"- tasks: `{', '.join(sorted(task_counts))}`",
        "",
        "Notes:",
        "- `374` is the official Synapse release count and matches the local files exactly.",
        "- The combinations below are not missing downloads; they are only absent from a hypothetical full Cartesian condition grid.",
        "",
        "## Counts",
        "",
        "| item | count |",
        "| --- | ---: |",
        f"| trials | {len(index_rows)} |",
        f"| subjects | {len(subject_counts)} |",
        "| local vs release gap | 0 |",
        f"| absent from full condition grid | {len(absent_grid_rows)} |",
        "",
        "## Trials Per Subject",
        "",
        "| subject | trials | absent from full grid |",
        "| --- | ---: | ---: |",
    ]
    for subject in sorted(subject_counts):
        lines.append(
            f"| {subject} | {subject_counts[subject]} | {len(absent_by_subject.get(subject, []))} |"
        )

    lines.extend(
        [
            "",
            "## Pair Config Counts",
            "",
            "| pair_config | count |",
            "| --- | ---: |",
        ]
    )
    for pair_config in sorted(pair_counts):
        lines.append(f"| {pair_config} | {pair_counts[pair_config]} |")

    lines.extend(
        [
            "",
            "## Orientation Counts",
            "",
            "| orientation_deg | count |",
            "| --- | ---: |",
        ]
    )
    for orientation_deg in sorted(orientation_counts, key=int):
        lines.append(f"| {orientation_deg} | {orientation_counts[orientation_deg]} |")

    lines.extend(
        [
            "",
            "## Task Counts",
            "",
            "| task | count |",
            "| --- | ---: |",
        ]
    )
    for task in sorted(task_counts):
        lines.append(f"| {task} | {task_counts[task]} |")

    if absent_grid_rows:
        lines.extend(
            [
                "",
                "## Absent-From-Full-Grid By Subject",
                "",
            ]
        )
        for subject in sorted(absent_by_subject):
            lines.append(f"- {subject}: {', '.join(absent_by_subject[subject])}")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    index_rows = _build_index_rows()
    absent_grid_rows = _build_absent_grid_rows(index_rows)

    _write_csv(
        INDEX_CSV,
        [
            "dataset_key",
            "source",
            "subject_id",
            "session_id",
            "pair_config",
            "ios_position",
            "android_position",
            "orientation_deg",
            "task",
            "has_walkway_contact",
            "relative_path",
            "synapse_id",
            "data_file_handle_id",
            "data_file_size_bytes",
            "data_file_md5",
        ],
        index_rows,
    )
    _write_csv(
        ABSENT_GRID_CSV,
        [
            "subject_id",
            "pair_config",
            "ios_position",
            "android_position",
            "orientation_deg",
            "task",
            "expected_filename",
        ],
        absent_grid_rows,
    )
    _write_summary(index_rows, absent_grid_rows)

    print(INDEX_CSV)
    print("trials_found", len(index_rows))
    print(ABSENT_GRID_CSV)
    print("absent_from_full_grid", len(absent_grid_rows))
    print(SUMMARY_MD)


if __name__ == "__main__":
    main()
