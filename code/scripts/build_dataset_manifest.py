#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


def _placement_from_folder(folder: str) -> str:
    if folder.startswith("iphone_walk_left_pocket_"):
        return "left_pocket"
    if folder.startswith("iphone_walk_handheld_"):
        return "handheld"
    if folder.startswith("iphone_walk_bag_"):
        return "bag"
    if folder.startswith("iphone_walk_switch_"):
        return "switch"
    if folder.startswith("iphone_walk_"):
        return "right_pocket"
    if folder.startswith("HS_"):
        return "public_unknown"
    return "unknown"


def _speed_from_folder(folder: str) -> str:
    for s in ["slow", "normal", "fast"]:
        if f"_{s}_" in folder:
            return s
    return "unknown"


def _source_from_folder(folder: str) -> str:
    if folder.startswith("HS_"):
        return "clinical_gait_public"
    if folder.startswith("iphone_walk_"):
        return "phyphox_iphone"
    return "unknown"


def _subject_from_folder(folder: str) -> str:
    # Clinical dataset folders look like HS_10_HS_10_1; subject is HS_10.
    if folder.startswith("HS_"):
        parts = folder.split("_")
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return folder
    if folder.startswith("iphone_walk_"):
        return "jerry"
    return "unknown"


def build_manifest(*, data_root: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for ds_dir in sorted(data_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        for data_dir in sorted(ds_dir.glob("Data *")):
            csv_path = data_dir / "Raw Data.csv"
            if not csv_path.exists():
                continue
            dataset_key = f"{ds_dir.name}/{data_dir.name}"
            rows.append(
                {
                    "dataset_key": dataset_key,
                    "source": _source_from_folder(ds_dir.name),
                    "subject_id": _subject_from_folder(ds_dir.name),
                    "session_id": data_dir.name,
                    "placement": _placement_from_folder(ds_dir.name),
                    "speed": _speed_from_folder(ds_dir.name),
                    "is_switch": "true" if ds_dir.name.startswith("iphone_walk_switch_") else "false",
                    "has_hsto_gt": "true" if ds_dir.name.startswith("HS_") else "false",
                    "notes": "",
                }
            )
    return rows


def main() -> None:
    data_root = REPO_ROOT / "data" / "raw"
    out_dir = REPO_ROOT / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "datasets.csv"

    rows = build_manifest(data_root=data_root)
    fieldnames = [
        "dataset_key",
        "source",
        "subject_id",
        "session_id",
        "placement",
        "speed",
        "is_switch",
        "has_hsto_gt",
        "notes",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(out_path)
    print("n_rows", len(rows))


if __name__ == "__main__":
    main()
