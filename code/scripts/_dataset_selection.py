from __future__ import annotations

import csv
import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class DatasetSelection:
    dataset_keys: List[str]  # "<folder>/Data N"


def _normalize_globs(globs: Sequence[str]) -> List[str]:
    out: List[str] = []
    for g in globs:
        g2 = str(g).strip()
        if not g2:
            continue
        out.append(g2)
    return out


def load_manifest(manifest_csv: Path) -> List[str]:
    rows: List[str] = []
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if "dataset_key" not in (r.fieldnames or []):
            raise ValueError(f"manifest missing dataset_key column: {manifest_csv}")
        for row in r:
            k = str(row.get("dataset_key", "")).strip()
            if k:
                rows.append(k)
    if not rows:
        raise FileNotFoundError(f"manifest has no dataset_key rows: {manifest_csv}")
    return rows


def filter_by_prefix(dataset_keys: Iterable[str], prefixes: Sequence[str]) -> List[str]:
    px = [p.strip() for p in prefixes if str(p).strip()]
    if not px:
        return list(dataset_keys)
    out: List[str] = []
    for k in dataset_keys:
        folder = k.split("/")[0]
        if any(folder.startswith(p) for p in px):
            out.append(k)
    return out


def filter_by_glob(dataset_keys: Iterable[str], globs: Sequence[str]) -> List[str]:
    gs = _normalize_globs(globs)
    if not gs:
        return list(dataset_keys)

    out: List[str] = []
    for k in dataset_keys:
        folder = k.split("/")[0]
        ok = False
        for pat in gs:
            # If pattern includes '/', match against full dataset_key.
            # Otherwise match folder-only (common use: iphone_walk_switch_*).
            if "/" in pat:
                ok = fnmatch.fnmatch(k, pat)
            else:
                ok = fnmatch.fnmatch(folder, pat)
            if ok:
                break
        if ok:
            out.append(k)
    return out


def discover_phyphox_datasets(data_root: Path) -> List[str]:
    csv_paths = sorted(data_root.glob("*/Data */Raw Data.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSVs found under {data_root}/*/Data */Raw Data.csv")
    keys: List[str] = []
    for p in csv_paths:
        # .../data/raw/<folder>/Data N/Raw Data.csv -> "<folder>/Data N"
        folder = p.parent.parent.name
        data_dir = p.parent.name
        keys.append(f"{folder}/{data_dir}")
    return keys


def require_explicit_selection(
    *,
    manifest: str,
    dataset_globs: Sequence[str],
    dataset_prefixes: Sequence[str],
) -> None:
    if str(manifest).strip():
        return
    if any(str(x).strip() for x in dataset_globs):
        return
    if any(str(x).strip() for x in dataset_prefixes):
        return
    raise SystemExit(
        "Dataset selection is required: provide --manifest, --dataset-glob, or --dataset-prefix "
        "(fail-fast to prevent accidentally running on unintended datasets like HS_*)."
    )


def select_datasets(
    *,
    data_root: Path,
    manifest: str,
    dataset_globs: Sequence[str],
    dataset_prefixes: Sequence[str],
) -> DatasetSelection:
    require_explicit_selection(
        manifest=manifest, dataset_globs=dataset_globs, dataset_prefixes=dataset_prefixes
    )

    if str(manifest).strip():
        keys = load_manifest(Path(manifest).expanduser().resolve())
    else:
        keys = discover_phyphox_datasets(data_root)
        keys = filter_by_prefix(keys, dataset_prefixes)
        keys = filter_by_glob(keys, dataset_globs)

    if not keys:
        raise SystemExit("No datasets matched selection.")
    return DatasetSelection(dataset_keys=sorted(dict.fromkeys(keys)))


def dataset_keys_to_csv_paths(repo_root: Path, dataset_keys: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    for k in dataset_keys:
        out.append(repo_root / "data" / "raw" / k / "Raw Data.csv")
    return out

