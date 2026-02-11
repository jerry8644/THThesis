#!/usr/bin/env python3
"""
Extract phyphox ZIP exports (Acceleration without g) into our standardized layout:

data/raw/<mode>/Data <k>/Raw Data.csv
data/raw/<mode>/Data <k>/meta/{device.csv,time.csv}

We keep the original ZIP in place, but ensure downstream scripts can run without
manual renaming/unzipping.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class ExtractResult:
    zip_path: Path
    out_dir: Path
    extracted: List[str]
    skipped_existing: List[str]
    missing: List[str]


def _is_under_data_raw(p: Path) -> bool:
    try:
        p.resolve().relative_to(REPO_ROOT / "data" / "raw")
        return True
    except Exception:
        return False


def _scan_zip_paths(root: Path) -> List[Path]:
    if not root.exists():
        return []
    zips = sorted(root.glob("*/Data */*.zip"))
    out: List[Path] = []
    for z in zips:
        name = z.name.lower()
        if "acceleration without g" in name and z.suffix.lower() == ".zip":
            out.append(z)
    return out


def _extract_one(zip_path: Path, *, force: bool = False) -> ExtractResult:
    out_dir = zip_path.parent
    want = ["Raw Data.csv", "meta/device.csv", "meta/time.csv"]
    extracted: List[str] = []
    skipped_existing: List[str] = []
    missing: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for member in want:
            if member not in names:
                missing.append(member)
                continue
            out_path = out_dir / member
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and not force:
                skipped_existing.append(member)
                continue
            with zf.open(member, "r") as src, out_path.open("wb") as dst:
                dst.write(src.read())
            extracted.append(member)

    return ExtractResult(
        zip_path=zip_path,
        out_dir=out_dir,
        extracted=extracted,
        skipped_existing=skipped_existing,
        missing=missing,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract phyphox ZIP exports into standardized Raw Data.csv layout.")
    p.add_argument("--root", default="data/raw", help="Root to scan (default: data/raw)")
    p.add_argument("--only-prefix", action="append", default=[], help="Only process datasets whose path starts with prefix.")
    p.add_argument("--force", action="store_true", help="Overwrite existing extracted files.")
    p.add_argument("--out-report", default="", help="Write a markdown report under results/.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    root = Path(args.root)
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    if not _is_under_data_raw(root):
        raise SystemExit(f"--root must be under {REPO_ROOT/'data/raw'} (got: {root})")

    prefixes = [p for p in (args.only_prefix or []) if str(p).strip()]
    zips = _scan_zip_paths(root)
    if prefixes:
        kept: List[Path] = []
        for z in zips:
            rel = str(z.parent.relative_to(REPO_ROOT / "data" / "raw"))
            if any(rel.startswith(pfx) for pfx in prefixes):
                kept.append(z)
        zips = kept

    results: List[ExtractResult] = []
    for z in zips:
        results.append(_extract_one(z, force=bool(args.force)))

    report_path: Optional[Path] = None
    if args.out_report:
        report_path = Path(args.out_report)
    else:
        report_path = REPO_ROOT / "results" / f"phyphox_extract_report_{_now_tag()}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# phyphox ZIP extraction report")
    lines.append("")
    lines.append(f"- scanned_root: `{root}`")
    if prefixes:
        lines.append(f"- only_prefix: `{', '.join(prefixes)}`")
    lines.append(f"- force: `{bool(args.force)}`")
    lines.append("")
    if not results:
        lines.append("- No matching ZIPs found.")
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(str(report_path))
        return 0

    total_extracted = 0
    total_skipped = 0
    total_missing = 0
    for r in results:
        rel = r.zip_path.parent.relative_to(REPO_ROOT)
        lines.append(f"## `{rel}`")
        lines.append(f"- zip: `{r.zip_path.name}`")
        if r.extracted:
            lines.append(f"- extracted: {', '.join(f'`{x}`' for x in r.extracted)}")
        if r.skipped_existing:
            lines.append(f"- skipped_existing: {', '.join(f'`{x}`' for x in r.skipped_existing)}")
        if r.missing:
            lines.append(f"- missing_in_zip: {', '.join(f'`{x}`' for x in r.missing)}")
        lines.append("")
        total_extracted += len(r.extracted)
        total_skipped += len(r.skipped_existing)
        total_missing += len(r.missing)

    lines.append("## Totals")
    lines.append(f"- zips: {len(results)}")
    lines.append(f"- extracted_files: {total_extracted}")
    lines.append(f"- skipped_existing: {total_skipped}")
    lines.append(f"- missing_in_zip: {total_missing}")
    lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

