#!/usr/bin/env python3
"""
Report download status for the curated related-work shortlist.

Produces a small markdown report with:
- which shortlist numbers have `papers/manual/<N>.pdf`
- which are missing
- which are dataset-only (e.g. Zenodo) and considered "done" if `papers/manual/<N>.zip` exists
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple


@dataclass(frozen=True)
class Item:
    n: int
    url: str
    title: str


def _is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        return path.read_bytes()[:4] == b"%PDF"
    except Exception:
        return False


def _parse_shortlist(path: Path) -> List[Item]:
    items: List[Item] = []
    in_dl = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "## Download list (copy/paste DOI into browser)":
            in_dl = True
            continue
        if in_dl and line.startswith("## "):
            break
        if not in_dl:
            continue
        m = re.match(r"^(\d+)\.\s+(https?://\S+)\s+—\s+(.*)\s*$", line)
        if not m:
            continue
        items.append(Item(n=int(m.group(1)), url=m.group(2).strip(), title=m.group(3).strip()))
    return items


def _is_dataset_no_pdf(url: str) -> bool:
    return url.startswith("https://doi.org/10.5281/zenodo.")

def _parse_drop_list(path: Path) -> Set[int]:
    if not path.exists():
        return set()
    out: Set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^(\d+)\b", s)
        if m:
            out.add(int(m.group(1)))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--papers-dir", default="papers/manual")
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt")
    ap.add_argument("--out", default="results/related_work_download_status.md")
    args = ap.parse_args(argv)

    shortlist = Path(args.shortlist)
    papers_dir = Path(args.papers_dir)
    drop_list = Path(args.drop_list)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    items = _parse_shortlist(shortlist)
    dropped_ns = _parse_drop_list(drop_list)

    have_pdf: List[Item] = []
    missing: List[Item] = []
    dataset_ok: List[Item] = []
    excluded: List[Item] = []

    for it in items:
        if it.n in dropped_ns:
            excluded.append(it)
            continue
        pdf = papers_dir / f"{it.n}.pdf"
        if _is_pdf(pdf):
            have_pdf.append(it)
            continue
        if _is_dataset_no_pdf(it.url):
            if (papers_dir / f"{it.n}.zip").exists():
                dataset_ok.append(it)
                continue
        missing.append(it)

    lines: List[str] = []
    lines.append("# Related-work PDF download status")
    lines.append("")
    lines.append(f"- shortlist: `{shortlist}`")
    lines.append(f"- papers_dir: `{papers_dir}`")
    lines.append(f"- have_pdf: {len(have_pdf)}")
    lines.append(f"- dataset_ok: {len(dataset_ok)}")
    lines.append(f"- excluded: {len(excluded)}")
    lines.append(f"- missing: {len(missing)}")
    lines.append("")

    if dataset_ok:
        lines.append("## Dataset-only (no paper PDF expected)")
        for it in dataset_ok:
            lines.append(f"- {it.n}. {it.url} — {it.title}")
        lines.append("")

    if excluded:
        lines.append("## Excluded (not used in thesis)")
        lines.append(f"- drop_list: `{drop_list}`")
        for it in excluded:
            lines.append(f"- {it.n}. {it.url} — {it.title}")
        lines.append("")

    if missing:
        lines.append("## Missing (manual/publisher blocked)")
        for it in missing:
            lines.append(f"- {it.n}. {it.url} — {it.title}")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
