#!/usr/bin/env python3
"""
Build a manual-download queue for related-work PDFs.

This repo uses the convention: papers/manual/<N>.pdf where N matches the shortlist number.
This script:
- Reads the shortlist Download list.
- Checks which <N>.pdf exist and look like PDFs.
- Writes a queue markdown with only the missing ones, grouped by publisher domain.
"""

from __future__ import annotations

import argparse
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set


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


def _is_known_dataset_no_pdf(url: str) -> bool:
    # Zenodo DOI often points to datasets (zip) rather than a paper PDF.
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


def _domain_hint(url: str) -> str:
    if url.startswith("https://doi.org/"):
        # DOI resolver doesn't tell us the final host; use DOI prefix hints.
        if "doi.org/10.1109/" in url:
            return "ieee"
        if "doi.org/10.3390/" in url:
            return "mdpi"
        if "doi.org/10.1016/" in url:
            return "elsevier/sciencedirect"
        if "doi.org/10.1007/" in url:
            return "springer"
        if "doi.org/10.1145/" in url:
            return "acm"
        if "doi.org/10.1063/" in url:
            return "aip"
        if "doi.org/10.1108/" in url:
            return "emerald"
        if "doi.org/10.1115/" in url:
            return "asme"
        return "doi-other"
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return "unknown"
    if "openalex.org" in host:
        return "openalex"
    if "arxiv.org" in host:
        return "arxiv"
    if "biorxiv.org" in host:
        return "biorxiv"
    return host or "unknown"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--papers-dir", default="papers/manual")
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt")
    ap.add_argument("--out", default="results/related_work_manual_download_queue.md")
    args = ap.parse_args(argv)

    shortlist = Path(args.shortlist)
    papers_dir = Path(args.papers_dir)
    drop_list = Path(args.drop_list)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    items = _parse_shortlist(shortlist)
    dropped_ns = _parse_drop_list(drop_list)
    missing: List[Item] = []
    for it in items:
        if it.n in dropped_ns:
            continue
        if _is_known_dataset_no_pdf(it.url):
            # Treat as "done" if the dataset artifact exists, otherwise keep it in the queue.
            if (papers_dir / f"{it.n}.zip").exists() or (papers_dir / f"{it.n}.pdf").exists():
                continue
        if not _is_pdf(papers_dir / f"{it.n}.pdf"):
            missing.append(it)

    grouped: Dict[str, List[Item]] = {}
    for it in missing:
        grouped.setdefault(_domain_hint(it.url), []).append(it)

    lines: List[str] = []
    lines.append("# Manual PDF download queue (remaining)")
    lines.append("")
    lines.append(f"- shortlist: `{shortlist}`")
    lines.append(f"- papers dir: `{papers_dir}`")
    lines.append("")
    lines.append("Rule: download each PDF via browser, then save as `papers/manual/<N>.pdf`.")
    lines.append("")

    for domain in sorted(grouped.keys()):
        lines.append(f"## {domain}")
        for it in sorted(grouped[domain], key=lambda x: x.n):
            lines.append(f"- {it.n}. {it.title} — {it.url}")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
