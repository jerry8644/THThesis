#!/usr/bin/env python3
"""
Audit numbered PDFs under `papers/manual/<N>.pdf` against the curated shortlist.

Why:
- Manual downloads + publisher filenames can lead to wrong assignments.
- A wrong PDF number silently breaks all downstream summaries/citations.

This script scans each PDF for DOI tokens (via macOS `strings`) and checks whether
the expected shortlist DOI for that number is present.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader


@dataclass(frozen=True)
class ShortlistItem:
    n: int
    url: str
    title: str


DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]{5,})\b", re.IGNORECASE)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: List[str], *, timeout_s: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s, check=False)


def _is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        return path.read_bytes()[:4] == b"%PDF"
    except Exception:
        return False


def _parse_shortlist(path: Path) -> List[ShortlistItem]:
    items: List[ShortlistItem] = []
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
        items.append(ShortlistItem(n=int(m.group(1)), url=m.group(2).strip(), title=m.group(3).strip()))
    return items


def _doi_from_shortlist_url(url: str) -> Optional[str]:
    if url.startswith("https://doi.org/"):
        doi = url.split("https://doi.org/", 1)[1].strip()
        doi = doi.rstrip(").,;")
        return doi.lower()
    return None


def _extract_dois_from_pdf(pdf_path: Path) -> List[str]:
    proc = _run(["strings", "-n", "8", str(pdf_path)], timeout_s=90)
    if proc.returncode != 0 and not proc.stdout:
        return []

    def sanitize(d: str) -> Optional[str]:
        d = d.strip().rstrip(").,;")
        if not d:
            return None
        if d.lower().startswith("10.1109/"):
            d2 = re.sub(r"[a-z]+$", "", d, flags=re.IGNORECASE)
            if d2 and "10.1109/" in d2:
                d = d2
        if len(d) > 120:
            return None
        return d.lower()

    seen = set()
    out: List[str] = []
    for m in DOI_RE.finditer(proc.stdout):
        dd = sanitize(m.group(1))
        if not dd or dd in seen:
            continue
        seen.add(dd)
        out.append(dd)
    if out:
        return out

    # Fallback: some PDFs don’t expose DOI in `strings` output; try text extraction for first pages.
    try:
        reader = PdfReader(str(pdf_path))
        head = []
        for page in reader.pages[:5]:
            try:
                head.append((page.extract_text() or "").replace("\x00", " "))
            except Exception:
                continue
        text = "\n".join(head)
    except Exception:
        return []

    for m in DOI_RE.finditer(text):
        dd = sanitize(m.group(1))
        if not dd or dd in seen:
            continue
        seen.add(dd)
        out.append(dd)
    return out


def _read_drop_list(path: Optional[Path]) -> set[int]:
    if not path or not path.exists():
        return set()
    out: set[int] = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        try:
            out.add(int(ln))
        except Exception:
            continue
    return out


def _read_manual_ok_list(path: Optional[Path]) -> set[int]:
    if not path or not path.exists():
        return set()
    out: set[int] = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        try:
            out.add(int(ln))
        except Exception:
            continue
    return out


def _doi_from_intake(intake_dir: Path, n: int) -> Optional[str]:
    summary = intake_dir / str(n) / "summary.md"
    if not summary.exists():
        return None
    txt = summary.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^- doi: `([^`]+)`", txt, flags=re.MULTILINE)
    if not m:
        return None
    doi = m.group(1).strip()
    if not doi or doi == "NOT_FOUND":
        return None
    return doi.lower()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--papers-dir", default="papers/manual")
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt")
    ap.add_argument(
        "--manual-ok-list",
        default="configs/related_work_manual_ok.txt",
        help="Shortlist numbers manually verified as correct when DOI is not extractable.",
    )
    ap.add_argument("--intake-dir", default="results/paper_intake", help="Local intake dir used as a stable DOI source.")
    ap.add_argument("--out", default="results/related_work_pdf_audit.md")
    ap.add_argument("--max-n", type=int, default=None, help="Optional: only audit up to N.")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    shortlist_path = Path(args.shortlist)
    papers_dir = Path(os.path.expanduser(args.papers_dir))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    drop = _read_drop_list(Path(args.drop_list) if args.drop_list else None)
    manual_ok = _read_manual_ok_list(Path(args.manual_ok_list) if args.manual_ok_list else None)
    intake_dir = Path(args.intake_dir)
    items = _parse_shortlist(shortlist_path)

    expected_by_n: Dict[int, Tuple[str, str]] = {}
    for it in items:
        doi = _doi_from_shortlist_url(it.url)
        if doi:
            expected_by_n[it.n] = (doi, it.title)

    rows_ok: List[str] = []
    rows_mismatch: List[str] = []
    rows_missing: List[str] = []
    rows_skipped: List[str] = []

    for n in sorted({it.n for it in items}):
        if args.max_n is not None and n > int(args.max_n):
            break
        if n in drop:
            rows_skipped.append(f"- #{n:02d} (drop_list)")
            continue
        pdf = papers_dir / f"{n}.pdf"
        if not _is_pdf(pdf):
            # Dataset-only / non-PDF artifacts: accept `papers/manual/<N>.*` (e.g. Zenodo ZIP)
            alt = sorted(papers_dir.glob(f"{n}.*"))
            if alt:
                rows_ok.append(f"- [ok-dataset] #{n:02d} `{expected_by_n.get(n, ('NO_DOI', ''))[0]}` — {expected_by_n.get(n, ('', '(dataset/non-pdf item)'))[1]} (`{alt[0]}`)")
                continue
            rows_missing.append(f"- #{n:02d} missing: `{pdf}`")
            continue

        exp = expected_by_n.get(n)
        exp_doi = exp[0] if exp else None
        exp_title = exp[1] if exp else "(non-DOI item?)"
        found = _extract_dois_from_pdf(pdf)

        # Prefer intake-derived DOI (more stable than raw `strings` output), and treat it as "found".
        intake_doi = _doi_from_intake(REPO_ROOT / intake_dir if not intake_dir.is_absolute() else intake_dir, n)
        if intake_doi and intake_doi not in found:
            found = [intake_doi] + found

        if exp_doi and exp_doi in found:
            rows_ok.append(f"- [ok] #{n:02d} `{exp_doi}` — {exp_title}")
            continue

        # Accept versioned DOI variants (e.g. /v1 vs /v2) as equivalent.
        if exp_doi:
            exp_base = re.sub(r"/v\d+$", "", exp_doi)
            found_bases = {re.sub(r"/v\d+$", "", d) for d in found}
            if exp_base and exp_base in found_bases:
                rows_ok.append(f"- [ok-version] #{n:02d} `{exp_doi}` — {exp_title} (`{pdf}`)")
                continue

        # If DOI extraction failed but this paper was manually verified, accept and record as manual-ok.
        if n in manual_ok:
            rows_ok.append(f"- [ok-manual] #{n:02d} `{exp_doi or 'NO_DOI'}` — {exp_title} (`{pdf}`)")
            continue

        # Mismatch or no DOI found.
        if exp_doi:
            rows_mismatch.append(
                f"- [mismatch] #{n:02d} expected `{exp_doi}` but found={found[:6]} — {exp_title} (`{pdf}`)"
            )
        else:
            rows_mismatch.append(f"- [mismatch] #{n:02d} expected (no DOI) but found={found[:6]} (`{pdf}`)")

    md: List[str] = []
    md.append("# Related-work PDF audit (shortlist ↔ numbered PDFs)")
    md.append("")
    md.append(f"- shortlist: `{shortlist_path}`")
    md.append(f"- papers_dir: `{papers_dir}`")
    md.append(f"- drop_list: `{args.drop_list}`")
    md.append("")
    md.append(f"## OK ({len(rows_ok)})")
    md.extend(rows_ok or ["- (none)"])
    md.append("")
    md.append(f"## Mismatch / needs manual review ({len(rows_mismatch)})")
    md.extend(rows_mismatch or ["- (none)"])
    md.append("")
    md.append(f"## Missing PDFs ({len(rows_missing)})")
    md.extend(rows_missing or ["- (none)"])
    md.append("")
    md.append(f"## Skipped by drop list ({len(rows_skipped)})")
    md.extend(rows_skipped or ["- (none)"])
    md.append("")

    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
