#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s.strip()).strip("-").lower()
    return s[:80] if len(s) > 80 else s


def _extract_text(pdf_path: Path, *, max_pages: int = 8) -> str:
    reader = PdfReader(str(pdf_path))
    texts: List[str] = []
    for i, page in enumerate(reader.pages[: int(max_pages)]):
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        texts.append(t.replace("\x00", " "))
    return "\n\n".join(texts).strip()


def _find_doi(text: str) -> Optional[str]:
    def sanitize(raw: str) -> Optional[str]:
        d = re.sub(r"\s+", "", raw.strip())
        if not d:
            return None
        if d.lower().startswith("10.13039/"):
            return None

        # Trim common non-DOI tails seen in PDF text extraction (e.g., page headers).
        stop_tokens = [
            "PLOS",
            "PLOSONE",
            "IEEE",
            "EDITOR",
            "HTTP",
            "HTTPS",
            "WWW",
            "MDPI",
            "SENSORS",
            "APPL",
            "ACCEPTED",
            "PUBLISHED",
            "RECEIVED",
            "ABSTRACT",
            "OCTOBER",
            "NOVEMBER",
            "DECEMBER",
            "JANUARY",
            "FEBRUARY",
            "MARCH",
            "APRIL",
            "MAY",
            "JUNE",
            "JULY",
            "AUGUST",
            "SEPTEMBER",
        ]
        up = d.upper()
        cut = len(d)
        for tok in stop_tokens:
            idx = up.find(tok)
            if idx != -1:
                cut = min(cut, idx)
        d = d[:cut]

        # Strip trailing punctuation and common figure/table DOI suffixes in PLOS-like layouts.
        d = d.rstrip(".,;:)]}>\"'")
        d = re.sub(r"\.(?:g|t|s)\d{2,4}$", "", d, flags=re.IGNORECASE)

        # Common extraction artifact: IEEE DOIs sometimes concatenate with a word (no whitespace),
        # e.g. "...3643042motion". Prefer the numeric DOI when present.
        if d.lower().startswith("10.1109/"):
            d2 = re.sub(r"[a-z]+$", "", d, flags=re.IGNORECASE)
            if d2 and "10.1109/" in d2:
                d = d2

        # Basic sanity: must still look like a DOI.
        if not re.fullmatch(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", d, flags=re.IGNORECASE):
            return None
        return d

    def extract_candidates(s: str) -> List[Tuple[str, int]]:
        out: List[Tuple[str, int]] = []

        # Standard DOI form (more reliable because it already has a clear token boundary).
        for m in re.findall(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", s, flags=re.IGNORECASE):
            out.append((m, 100))

        # Handle whitespace/newlines inside DOI tokens (common in some PDF extracts),
        # e.g. "10.1371/j\nournal.pone.0073152" or "10.1 109/...".
        for m in re.findall(
            r"\b10\.(?:\d\s*){4,9}/(?:[-._;()/:A-Z0-9]\s*)+\b",
            s,
            flags=re.IGNORECASE,
        ):
            out.append((m, 50))

        # De-duplicate (keep best source score) while preserving order of first appearance.
        seen: Dict[str, int] = {}
        uniq: List[Tuple[str, int]] = []
        for raw, src_score in out:
            dd = sanitize(raw)
            if not dd:
                continue
            if dd in seen:
                if src_score > seen[dd]:
                    seen[dd] = src_score
                continue
            seen[dd] = src_score
            uniq.append((dd, src_score))
        return uniq

    # Prefer DOIs that appear early (avoid reference lists in compiled proceedings/abstract PDFs).
    head = text[:20000]
    cands = extract_candidates(head)
    if not cands:
        cands = extract_candidates(text)
    if not cands:
        return None

    def quality(doi: str) -> int:
        try:
            tail = doi.split("/", 1)[1]
        except Exception:
            return -10_000
        q = 0
        if len(tail) < 4:
            q -= 500
        if not any(ch.isdigit() for ch in tail):
            q -= 250
        if all(sep not in tail for sep in (".", "-", "_")):
            q -= 50
        return q

    best_doi = None
    best_score = None
    for doi, src_score in cands:
        score = src_score + quality(doi)
        key = (score, len(doi))
        if best_score is None or key > best_score:
            best_score = key
            best_doi = doi
    return best_doi


def _first_nonempty_lines(text: str, n: int = 10) -> List[str]:
    out: List[str] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        out.append(ln)
        if len(out) >= n:
            break
    return out


@dataclass(frozen=True)
class Intake:
    pdf_path: Path
    doi: Optional[str]
    head_lines: List[str]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local paper intake: extract a DOI + a small text preview from a PDF.")
    p.add_argument("pdf", help="Path to PDF (recommended under papers/)")
    p.add_argument("--out", default="results/paper_intake", help="Output root dir")
    p.add_argument("--max-pages", type=int, default=8, help="How many pages to scan for DOI/preview")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    pdf_path = (REPO_ROOT / args.pdf).resolve() if not Path(args.pdf).is_absolute() else Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    out_root = REPO_ROOT / str(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    text = _extract_text(pdf_path, max_pages=int(args.max_pages))
    doi = _find_doi(text)
    head = _first_nonempty_lines(text, n=12)

    key = _slug(pdf_path.stem) or f"paper-{_now_tag()}"
    out_dir = out_root / key
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "source.txt").write_text(str(pdf_path), encoding="utf-8")
    (out_dir / "preview.txt").write_text(text, encoding="utf-8")

    md = [
        "# Paper Intake",
        "",
        f"- pdf: `{pdf_path}`",
        f"- doi: `{doi or 'NOT_FOUND'}`",
        f"- scanned_pages: {int(args.max_pages)}",
        "",
        "## First lines (quick sanity)",
        "",
    ]
    md += [f"- {ln}" for ln in head] if head else ["- (no text extracted; PDF may be scanned images)"]
    md += [
        "",
        "## Next (manual)",
        "- Open the PDF and confirm the title/authors/year.",
        "- Add a row into `Thesis/20_Research_Phase/RelatedWork-Comparison-Matrix.md`.",
        "- Record: task target, sensors, labels/ground truth, evaluation metrics, and the biggest limitation.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(str(out_dir / "summary.md"))


if __name__ == "__main__":
    main()
