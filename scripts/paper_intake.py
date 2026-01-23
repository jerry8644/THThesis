#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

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
        texts.append(t)
    return "\n\n".join(texts).strip()


def _find_doi(text: str) -> Optional[str]:
    # Very permissive DOI matcher (handles "doi:" prefixes and bare DOIs).
    m = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", text, flags=re.IGNORECASE)
    return m.group(0) if m else None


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

