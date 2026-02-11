#!/usr/bin/env python3
"""
Fast deep-read helper: extract *snippets* (not full text dumps) from a set of PDFs.

Designed for:
- quickly surfacing the parts we care about for thesis writing:
  sensor placement, ground truth, metrics (MAE/RMSE/F1), sampling rates, key limitations.

Output:
- results/related_work_deep_snippets/<run_tag>/snippets.md
- plus per-paper JSON with the matched snippets.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]

NUM_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)(?:\s*)(ms|hz|%|s)\b", re.IGNORECASE)
COUNT_RE = re.compile(
    r"(?i)(?<!\w)(?:n\s*=\s*\d+|\d+\s*(?:participants|subjects|volunteers|strides|steps|trials|cycles))\b"
)


KEYWORDS = [
    # Ground truth / validation instruments
    "force plate",
    "forceplate",
    "ground reaction",
    "grf",
    "instrumented treadmill",
    "pressure treadmill",
    "force-sensing resistor",
    "fsr",
    "insole",
    "center-of-pressure",
    "cop",
    "motion capture",
    "mocap",
    "vicon",
    "gold standard",
    # Metrics
    "rmse",
    "mae",
    "mean absolute",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "time delay",
    "latency",
    # Signals / settings
    "sampling",
    "sample rate",
    "hz",
    "window",
    "stride",
    "stance",
    "swing",
    "heel strike",
    "toe off",
    # Model families
    "lstm",
    "cnn",
    "hmm",
    "fuzzy",
    "adaptive frequency oscillator",
    "afo",
    "phase portrait",
    "reservoir",
    "adversarial",
]


def _now_tag() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        return path.read_bytes()[:4] == b"%PDF"
    except Exception:
        return False


def _extract_page_text(reader: PdfReader, page_index: int) -> str:
    try:
        t = reader.pages[page_index].extract_text() or ""
    except Exception:
        t = ""
    # Some PDFs embed NUL bytes in extracted text; these make downstream outputs look "binary".
    return t.replace("\x00", " ").strip()


def _snip_lines(text: str, *, around_idx: int, radius: int = 2) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    i = max(0, min(around_idx, len(lines) - 1))
    lo = max(0, i - radius)
    hi = min(len(lines), i + radius + 1)
    return " / ".join(lines[lo:hi])


def _collect_snippets(text: str) -> Dict[str, List[str]]:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    joined = "\n".join(lines)

    out: Dict[str, List[str]] = {"keyword": [], "numbers": [], "counts": []}

    lower_lines = [ln.lower() for ln in lines]
    for idx, ln in enumerate(lower_lines):
        for kw in KEYWORDS:
            if kw in ln:
                snip = _snip_lines("\n".join(lines), around_idx=idx, radius=2)
                if snip and snip not in out["keyword"]:
                    out["keyword"].append(snip)
                break

    for m in NUM_RE.finditer(joined):
        val = m.group(1)
        unit = m.group(2)
        # Find a nearby line for context.
        pos = m.start()
        prefix = joined[max(0, pos - 200) : pos + 200]
        prefix_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()]
        ctx = prefix_lines[-1] if prefix_lines else prefix.strip().replace("\n", " ")
        item = f"{val}{unit} … {ctx[:180]}"
        if item not in out["numbers"]:
            out["numbers"].append(item)

    for m in COUNT_RE.finditer(joined):
        token = m.group(0).strip()
        pos = m.start()
        prefix = joined[max(0, pos - 200) : pos + 200]
        prefix_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()]
        ctx = prefix_lines[-1] if prefix_lines else prefix.strip().replace("\n", " ")
        item = f"{token} … {ctx[:180]}"
        if item not in out["counts"]:
            out["counts"].append(item)

    return out


def _find_doi(text: str) -> Optional[str]:
    def sanitize(raw: str) -> Optional[str]:
        d = re.sub(r"\s+", "", raw.strip())
        if not d:
            return None
        if d.lower().startswith("10.13039/"):
            return None

        # Trim common non-DOI tails seen in PDF text extraction (e.g., DOI glued to a header word).
        stop_tokens = [
            "RESEARCH",
            "ABSTRACT",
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

        d = d.rstrip(".,;:)]}>\"'")
        d = re.sub(r"\.(?:g|t|s)\d{2,4}$", "", d, flags=re.IGNORECASE)

        # Common extraction artifact: IEEE DOIs sometimes concatenate with a word (no whitespace),
        # e.g. "...3643042motion" -> "...3643042".
        if d.lower().startswith("10.1109/"):
            d2 = re.sub(r"[a-z]+$", "", d, flags=re.IGNORECASE)
            if d2 and "10.1109/" in d2:
                d = d2

        if len(d) > 120:
            return None
        if not re.fullmatch(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", d, flags=re.IGNORECASE):
            return None
        return d.lower()

    out: List[str] = []
    out += re.findall(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", text, flags=re.IGNORECASE)
    out += re.findall(r"\b10\.(?:\d\s*){4,9}/(?:[-._;()/:A-Z0-9]\s*)+\b", text, flags=re.IGNORECASE)

    best: Optional[str] = None
    best_score: Optional[Tuple[int, int]] = None
    for doi in out:
        d = sanitize(doi)
        if not d:
            continue
        # Prefer DOIs that "look like a paper DOI" (not too short, not only letters).
        tail = d.split("/", 1)[1] if "/" in d else ""
        score = 0
        if any(ch.isdigit() for ch in tail):
            score += 10
        if any(sep in tail for sep in (".", "-", "_")):
            score += 5
        key = (score, len(d))
        if best_score is None or key > best_score:
            best_score = key
            best = d
    return best


def _guess_year(text: str) -> Optional[str]:
    # Quick heuristic: look for 20xx near "Published" or in citation.
    m = re.search(r"\b(20\d{2})\b", text)
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="*", help="PDF paths (relative to repo or absolute).")
    ap.add_argument("--out", default="results/related_work_deep_snippets", help="Output root dir.")
    ap.add_argument("--max-pages", type=int, default=24, help="Max pages to scan per PDF.")
    ap.add_argument(
        "--pdf-dir",
        default=None,
        help="If provided, scan this directory for `*.pdf` and process all matches (avoids long CLI args).",
    )
    ap.add_argument(
        "--exclude-nums",
        default="",
        help="Comma-separated PDF numbers to exclude when using --pdf-dir (e.g. '10,25,27').",
    )
    args = ap.parse_args()

    out_root = REPO_ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / _now_tag()
    run_dir.mkdir(parents=True, exist_ok=True)

    all_entries: List[dict] = []

    pdf_args: List[str] = list(args.pdfs or [])
    if args.pdf_dir:
        pdf_dir = (REPO_ROOT / args.pdf_dir).resolve() if not Path(args.pdf_dir).is_absolute() else Path(args.pdf_dir)
        exclude: set[int] = set()
        if args.exclude_nums.strip():
            for t in args.exclude_nums.split(","):
                t = t.strip()
                if not t:
                    continue
                try:
                    exclude.add(int(t))
                except Exception:
                    continue
        for p in sorted(pdf_dir.glob("*.pdf")):
            if p.stem.isdigit() and int(p.stem) in exclude:
                continue
            pdf_args.append(str(p))

    if not pdf_args:
        all_entries.append({"pdf": "(none)", "error": "no_pdfs"})
        (run_dir / "snippets.json").write_text(json.dumps(all_entries, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "snippets.md").write_text("# Related-work deep snippets (fast scan)\n\n- error: no PDFs\n", encoding="utf-8")
        print(str(run_dir / "snippets.md"))
        return 0

    for p in pdf_args:
        pdf_path = (REPO_ROOT / p).resolve() if not Path(p).is_absolute() else Path(p)
        if not _is_pdf(pdf_path):
            all_entries.append({"pdf": str(pdf_path), "error": "not_pdf"})
            continue
        reader = PdfReader(str(pdf_path))
        n_pages = min(len(reader.pages), int(args.max_pages))

        first = _extract_page_text(reader, 0)
        doi = _find_doi(first) or None
        year = _guess_year(first) or None

        kw_snips: List[str] = []
        num_snips: List[str] = []
        count_snips: List[str] = []

        for i in range(n_pages):
            t = _extract_page_text(reader, i)
            if not t.strip():
                continue
            if not doi:
                doi = _find_doi(t) or doi
            if not year:
                year = _guess_year(t) or year
            sn = _collect_snippets(t)
            for s in sn["keyword"]:
                if s not in kw_snips:
                    kw_snips.append(s)
            for s in sn["numbers"]:
                if s not in num_snips:
                    num_snips.append(s)
            for s in sn.get("counts", []):
                if s not in count_snips:
                    count_snips.append(s)

        entry = {
            "pdf": str(pdf_path),
            "doi": doi,
            "year": year,
            "keyword_snippets": kw_snips[:60],
            "number_snippets": num_snips[:80],
            "count_snippets": count_snips[:80],
        }
        all_entries.append(entry)

        stem = pdf_path.stem
        (run_dir / f"{stem}.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")

    (run_dir / "snippets.json").write_text(json.dumps(all_entries, indent=2, ensure_ascii=False), encoding="utf-8")

    md: List[str] = []
    md.append("# Related-work deep snippets (fast scan)")
    md.append("")
    md.append(f"- run_dir: `{run_dir}`")
    md.append("")
    for e in all_entries:
        md.append(f"## {Path(e['pdf']).name}")
        if "error" in e:
            md.append(f"- error: {e['error']}")
            md.append("")
            continue
        md.append(f"- doi: `{e.get('doi') or 'NOT_FOUND'}`")
        md.append(f"- year_guess: `{e.get('year') or 'NOT_FOUND'}`")
        md.append("")
        md.append("**Keyword snippets**")
        for s in e.get("keyword_snippets", [])[:20]:
            md.append(f"- {s}")
        md.append("")
        md.append("**Number snippets (context)**")
        for s in e.get("number_snippets", [])[:25]:
            md.append(f"- {s}")
        md.append("")
        md.append("**Count snippets (context)**")
        for s in e.get("count_snippets", [])[:25]:
            md.append(f"- {s}")
        md.append("")

    (run_dir / "snippets.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(str(run_dir / "snippets.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
