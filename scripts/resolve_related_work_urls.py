#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _extract_title(line: str) -> Optional[str]:
    # Prefer curly quotes, then straight quotes.
    m = re.search(r"“([^”]+)”", line)
    if m:
        return m.group(1).strip()
    m = re.search(r"\"([^\"]+)\"", line)
    if m:
        return m.group(1).strip()
    return None


_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", flags=re.IGNORECASE)


def _extract_doi_from_line(line: str) -> Optional[str]:
    m = _DOI_RE.search(line)
    return m.group(0) if m else None


def _extract_doi_from_block(block_lines: List[str]) -> Optional[str]:
    for ln in block_lines:
        doi = _extract_doi_from_line(ln)
        if doi:
            return doi
    return None


@dataclass(frozen=True)
class CrossrefHit:
    doi: str
    url: str
    score: float
    title: str
    year: Optional[int]


def _norm_title(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .;:!?")
    return s


def _crossref_lookup(title: str, timeout_sec: float = 20.0) -> Optional[CrossrefHit]:
    url = "https://api.crossref.org/works"
    params = {"query.bibliographic": title, "rows": 5}
    r = requests.get(url, params=params, timeout=float(timeout_sec))
    r.raise_for_status()
    items = r.json()["message"]["items"]
    if not items:
        return None

    best: Optional[CrossrefHit] = None
    for it in items:
        doi = it.get("DOI")
        if not doi:
            continue
        doi = str(doi).strip()
        url_out = str(it.get("URL") or f"https://doi.org/{doi}").strip()
        score = float(it.get("score") or 0.0)
        cr_title = (it.get("title") or [""])[0]
        issued = it.get("issued", {}).get("date-parts", [[None]])[0]
        year = int(issued[0]) if issued and issued[0] else None
        hit = CrossrefHit(doi=doi, url=url_out, score=score, title=str(cr_title), year=year)
        if best is None:
            best = hit
        else:
            # Prefer exact title match; otherwise higher score.
            exact_best = _norm_title(best.title) == _norm_title(title)
            exact_hit = _norm_title(hit.title) == _norm_title(title)
            if exact_hit and not exact_best:
                best = hit
            elif exact_hit == exact_best and hit.score > best.score:
                best = hit

    return best


def _scholar_search_url(title: str) -> str:
    q = urllib.parse.quote_plus(title)
    return f"https://scholar.google.com/scholar?q={q}"


def _update_entry_block(block_lines: List[str], title: str, hit: Optional[CrossrefHit], min_score: float) -> List[str]:
    out = list(block_lines)

    # Find "- Identifier:" line; if missing, insert after the header line.
    idx_ident = None
    for i, ln in enumerate(out):
        if ln.strip().lower().startswith("- **identifier:**") or ln.strip().lower().startswith("- identifier:"):
            idx_ident = i
            break

    if idx_ident is None:
        out.insert(1, "- **Identifier:** UNVERIFIED.")
        idx_ident = 1

    # Preserve indentation style from the identifier line.
    indent = re.match(r"^(\s*)", out[idx_ident]).group(1) if idx_ident is not None else ""

    # Remove any existing "- URL:" lines inside this block (we will re-add deterministically).
    out = [ln for ln in out if not ln.strip().lower().startswith("- **url:**") and not ln.strip().lower().startswith("- url:")]

    # If the block already contains a DOI (even if marked UNVERIFIED), trust it and add a DOI URL.
    existing_doi = _extract_doi_from_block(out)

    if existing_doi:
        out[idx_ident] = f"{indent}- **Identifier:** DOI {existing_doi}."
        out.insert(idx_ident + 1, f"{indent}- **URL:** https://doi.org/{existing_doi}")
    elif hit:
        exact = _norm_title(hit.title) == _norm_title(title)
        if exact or hit.score >= float(min_score):
            out[idx_ident] = f"{indent}- **Identifier:** DOI {hit.doi}."
            out.insert(idx_ident + 1, f"{indent}- **URL:** https://doi.org/{hit.doi}")
        else:
            out.insert(idx_ident + 1, f"{indent}- **URL:** {_scholar_search_url(title)} (search)")
    else:
        out.insert(idx_ident + 1, f"{indent}- **URL:** {_scholar_search_url(title)} (search)")

    return out


def _split_bibliography(text: str) -> Tuple[List[str], Dict[int, List[str]]]:
    """
    Return:
      - header lines before the bibliography entries section (kept as-is),
      - dict: entry_number -> list of lines for that entry block.
    """
    lines = text.splitlines()
    blocks: Dict[int, List[str]] = {}
    current_num: Optional[int] = None
    current_lines: List[str] = []
    header_lines: List[str] = []
    in_bib = False

    entry_re = re.compile(r"^(\d+)\)\s+\*\*.*\*\*\s*$")

    for ln in lines:
        m = entry_re.match(ln)
        if m:
            in_bib = True
            if current_num is not None:
                blocks[current_num] = current_lines
            current_num = int(m.group(1))
            current_lines = [ln]
            continue

        if not in_bib:
            header_lines.append(ln)
            continue

        # Once in bibliography, keep collecting lines until the next entry starts.
        if current_num is not None:
            # Stop collecting if we hit the Comparison Matrix section (end of bib list).
            if ln.strip().startswith("## Comparison Matrix"):
                blocks[current_num] = current_lines
                # Put the remainder into header_lines_tail by storing as a special block 0.
                blocks[0] = [ln]
                current_num = 0
                current_lines = [ln]
                continue
            current_lines.append(ln)
        else:
            header_lines.append(ln)

    if current_num is not None and current_num not in blocks:
        blocks[current_num] = current_lines

    return header_lines, blocks


def _reconstruct(header: List[str], blocks: Dict[int, List[str]]) -> str:
    # Blocks 1..N in order, then append the tail block 0 (if present) and anything after it.
    nums = sorted([n for n in blocks.keys() if n != 0])
    out_lines: List[str] = list(header)
    # If header doesn't end with blank line, keep original structure; we just join with '\n'.
    for n in nums:
        out_lines += blocks[n]
    if 0 in blocks:
        # blocks[0] already contains the start of the tail (from the marker line); append the rest by reusing original text
        # We don't attempt to reformat the tail.
        # NOTE: This tool focuses only on bibliography entries.
        pass
    return "\n".join(out_lines) + "\n"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resolve DOI URLs for Related-Work-Scan-IMU-Event-Proxies.md via Crossref.")
    p.add_argument(
        "--path",
        default="Thesis/20_Research_Phase/Related-Work-Scan-IMU-Event-Proxies.md",
        help="Path to the related-work scan markdown file",
    )
    p.add_argument("--min-score", type=float, default=60.0, help="Minimum Crossref score to accept as a DOI match.")
    p.add_argument("--dry-run", action="store_true", help="Only print what would change; do not write file.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    path = REPO_ROOT / str(args.path)
    text = _read(path)
    lines = text.splitlines()

    entry_re = re.compile(r"^(\d+)\)\s+\*\*(.*)\*\*\s*$")
    in_bib = False
    updated_lines: List[str] = []

    i = 0
    while i < len(lines):
        ln = lines[i]
        m = entry_re.match(ln)
        if not m:
            updated_lines.append(ln)
            i += 1
            continue

        in_bib = True
        num = int(m.group(1))
        # Collect this entry block until next entry or until we hit "## Comparison Matrix"
        block = [ln]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if entry_re.match(nxt) or nxt.strip().startswith("## Comparison Matrix"):
                break
            block.append(nxt)
            i += 1

        title = _extract_title(ln) or ""
        hit = _crossref_lookup(title) if title else None
        new_block = _update_entry_block(block, title=title or f"entry-{num}", hit=hit, min_score=float(args.min_score))
        updated_lines.extend(new_block)

    new_text = "\n".join(updated_lines) + "\n"
    if args.dry_run:
        print(new_text)
        return

    _write(path, new_text)
    print(f"updated: {path}")


if __name__ == "__main__":
    main()
