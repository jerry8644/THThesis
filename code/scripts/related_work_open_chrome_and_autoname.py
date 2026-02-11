#!/usr/bin/env python3
"""
Open missing related-work DOI pages in Google Chrome and auto-name downloaded PDFs to `papers/manual/<N>.pdf`.

Goal (user workflow):
- You don't want to manually rename each downloaded PDF.
- You prefer to use your *real* Chrome (with your VPN/session/cookies) to pass bot checks.

What this script does:
1) Reads the shortlist download list:
   `results/related_work_recent_curated_shortlist_title_only.md`
2) Computes which items are still missing in `papers/manual/<N>.pdf`
   - Special-case: Zenodo dataset DOI (10.5281/zenodo.*) is treated as "done" if `papers/manual/<N>.zip` exists.
3) Opens missing URLs in Google Chrome (one tab per URL).
4) Watches your Downloads folder for new PDFs; when a PDF finishes downloading:
   - Extracts DOI(s) from the PDF via `strings`
   - Matches DOI -> shortlist number N
   - Copies (default) or moves the file to `papers/manual/<N>.pdf`

Limitations:
- Some PDFs don't include a DOI string; those will be reported as "unmatched".
- If the same DOI appears in multiple PDFs (rare), it will be reported as "ambiguous".
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class ShortlistItem:
    n: int
    url: str
    title: str


DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]{5,})\b", re.IGNORECASE)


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


def _is_known_dataset_no_pdf(url: str) -> bool:
    return url.startswith("https://doi.org/10.5281/zenodo.")


def _doi_from_shortlist_url(url: str) -> Optional[str]:
    if url.startswith("https://doi.org/"):
        doi = url.split("https://doi.org/", 1)[1].strip()
        doi = doi.rstrip(").,;")
        return doi.lower()
    return None


def _extract_dois_from_pdf(pdf_path: Path) -> List[str]:
    proc = _run(["strings", "-n", "8", str(pdf_path)], timeout_s=60)
    text = proc.stdout or ""
    dois = [m.group(1).rstrip(").,;").lower() for m in DOI_RE.finditer(text)]
    out: List[str] = []
    seen = set()
    for d in dois:
        if d in seen:
            continue
        seen.add(d)
        out.append(d)
    return out


def _extract_numeric_tokens(name: str) -> List[str]:
    toks = re.findall(r"\d{3,}", name)
    out: List[str] = []
    seen = set()
    for t in toks:
        for v in (t, t.lstrip("0") or "0"):
            if v in seen:
                continue
            seen.add(v)
            out.append(v)
    return out


def _score_doi_for_filename(doi: str, filename: str, tokens: List[str]) -> int:
    d = doi.lower()
    f = filename.lower()
    score = 0

    # Publisher hints from filename.
    if "sensors-" in f or "biosensors-" in f or "engproc-" in f:
        if d.startswith("10.3390/"):
            score += 15
    if f.startswith("1-s2.0-") or "sciencedirect" in f:
        if d.startswith("10.1016/"):
            score += 15
    if "fbioe" in f:
        if d.startswith("10.3389/"):
            score += 15

    # Numeric token match: prefer DOI containing the token; strongly prefer DOI ending with token.
    for tok in tokens:
        if not tok:
            continue
        if tok in d:
            score += 10 + len(tok)
        if d.endswith(tok):
            score += 80
    return score


def _pick_best_doi(candidates: List[str], filename: str) -> Optional[str]:
    if not candidates:
        return None
    tokens = _extract_numeric_tokens(filename)
    scored = [(c, _score_doi_for_filename(c, filename, tokens)) for c in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    best, best_score = scored[0]
    if best_score <= 0:
        return None
    if len(scored) > 1 and scored[1][1] == best_score:
        return None
    return best


def _stable_file(path: Path, *, stable_s: float = 2.0) -> bool:
    """
    Consider a file "stable" if its size doesn't change over `stable_s`.
    """
    try:
        s1 = path.stat().st_size
        t1 = path.stat().st_mtime
    except FileNotFoundError:
        return False
    time.sleep(stable_s)
    try:
        s2 = path.stat().st_size
        t2 = path.stat().st_mtime
    except FileNotFoundError:
        return False
    return s1 == s2 and t1 == t2 and s2 >= 1024


def _open_in_chrome(url: str) -> None:
    # macOS: open URL in Google Chrome
    _run(["open", "-a", "Google Chrome", url], timeout_s=10)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--out-dir", default="papers/manual")
    ap.add_argument("--downloads-dir", default=str(Path.home() / "Downloads"))
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--open-limit", type=int, default=9999, help="Max tabs to open in this run.")
    ap.add_argument("--poll-s", type=float, default=1.0)
    ap.add_argument("--stable-s", type=float, default=2.0)
    ap.add_argument("--move", action="store_true", help="Move downloaded PDFs into out-dir (default: copy).")
    ap.add_argument("--stop-when-complete", action="store_true", help="Exit once all missing items are filled.")
    args = ap.parse_args(argv)

    shortlist_path = Path(args.shortlist)
    out_dir = Path(args.out_dir)
    downloads_dir = Path(os.path.expanduser(args.downloads_dir))
    dropped_ns = _parse_drop_list(Path(args.drop_list))
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [it for it in _parse_shortlist(shortlist_path) if args.start <= it.n <= args.end]
    if dropped_ns:
        items = [it for it in items if it.n not in dropped_ns]

    doi_to_n: Dict[str, int] = {}
    n_to_url: Dict[int, str] = {}
    for it in items:
        n_to_url[it.n] = it.url
        doi = _doi_from_shortlist_url(it.url)
        if doi:
            doi_to_n[doi] = it.n

    def is_done(n: int, url: str) -> bool:
        if _is_known_dataset_no_pdf(url) and (out_dir / f"{n}.zip").exists():
            return True
        return _is_pdf(out_dir / f"{n}.pdf")

    missing_ns = [it.n for it in items if not is_done(it.n, it.url)]

    print(f"[open] missing count: {len(missing_ns)}")
    if missing_ns:
        print(f"[open] missing: {missing_ns}")

    # Open tabs for missing
    opened = 0
    for it in items:
        if opened >= args.open_limit:
            break
        if is_done(it.n, it.url):
            continue
        print(f"[open] #{it.n}: {it.url}")
        _open_in_chrome(it.url)
        opened += 1
        time.sleep(0.3)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("results") / f"related_work_chrome_autoname_run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "events.log"

    processed: Set[str] = set()

    print(f"[watch] downloads_dir: {downloads_dir}")
    print(f"[watch] out_dir: {out_dir}")
    print("[watch] Now download PDFs in Chrome. This script will auto-copy/move + rename to <N>.pdf.")
    print("[watch] Press Ctrl+C to stop.")

    def log(line: str) -> None:
        print(line)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    while True:
        try:
            pdfs = sorted([p for p in downloads_dir.glob("*.pdf") if p.is_file()], key=lambda p: p.stat().st_mtime)
        except FileNotFoundError:
            pdfs = []

        for pdf in pdfs:
            key = f"{pdf}:{pdf.stat().st_size}:{pdf.stat().st_mtime}"
            if key in processed:
                continue
            # avoid grabbing files still being written
            if not _stable_file(pdf, stable_s=args.stable_s):
                continue
            processed.add(key)

            if not _is_pdf(pdf):
                log(f"[skip] not_pdf: {pdf.name}")
                continue

            dois = _extract_dois_from_pdf(pdf)
            matches = [d for d in dois if d in doi_to_n]
            matches = list(dict.fromkeys(matches))
            doi: Optional[str] = None
            if len(matches) == 1:
                doi = matches[0]
            elif len(matches) > 1:
                doi = _pick_best_doi(matches, pdf.name)
                if not doi:
                    log(f"[ambiguous] {pdf.name} (multiple shortlist DOIs: {matches[:5]})")
                    continue
            else:
                # Filename-based resolution fallback for cases where DOI text isn't extracted.
                doi = _pick_best_doi(list(doi_to_n.keys()), pdf.name)
                if not doi:
                    log(f"[unmatched] {pdf.name} (no shortlist DOI found; dois_found={dois[:5]})")
                    continue

            n = doi_to_n[doi]
            target = out_dir / f"{n}.pdf"
            if _is_pdf(target):
                log(f"[skip] target_exists #{n}: {target.name} (from {pdf.name})")
                continue

            if args.move:
                shutil.move(str(pdf), str(target))
                mode = "move"
            else:
                shutil.copy2(str(pdf), str(target))
                mode = "copy"
            log(f"[ok] #{n} {mode}: {pdf.name} -> {target}")

        if args.stop_when_complete:
            remaining = [n for n in missing_ns if not is_done(n, n_to_url.get(n, ""))]
            if not remaining:
                print(f"[done] All missing items filled. Log: {log_path}")
                return 0

        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
