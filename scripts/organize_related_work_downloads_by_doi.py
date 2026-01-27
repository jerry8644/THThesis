#!/usr/bin/env python3
"""
Organize manually-downloaded PDFs (random filenames) into `papers/manual/<N>.pdf`.

Use case:
- You (or Atlas) download PDFs via a browser, but the filenames are publisher-specific.
- This script scans each PDF for DOI strings (using `strings`) and matches them to the shortlist.

Safety:
- Default mode is COPY (keeps the original file in Downloads).
- Use `--move` to move instead.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ShortlistItem:
    n: int
    url: str
    title: str


DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]{5,})\b", re.IGNORECASE)

MDPI_FILENAME_RE = re.compile(r"^(?P<prefix>[a-z]+)-(?P<vol>\d{1,2})-(?P<article>\d{4,5})", re.IGNORECASE)
MDPI_PREFIX_TO_DOI_TOKEN: Dict[str, str] = {
    # Common MDPI journals we see in this project.
    "sensors": "s",
    "biosensors": "bios",
    "app": "app",
    "applsci": "app",
    "electronics": "electronics",
    "ijerph": "ijerph",
    "engproc": "engproc",
}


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
    # Use system `strings` (available on macOS) to avoid extra deps.
    proc = _run(["strings", "-n", "8", str(pdf_path)], timeout_s=60)
    if proc.returncode != 0 and not proc.stdout:
        return []
    text = proc.stdout

    def sanitize(d: str) -> Optional[str]:
        d = d.strip().rstrip(").,;")
        if not d:
            return None
        # Common extraction artifact: IEEE DOIs concatenated with a word (no whitespace).
        if d.lower().startswith("10.1109/"):
            d2 = re.sub(r"[a-z]+$", "", d, flags=re.IGNORECASE)
            if d2 and "10.1109/" in d2:
                d = d2
        # Avoid absurdly long tokens (often DOI + title merged).
        if len(d) > 120:
            return None
        return d.lower()

    dois: List[str] = []
    for m in DOI_RE.finditer(text):
        dd = sanitize(m.group(1))
        if not dd:
            continue
        dois.append(dd)

    # De-dupe while preserving order.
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
    out = []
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
        # MDPI PDFs sometimes embed multiple DOIs; filename carries stable journal/vol/article hints.
        mdpi = _pick_best_doi_mdpi(candidates, filename)
        return mdpi
    # Require a unique best to avoid silent wrong assignment.
    if len(scored) > 1 and scored[1][1] == best_score:
        mdpi = _pick_best_doi_mdpi([c for c, _ in scored if _ == best_score], filename)
        return mdpi
    return best


def _pick_best_doi_mdpi(candidates: Sequence[str], filename: str) -> Optional[str]:
    m = MDPI_FILENAME_RE.match(filename.lower())
    if not m:
        return None
    prefix = m.group("prefix").lower()
    vol = m.group("vol")
    article_raw = m.group("article")
    article = article_raw.lstrip("0") or "0"
    token = MDPI_PREFIX_TO_DOI_TOKEN.get(prefix)
    if not token:
        return None

    # MDPI DOI tails are commonly like:
    # - sensors: s{vol}{issue}{article} (e.g., s21123989 for Sensors 21(12):3989)
    # - biosensors: bios{vol}{issue}{article} (e.g., bios10090109 for Biosensors 10(9):109)
    # - app: app{vol}{issue}{article}
    # We use “starts with token+vol” and “ends with article (no leading zeros)” as a robust match.
    matches = []
    for doi in candidates:
        d = doi.lower()
        if not d.startswith("10.3390/"):
            continue
        try:
            tail = d.split("/", 1)[1]
        except Exception:
            continue
        if not tail.startswith(f"{token}{vol}"):
            continue
        if not tail.endswith(article):
            continue
        matches.append(doi)

    # Unique match only.
    if len(matches) == 1:
        return matches[0]
    return None


def _read_drop_list(path: Optional[Path]) -> set[int]:
    if not path:
        return set()
    if not path.exists():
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


def _open_url(url: str, *, app: Optional[str] = None) -> None:
    cmd = ["open"]
    if app:
        cmd += ["-a", app]
    cmd.append(url)
    _run(cmd, timeout_s=5)


def _wait_for_new_pdf(
    in_dir: Path,
    *,
    after_ts: float,
    timeout_s: int,
    settle_s: float,
) -> Optional[Path]:
    deadline = time.time() + timeout_s
    last_size: Dict[Path, int] = {}
    last_change: Dict[Path, float] = {}

    def consider(p: Path) -> bool:
        if not p.is_file() or not p.name.lower().endswith(".pdf"):
            return False
        try:
            st = p.stat()
        except Exception:
            return False
        if st.st_mtime < after_ts:
            return False
        if st.st_size < 1024:
            return False
        if not _is_pdf(p):
            return False
        return True

    while time.time() < deadline:
        pdfs = [p for p in in_dir.glob("*.pdf") if consider(p)]
        pdfs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in pdfs:
            try:
                size = p.stat().st_size
            except Exception:
                continue
            prev = last_size.get(p)
            now = time.time()
            if prev is None or prev != size:
                last_size[p] = size
                last_change[p] = now
                continue
            # Stable size for settle_s seconds.
            if now - last_change.get(p, now) >= settle_s:
                return p
        time.sleep(0.5)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--in-dir", default=str(Path.home() / "Downloads"))
    ap.add_argument("--out-dir", default="papers/manual")
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt", help="Shortlist numbers to skip.")
    ap.add_argument("--move", action="store_true", help="Move files instead of copying.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--open-missing",
        action="store_true",
        help="Open missing shortlist items in a browser, then wait for you to download a PDF into --in-dir and rename it to <N>.pdf.",
    )
    ap.add_argument("--browser-app", default=None, help="macOS app name for `open -a <app>` (e.g., 'Google Chrome').")
    ap.add_argument("--timeout-s", type=int, default=180, help="Per-item wait timeout (seconds) for manual downloads.")
    ap.add_argument("--settle-s", type=float, default=2.0, help="Require stable file size for this many seconds.")
    ap.add_argument("--only-missing", action="store_true", help="In file-organize mode, skip PDFs whose target exists.")
    args = ap.parse_args(argv)

    shortlist_path = Path(args.shortlist)
    in_dir = Path(os.path.expanduser(args.in_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = _parse_shortlist(shortlist_path)
    drop = _read_drop_list(Path(args.drop_list) if args.drop_list else None)
    doi_to_n: Dict[str, int] = {}
    for it in items:
        doi = _doi_from_shortlist_url(it.url)
        if doi:
            doi_to_n[doi] = it.n

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("results") / f"related_work_organize_run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, List[dict]] = {"assigned": [], "unmatched": [], "ambiguous": [], "skipped": []}

    if args.open_missing:
        # Interactive mode: open only missing items, then move/copy the newly downloaded PDF to out_dir/<N>.pdf.
        # This avoids fragile "curl DOI" fetching (often blocked by bot checks).
        missing = [it for it in items if it.n not in drop and not _is_pdf(out_dir / f"{it.n}.pdf")]
        for it in missing:
            print(f"[open] #{it.n} {it.url} — {it.title}")
            if not args.dry_run:
                _open_url(it.url, app=args.browser_app)

            if args.dry_run:
                results["assigned"].append({"n": it.n, "url": it.url, "title": it.title, "mode": "dry-open"})
                continue

            start_ts = time.time()
            pdf = _wait_for_new_pdf(
                in_dir,
                after_ts=start_ts,
                timeout_s=int(args.timeout_s),
                settle_s=float(args.settle_s),
            )
            if not pdf:
                results["skipped"].append({"n": it.n, "url": it.url, "reason": "timeout_waiting_for_pdf"})
                print(f"[skip] #{it.n} timeout waiting for a new PDF in {in_dir}")
                continue

            target = out_dir / f"{it.n}.pdf"
            if _is_pdf(target):
                results["skipped"].append({"n": it.n, "file": str(pdf), "reason": f"target_exists:{target}"})
                print(f"[skip] #{it.n} target already exists: {target}")
                continue

            if args.move:
                shutil.move(str(pdf), str(target))
                mode = "move"
            else:
                shutil.copy2(str(pdf), str(target))
                mode = "copy"

            results["assigned"].append(
                {"n": it.n, "url": it.url, "title": it.title, "downloaded": str(pdf), "target": str(target), "mode": mode}
            )
            print(f"[ok] #{it.n} {mode}: {pdf.name} -> {target}")

        (run_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "summary.md").write_text(
            "\n".join(
                [
                    "# Related-work manual download run",
                    "",
                    f"- shortlist: `{shortlist_path}`",
                    f"- in_dir: `{in_dir}`",
                    f"- out_dir: `{out_dir}`",
                    f"- drop_list: `{args.drop_list}`",
                    f"- opened_missing: {len(missing)}",
                    f"- assigned: {len(results['assigned'])}",
                    f"- skipped: {len(results['skipped'])}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print(str(run_dir / "summary.md"))
        return 0

    pdfs = sorted([p for p in in_dir.glob("*.pdf") if p.is_file()])
    for pdf in pdfs:
        if not _is_pdf(pdf):
            results["skipped"].append({"file": str(pdf), "reason": "not_pdf"})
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
                results["ambiguous"].append({"file": str(pdf), "matches": matches[:10]})
                continue
        else:
            # No direct DOI match found in text: try filename-based resolution.
            # This is common for some MDPI PDFs where extractable DOI text is missing.
            candidates = list(doi_to_n.keys())
            doi = _pick_best_doi(candidates, pdf.name)
            if not doi:
                results["unmatched"].append({"file": str(pdf), "dois_found": dois[:10]})
                continue

        n = doi_to_n[doi]
        if n in drop:
            results["skipped"].append({"file": str(pdf), "reason": f"drop_list:{n}", "doi": doi})
            continue
        target = out_dir / f"{n}.pdf"

        if _is_pdf(target):
            if args.only_missing:
                results["skipped"].append({"file": str(pdf), "reason": f"target_exists:{target}"})
                continue
            # If not `--only-missing`, we keep scanning so we can still surface ambiguous/unmatched
            # but we do not re-copy over existing targets.
            results["skipped"].append({"file": str(pdf), "reason": f"target_exists:{target}"})
            continue

        if args.dry_run:
            results["assigned"].append({"file": str(pdf), "target": str(target), "doi": doi, "mode": "dry-run"})
            continue

        if args.move:
            shutil.move(str(pdf), str(target))
            mode = "move"
        else:
            shutil.copy2(str(pdf), str(target))
            mode = "copy"

        results["assigned"].append({"file": str(pdf), "target": str(target), "doi": doi, "mode": mode})

    (run_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_lines = []
    summary_lines.append("# Related-work organize run")
    summary_lines.append("")
    summary_lines.append(f"- in_dir: `{in_dir}`")
    summary_lines.append(f"- out_dir: `{out_dir}`")
    summary_lines.append(f"- mode: {'move' if args.move else 'copy'}")
    summary_lines.append(f"- assigned: {len(results['assigned'])}")
    summary_lines.append(f"- unmatched: {len(results['unmatched'])}")
    summary_lines.append(f"- ambiguous: {len(results['ambiguous'])}")
    summary_lines.append(f"- skipped: {len(results['skipped'])}")
    summary_lines.append("")
    (run_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(str(run_dir / "summary.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
