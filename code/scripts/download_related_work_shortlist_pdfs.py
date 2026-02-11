#!/usr/bin/env python3
"""
Download PDFs for the curated related-work shortlist.

User workflow expectation:
- User keeps naming convention in /papers/manual as "<N>.pdf" where N matches the shortlist number.
- User may have VPN/institution access; some sites require a browser-like UA and a first "view" step.

What this script does:
- Parses results/related_work_recent_curated_shortlist_title_only.md (download list section).
- Skips already-downloaded PDFs (papers/manual/<N>.pdf).
- Attempts to auto-download remaining entries:
  - IEEE (10.1109/*): resolve arnumber via doi redirect, then use stampPDF/getPDF.jsp with cookies+UA.
  - Otherwise: use PDF URL from candidate pool table if available.
- Writes a run report with successes/failures and reasons.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ShortlistItem:
    n: int
    url: str
    title: str


def _run(cmd: List[str], *, timeout_s: int = 180, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s, check=check)


def _is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        head = path.read_bytes()[:4]
    except Exception:
        return False
    return head == b"%PDF"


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
        n = int(m.group(1))
        url = m.group(2).strip()
        title = m.group(3).strip()
        items.append(ShortlistItem(n=n, url=url, title=title))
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


def _load_candidate_pool_pdf_map(pool_md: Path) -> Dict[str, str]:
    """
    Map DOI URL -> PDF URL using the OpenAlex candidate pool markdown table.
    """
    pdf_map: Dict[str, str] = {}
    for line in pool_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        if line.startswith("| # |") or line.startswith("|---"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 7:
            continue
        doi_url = parts[4]
        pdf_url = parts[5]
        if doi_url.startswith("http") and pdf_url.startswith("http"):
            pdf_map[doi_url] = pdf_url
    return pdf_map


def _curl_download(url: str, out_path: Path, *, referer: Optional[str] = None, cookie_path: Optional[Path] = None) -> Tuple[bool, str]:
    cmd = ["curl", "-sS", "-L", "--max-time", "240", "-A", UA]
    if referer:
        cmd += ["-H", f"Referer: {referer}"]
    if cookie_path:
        cmd += ["-b", str(cookie_path), "-c", str(cookie_path)]
    cmd += ["-o", str(out_path), url]
    try:
        proc = _run(cmd, timeout_s=260, check=False)
    except Exception as exc:
        return False, f"curl_exc:{exc}"
    if proc.returncode != 0:
        return False, f"curl_rc={proc.returncode}"
    if not _is_pdf(out_path):
        # Keep a short marker for debugging (most likely HTML paywall).
        try:
            snippet = out_path.read_text(encoding="utf-8", errors="ignore")[:200].replace("\n", " ")
        except Exception:
            snippet = ""
        return False, f"not_pdf:{snippet[:120]}"
    return True, "ok"


def _extract_ieee_arnumber_from_doi(doi_url: str, *, cookie_path: Path) -> Optional[str]:
    # Use a browser-like UA. Without it, IEEE returns 418.
    cmd = ["curl", "-sS", "-L", "-I", "--max-time", "60", "-A", UA, "-b", str(cookie_path), "-c", str(cookie_path), doi_url]
    proc = _run(cmd, timeout_s=80, check=False)
    headers = proc.stdout.splitlines()
    # Find last location that looks like /document/<digits>/
    ar = None
    for h in headers:
        if h.lower().startswith("location:"):
            loc = h.split(":", 1)[1].strip()
            m = re.search(r"/document/(\d+)/?", loc)
            if m:
                ar = m.group(1)
    return ar


def _download_ieee_pdf(doi_url: str, out_pdf: Path, *, scratch_dir: Path) -> Tuple[bool, str]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cookie_path = scratch_dir / "ieee.cookies"

    ar = _extract_ieee_arnumber_from_doi(doi_url, cookie_path=cookie_path)
    if not ar:
        return False, "no_arnumber"

    # Step 1: "view" the document page to establish cookies/session.
    doc_url = f"https://ieeexplore.ieee.org/document/{ar}"
    _run(["curl", "-sS", "-L", "--max-time", "90", "-A", UA, "-b", str(cookie_path), "-c", str(cookie_path), doc_url, "-o", "/dev/null"], check=False)

    # Step 2: download via getPDF endpoint (returns application/pdf when authorized).
    pdf_url = f"https://ieeexplore.ieee.org/stampPDF/getPDF.jsp?tp=&arnumber={ar}&ref="
    tmp = out_pdf.with_suffix(".pdf.part")
    ok, msg = _curl_download(pdf_url, tmp, referer=doc_url, cookie_path=cookie_path)
    if not ok:
        tmp.unlink(missing_ok=True)
        return False, f"ieee_getpdf_failed:{msg}"
    tmp.replace(out_pdf)
    return True, "ok"


def _download_springer_pdf(doi_url: str, out_pdf: Path) -> Tuple[bool, str]:
    """
    Springer often blocks HTML but allows direct content/pdf/<doi>.pdf redirects.
    """
    m = re.search(r"https?://doi\.org/(10\.1007/[^\s]+)", doi_url)
    if not m:
        return False, "not_springer_doi"
    doi = m.group(1).rstrip(").,;")
    pdf_url = f"https://link.springer.com/content/pdf/{doi}.pdf"
    tmp = out_pdf.with_suffix(".pdf.part")
    ok, msg = _curl_download(pdf_url, tmp, referer=None, cookie_path=None)
    if not ok:
        tmp.unlink(missing_ok=True)
        return False, f"springer_failed:{msg}"
    tmp.replace(out_pdf)
    return True, "ok"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", type=str, default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--pool", type=str, default="results/related_work_recent_candidate_pool_v2_top700.md")
    ap.add_argument("--out-dir", type=str, default="papers/manual")
    ap.add_argument("--drop-list", type=str, default="configs/related_work_drop_list.txt")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--limit", type=int, default=9999, help="Max successful downloads in this run.")
    args = ap.parse_args(argv)

    shortlist_path = Path(args.shortlist)
    pool_path = Path(args.pool)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = _parse_shortlist(shortlist_path)
    items = [it for it in items if args.start <= it.n <= args.end]
    dropped_ns = _parse_drop_list(Path(args.drop_list))
    if dropped_ns:
        items = [it for it in items if it.n not in dropped_ns]

    pdf_map = _load_candidate_pool_pdf_map(pool_path) if pool_path.exists() else {}

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("results") / f"related_work_download_run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = run_dir / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    successes: List[Dict[str, str]] = []
    failures: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []

    ok_count = 0
    for it in items:
        target = out_dir / f"{it.n}.pdf"
        if _is_pdf(target):
            skipped.append({"n": str(it.n), "reason": "exists", "url": it.url, "title": it.title})
            continue
        if target.exists() and not _is_pdf(target):
            # Preserve user files; rename to .bad
            bad = out_dir / f"{it.n}.bad"
            try:
                target.replace(bad)
            except Exception:
                pass

        if ok_count >= args.limit:
            skipped.append({"n": str(it.n), "reason": "limit_reached", "url": it.url, "title": it.title})
            continue

        tmp = run_dir / f"{it.n}.part"
        tmp.unlink(missing_ok=True)

        ok = False
        msg = ""

        # Prefer IEEE specialized flow if DOI suggests IEEE.
        if "doi.org/10.1109/" in it.url or it.url.lower().startswith("https://doi.org/10.1109/"):
            ok, msg = _download_ieee_pdf(it.url, target, scratch_dir=scratch_dir)
        elif it.url.lower().startswith("https://doi.org/10.1007/"):
            ok, msg = _download_springer_pdf(it.url, target)
        else:
            pdf_url = pdf_map.get(it.url)
            if pdf_url:
                ok, msg = _curl_download(pdf_url, tmp, referer=it.url, cookie_path=None)
                if ok:
                    tmp.replace(target)
            else:
                # As a last resort, try the DOI URL directly (may redirect to PDF for OA).
                ok, msg = _curl_download(it.url, tmp, referer=None, cookie_path=None)
                if ok:
                    tmp.replace(target)

        if ok:
            ok_count += 1
            successes.append({"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": msg})
        else:
            failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": msg})
            tmp.unlink(missing_ok=True)

    (run_dir / "successes.json").write_text(json.dumps(successes, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "skipped.json").write_text(json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_lines = []
    summary_lines.append("# Related-work PDF download run")
    summary_lines.append("")
    summary_lines.append(f"- shortlist: `{shortlist_path}`")
    summary_lines.append(f"- pool: `{pool_path}`")
    summary_lines.append(f"- out_dir: `{out_dir}`")
    summary_lines.append(f"- time: {ts}")
    summary_lines.append(f"- successes: {len(successes)}")
    summary_lines.append(f"- failures: {len(failures)}")
    summary_lines.append(f"- skipped: {len(skipped)}")
    summary_lines.append("")
    if failures:
        summary_lines.append("## Failures (need manual download)")
        for f in failures[:60]:
            summary_lines.append(f"- {f['n']}. {f['url']} — {f['title']} ({f['error']})")
        if len(failures) > 60:
            summary_lines.append(f"- … plus {len(failures) - 60} more")
    summary_lines.append("")
    (run_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print(str(run_dir / "summary.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
