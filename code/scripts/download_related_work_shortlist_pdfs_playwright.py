#!/usr/bin/env python3
"""
Headful browser PDF downloader for the related-work shortlist (Playwright).

Why this exists:
- Many publishers (Elsevier/MDPI/AIP/...) block simple curl/wget downloads (Cloudflare/Akamai JS challenges).
- If you have VPN / institutional access in a real browser, downloading via browser automation is usually feasible.

What this script does:
- Parses `results/related_work_recent_curated_shortlist_title_only.md` for the numbered DOI list.
- Skips already-present `papers/manual/<N>.pdf`.
- For each missing item:
  1) Tries to download using a known PDF URL from the OpenAlex candidate pool (if available) via `context.request.get`
     (shares cookies with the browser profile).
  2) Falls back to opening the DOI in a real Chromium window and clicking likely "PDF" / "View PDF" / "Download PDF"
     elements, capturing browser downloads.

Notes:
- This does NOT bypass paywalls. If your access requires login/captcha, you'll need to do that once in the opened
  browser window; cookies persist in the profile directory you provide.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ShortlistItem:
    n: int
    url: str
    title: str


def _is_pdf_bytes(data: bytes) -> bool:
    return len(data) >= 5 and data[:4] == b"%PDF"


def _is_pdf_file(path: Path) -> bool:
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
        items.append(ShortlistItem(n=int(m.group(1)), url=m.group(2).strip(), title=m.group(3).strip()))
    return items


def _is_known_dataset_no_pdf(url: str) -> bool:
    # Zenodo DOI often points to datasets (zip) rather than a paper PDF.
    return url.startswith("https://doi.org/10.5281/zenodo.")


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


def _dedupe_keep_order(xs: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in xs:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _extract_pdf_candidates_from_dom(page) -> List[str]:
    """
    Best-effort: pull hrefs that look like PDFs or download endpoints.
    """
    hrefs = page.eval_on_selector_all(
        "a[href]",
        "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
    )
    abs_urls: List[str] = []
    base = page.url
    for h in hrefs:
        h = str(h).strip()
        if not h or h.startswith("javascript:") or h.startswith("#"):
            continue
        if h.startswith("//"):
            h = "https:" + h
        if h.startswith("/"):
            # crude but ok for our use; Playwright can resolve anyway via page.goto.
            h = base.rstrip("/") + h
        abs_urls.append(h)

    def looks_like_pdf(u: str) -> bool:
        u2 = u.lower()
        return (
            ".pdf" in u2
            or "pdfdownload" in u2
            or "/pdf" in u2
            or "download=pdf" in u2
            or "type=pdf" in u2
        )

    return _dedupe_keep_order([u for u in abs_urls if looks_like_pdf(u)])


def _try_request_download(context, url: str, out_pdf: Path, *, timeout_ms: int) -> Tuple[bool, str]:
    try:
        resp = context.request.get(url, timeout=timeout_ms, headers={"User-Agent": UA})
    except Exception as exc:
        return False, f"request_exc:{exc}"
    try:
        ok = resp.ok
        body = resp.body()
        ctype = (resp.headers.get("content-type") or "").lower()
    except Exception as exc:
        return False, f"request_read_exc:{exc}"
    if not ok:
        return False, f"request_status:{getattr(resp, 'status', None)}"
    if "pdf" not in ctype and not _is_pdf_bytes(body):
        return False, f"not_pdf_content_type:{ctype[:60]}"
    out_pdf.write_bytes(body)
    if not _is_pdf_file(out_pdf):
        out_pdf.unlink(missing_ok=True)
        return False, "saved_not_pdf"
    return True, "ok"


def _try_click_download(context, page, out_pdf: Path, *, timeout_ms: int) -> Tuple[bool, str]:
    """
    Try clicking likely PDF buttons/links and capture a browser download.
    """
    selectors = [
        "a:has-text('View PDF')",
        "a:has-text('Download PDF')",
        "a:has-text('PDF')",
        "button:has-text('View PDF')",
        "button:has-text('Download PDF')",
        "button:has-text('PDF')",
        "a[aria-label*='PDF']",
        "button[aria-label*='PDF']",
    ]

    for sel in selectors:
        loc = page.locator(sel).first
        try:
            if loc.count() == 0:
                continue
        except Exception:
            continue
        try:
            with page.expect_download(timeout=timeout_ms) as dl_info:
                loc.click(timeout=timeout_ms)
            dl = dl_info.value
        except Exception:
            continue
        try:
            tmp_path = dl.path()
            # Some downloads are not immediately available on disk; use save_as.
            dl.save_as(out_pdf)
        except Exception as exc:
            try:
                out_pdf.unlink(missing_ok=True)
            except Exception:
                pass
            return False, f"download_save_exc:{exc}"
        if _is_pdf_file(out_pdf):
            return True, "ok"
        out_pdf.unlink(missing_ok=True)
        return False, "downloaded_not_pdf"

    return False, "no_click_download"

def _wait_for_manual_download(page, out_pdf: Path, *, timeout_ms: int) -> Tuple[bool, str]:
    """
    Human-in-the-loop fallback: keep the browser open and wait for the user to click a download button.
    The captured download will be saved as out_pdf.
    """
    try:
        page.bring_to_front()
    except Exception:
        pass

    try:
        with page.expect_download(timeout=timeout_ms) as dl_info:
            # Block until any download is triggered on this page.
            pass
        dl = dl_info.value
        dl.save_as(out_pdf)
    except Exception as exc:
        return False, f"manual_no_download:{exc}"

    if _is_pdf_file(out_pdf):
        return True, "manual_ok"
    out_pdf.unlink(missing_ok=True)
    return False, "manual_downloaded_not_pdf"


def _manual_step(page, out_pdf: Path, *, timeout_ms: int) -> Tuple[bool, str]:
    """
    Interactive manual step:
    - Press Enter to let the script capture the next browser download and rename it to <N>.pdf.
    - Type 'n' then Enter if you downloaded/saved the PDF yourself and want the script to proceed
      (it will verify out_pdf exists and is a valid PDF).
    - Type 's' then Enter to skip this item.
    """
    # Non-interactive shells can't prompt; just wait for a download event.
    if not sys.stdin.isatty():
        return _wait_for_manual_download(page, out_pdf, timeout_ms=timeout_ms)

    while True:
        try:
            cmd = input("[manual] Enter=捕捉下載並自動命名 | n=我已手動存好< N>.pdf | s=跳過 > ").strip().lower()
        except EOFError:
            cmd = ""
        except KeyboardInterrupt:
            return False, "manual_interrupted"

        if cmd == "s":
            return False, "manual_skipped_by_user"
        if cmd == "n":
            if _is_pdf_file(out_pdf):
                return True, "manual_external_ok"
            print(f"[manual] still missing/invalid: {out_pdf}")
            continue
        # Default: capture a real browser download and save_as(out_pdf).
        ok, msg = _wait_for_manual_download(page, out_pdf, timeout_ms=timeout_ms)
        if ok:
            return True, msg
        print(f"[manual] download capture failed: {msg}")

def _manual_no_prompt(page, out_pdf: Path, *, timeout_ms: int) -> Tuple[bool, str]:
    """
    Non-interactive manual mode:
    - Open the page.
    - User clicks the browser's PDF download button.
    - Script captures the next download and saves as out_pdf, then proceeds automatically.
    """
    return _wait_for_manual_download(page, out_pdf, timeout_ms=timeout_ms)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", type=str, default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--pool", type=str, default="results/related_work_recent_candidate_pool_v2_top700.md")
    ap.add_argument("--out-dir", type=str, default="papers/manual")
    ap.add_argument("--profile-dir", type=str, default=".cache/related_work_playwright_profile")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--timeout-ms", type=int, default=90000)
    ap.add_argument("--limit", type=int, default=9999, help="Max successful downloads in this run.")
    ap.add_argument("--headless", action="store_true", help="Run headless (not recommended for paywall/captcha sites).")
    ap.add_argument(
        "--manual",
        action="store_true",
        help="If automation fails, pause and let you manually click 'Download PDF' in the opened browser; still saves as <N>.pdf.",
    )
    ap.add_argument(
        "--manual-no-prompt",
        action="store_true",
        help="In --manual mode, do not prompt in terminal; just wait for your next browser download and auto-save as <N>.pdf.",
    )
    ap.add_argument("--manual-timeout-ms", type=int, default=300000, help="How long to wait for a manual download per item.")
    ap.add_argument(
        "--open-only",
        action="store_true",
        help="Open each DOI page in order and rely on manual download only (no auto clicking / direct requests).",
    )
    args = ap.parse_args(argv)

    shortlist_path = Path(args.shortlist)
    pool_path = Path(args.pool)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(args.profile_dir)
    profile_dir.parent.mkdir(parents=True, exist_ok=True)

    items = _parse_shortlist(shortlist_path)
    items = [it for it in items if args.start <= it.n <= args.end]
    pdf_map = _load_candidate_pool_pdf_map(pool_path) if pool_path.exists() else {}

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("results") / f"related_work_playwright_download_run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    successes: List[Dict[str, str]] = []
    failures: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []

    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("Missing dependency: playwright. Install with: venv/bin/python -m pip install playwright", file=sys.stderr)
        print("Then install browser with: venv/bin/python -m playwright install chromium", file=sys.stderr)
        return 2

    ok_count = 0
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=args.headless,
            accept_downloads=True,
            downloads_path=str(out_dir),
            viewport={"width": 1400, "height": 900},
            user_agent=UA,
        )
        context.set_default_timeout(args.timeout_ms)

        for it in items:
            target = out_dir / f"{it.n}.pdf"
            if _is_known_dataset_no_pdf(it.url) and (out_dir / f"{it.n}.zip").exists():
                skipped.append({"n": str(it.n), "reason": "dataset_no_pdf(zip_present)", "url": it.url, "title": it.title})
                continue
            if _is_pdf_file(target):
                skipped.append({"n": str(it.n), "reason": "exists", "url": it.url, "title": it.title})
                continue
            if ok_count >= args.limit:
                skipped.append({"n": str(it.n), "reason": "limit_reached", "url": it.url, "title": it.title})
                continue

            # 1) If OpenAlex gave us a direct PDF URL, try to fetch it with the browser context cookies.
            if not args.open_only:
                pdf_url = pdf_map.get(it.url)
                if pdf_url:
                    ok, msg = _try_request_download(context, pdf_url, target, timeout_ms=args.timeout_ms)
                    if ok:
                        ok_count += 1
                        successes.append(
                            {"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": f"request:{pdf_url}"}
                        )
                        continue
                    target.unlink(missing_ok=True)

            page = context.new_page()
            try:
                page.goto(it.url, wait_until="domcontentloaded", timeout=args.timeout_ms)
                page.wait_for_timeout(1200)

                if args.open_only:
                    # Manual-only mode: just wait for the user to download the PDF.
                    if args.manual:
                        print(f"[manual] #{it.n} open: {it.url}")
                        print(f"[manual] click the PDF download button in the browser; saving as {target}")
                        ok3, msg3 = _manual_no_prompt(page, target, timeout_ms=args.manual_timeout_ms)
                        if ok3:
                            ok_count += 1
                            successes.append({"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": msg3})
                        else:
                            failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": msg3})
                        continue
                    failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": "open_only_requires_--manual"})
                    continue

                # 2) Try clicking PDF-like elements that trigger a download.
                ok, msg = _try_click_download(context, page, target, timeout_ms=args.timeout_ms)
                if ok:
                    ok_count += 1
                    successes.append({"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": f"click:{msg}"})
                    continue

                # 3) Try to discover a PDF URL from DOM and fetch it (re-using cookies).
                candidates = _extract_pdf_candidates_from_dom(page)[:25]
                fetched = False
                last_err = msg
                for cand in candidates:
                    ok2, msg2 = _try_request_download(context, cand, target, timeout_ms=args.timeout_ms)
                    if ok2:
                        ok_count += 1
                        successes.append({"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": f"dom_request:{cand}"})
                        fetched = True
                        break
                    target.unlink(missing_ok=True)
                    last_err = msg2

                if not fetched:
                    if args.manual:
                        print(f"[manual] #{it.n} click Download PDF now: {it.url}")
                        if args.manual_no_prompt:
                            print(f"[manual] click the PDF download button in the browser; saving as {target}")
                            ok3, msg3 = _manual_no_prompt(page, target, timeout_ms=args.manual_timeout_ms)
                        else:
                            ok3, msg3 = _manual_step(page, target, timeout_ms=args.manual_timeout_ms)
                        if ok3:
                            ok_count += 1
                            successes.append(
                                {"n": str(it.n), "path": str(target), "url": it.url, "title": it.title, "note": msg3}
                            )
                        else:
                            failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": msg3})
                    else:
                        failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": last_err})
            except Exception as exc:
                target.unlink(missing_ok=True)
                failures.append({"n": str(it.n), "url": it.url, "title": it.title, "error": f"exc:{exc}"})
            finally:
                try:
                    page.close()
                except Exception:
                    pass

        try:
            context.close()
        except Exception:
            pass

    (run_dir / "successes.json").write_text(json.dumps(successes, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "skipped.json").write_text(json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = []
    summary.append("# Related-work Playwright PDF download run")
    summary.append("")
    summary.append(f"- shortlist: `{shortlist_path}`")
    summary.append(f"- pool: `{pool_path}`")
    summary.append(f"- out_dir: `{out_dir}`")
    summary.append(f"- profile_dir: `{profile_dir}`")
    summary.append(f"- time: {ts}")
    summary.append(f"- successes: {len(successes)}")
    summary.append(f"- failures: {len(failures)}")
    summary.append(f"- skipped: {len(skipped)}")
    summary.append("")
    if failures:
        summary.append("## Failures")
        for f in failures[:80]:
            summary.append(f"- {f['n']}. {f['url']} — {f['title']} ({f['error']})")
        if len(failures) > 80:
            summary.append(f"- … plus {len(failures) - 80} more")
        summary.append("")
    (run_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    print(str(run_dir / "summary.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
