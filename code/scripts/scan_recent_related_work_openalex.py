#!/usr/bin/env python3
"""
Scan recent (default: 2020+) IMU gait-event/phase literature via OpenAlex.

Goal: produce a *candidate pool* (not auto-added into the curated thesis doc) so we can
add more recent papers without pulling in irrelevant HAR / person-ID / fall-detection work.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


OPENALEX_API = "https://api.openalex.org/works"


@dataclass(frozen=True)
class Candidate:
    title: str
    year: Optional[int]
    venue: str
    doi: Optional[str]
    openalex_url: str
    pdf_url: Optional[str]


def _http_get_json(url: str, timeout: float = 30.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "THThesis/1.0 (OpenAlex scan)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    return json.loads(data.decode("utf-8"))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _extract_doi(doi_url: Optional[str]) -> Optional[str]:
    if not doi_url:
        return None
    doi_url = doi_url.strip()
    m = re.search(r"(10\.\d{4,9}/[^\s]+)", doi_url, flags=re.I)
    if not m:
        return None
    doi = m.group(1)
    doi = doi.rstrip(").,;")
    return doi


def _best_pdf_url(work: Dict[str, Any]) -> Optional[str]:
    best = work.get("best_oa_location") or {}
    if isinstance(best, dict):
        pdf_url = best.get("pdf_url")
        if pdf_url:
            return str(pdf_url)
    # fallback: scan locations
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        pdf_url = (loc.get("pdf_url") or "").strip()
        if pdf_url:
            return pdf_url
    return None


def _extract_doi_from_anywhere(work: Dict[str, Any], *, pdf_url: Optional[str]) -> Optional[str]:
    doi = _extract_doi(work.get("doi"))
    if doi:
        return doi

    # Try obvious OpenAlex locations / landing URLs.
    primary = work.get("primary_location") or {}
    if isinstance(primary, dict):
        doi = _extract_doi(primary.get("landing_page_url"))
        if doi:
            return doi

    host = work.get("host_venue") or {}
    if isinstance(host, dict):
        doi = _extract_doi(host.get("url"))
        if doi:
            return doi

    # Fall back to parsing DOI-like patterns from any PDF URL we see.
    if pdf_url:
        doi = _extract_doi(pdf_url)
        if doi:
            return doi

    # As a last resort, scan all locations for a landing page that embeds DOI.
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        doi = _extract_doi(loc.get("landing_page_url"))
        if doi:
            return doi

    return None


def _make_query_url(
    *,
    query: str,
    from_year: int,
    per_page: int,
    cursor: str,
    mailto: Optional[str],
) -> str:
    filters = [
        f"from_publication_date:{from_year}-01-01",
    ]
    params = {
        "search": query,
        "per-page": str(per_page),
        "cursor": cursor,
        "filter": ",".join(filters),
    }
    if mailto:
        params["mailto"] = mailto
    return f"{OPENALEX_API}?{urllib.parse.urlencode(params)}"


def _is_relevant_title(title: str) -> bool:
    t = title.lower()
    # Must mention gait, and must relate to event/phase/segmentation (not generic gait recognition).
    if "gait" not in t:
        return False
    if any(k in t for k in ["event", "heel strike", "toe-off", "toe off", "initial contact", "terminal contact"]):
        return True
    if any(k in t for k in ["phase detection", "phase recognition", "phase estimation", "phase"]):
        return True
    if any(k in t for k in ["segmentation", "partition", "stride"]):
        return True
    return False


def _is_likely_irrelevant(title: str) -> bool:
    t = title.lower()
    # Exclude common non-target topics (still may contain "gait" but not about event/phase).
    if any(k in t for k in ["person identification", "biometric", "identification"]):
        return True
    if any(k in t for k in ["fall", "falls", "freezing of gait", "fog detection"]):
        # These can be gait-related but not event-proxy/event timing.
        return True
    if any(k in t for k in ["activity recognition", "har", "gesture"]):
        return True
    return False


def _iter_candidates(
    *,
    queries: Iterable[str],
    from_year: int,
    per_page: int,
    max_pages: int,
    mailto: Optional[str],
) -> List[Candidate]:
    out: List[Candidate] = []
    seen_doi: set[str] = set()
    seen_title: set[str] = set()

    for q in queries:
        cursor = "*"
        for _page in range(max_pages):
            url = _make_query_url(query=q, from_year=from_year, per_page=per_page, cursor=cursor, mailto=mailto)
            payload = _http_get_json(url)
            cursor = payload.get("meta", {}).get("next_cursor") or cursor
            results = payload.get("results") or []
            for work in results:
                if not isinstance(work, dict):
                    continue
                title = _clean(work.get("title") or "")
                if not title:
                    continue
                if not _is_relevant_title(title) or _is_likely_irrelevant(title):
                    continue
                title_key = title.lower()
                if title_key in seen_title:
                    continue

                doi = _extract_doi(work.get("doi"))
                if doi and doi.lower() in seen_doi:
                    continue

                year = work.get("publication_year")
                venue = ""
                host = work.get("host_venue") or {}
                if isinstance(host, dict):
                    venue = _clean(host.get("display_name") or "")
                openalex_url = str(work.get("id") or "")
                pdf_url = _best_pdf_url(work)
                doi = _extract_doi_from_anywhere(work, pdf_url=pdf_url)

                out.append(
                    Candidate(
                        title=title,
                        year=int(year) if isinstance(year, int) else None,
                        venue=venue,
                        doi=doi,
                        openalex_url=openalex_url,
                        pdf_url=pdf_url,
                    )
                )
                seen_title.add(title_key)
                if doi:
                    seen_doi.add(doi.lower())
            if not cursor or cursor == "*":
                break
    # newest first, then title
    out.sort(key=lambda c: (c.year or 0, c.title.lower()), reverse=True)
    return out


def _to_markdown(cands: List[Candidate], limit: int) -> str:
    lines: List[str] = []
    lines.append("# Recent related-work candidate pool (OpenAlex scan)")
    lines.append("")
    lines.append("This file is auto-generated. It is a *candidate pool* to curate from (not a bibliography).")
    lines.append("")
    lines.append("| # | Year | Title | Venue | DOI | PDF | OpenAlex |")
    lines.append("|---:|---:|---|---|---|---|---|")
    for i, c in enumerate(cands[:limit], start=1):
        doi = f"https://doi.org/{c.doi}" if c.doi else ""
        pdf = c.pdf_url or ""
        lines.append(
            "| "
            + " | ".join(
                [
                    str(i),
                    str(c.year or ""),
                    c.title.replace("|", "\\|"),
                    c.venue.replace("|", "\\|"),
                    doi,
                    pdf,
                    c.openalex_url,
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--from-year", type=int, default=2020)
    p.add_argument("--per-page", type=int, default=50)
    p.add_argument("--max-pages", type=int, default=3)
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--mailto", type=str, default="")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args(argv)

    queries = [
        '("gait event detection" IMU)',
        '("gait phase detection" IMU)',
        '("gait phase recognition" IMU)',
        '("heel strike" IMU)',
        '("toe off" IMU)',
        '("gait segmentation" IMU)',
        '(smartphone IMU "gait event")',
        '("initial contact" IMU gait)',
        '("terminal contact" IMU gait)',
        '("heel-strike" IMU gait)',
        '("toe-off" IMU gait)',
        '("stride segmentation" IMU)',
        '("gait cycle" segmentation IMU)',
        '("inertial" "gait event detection")',
        '("gyroscope" "gait event detection")',
        '("accelerometer" "gait event detection")',
        '("inertial" "gait phase estimation")',
        '("hilbert" gait phase IMU)',
        '("adaptive frequency oscillator" gait IMU)',
    ]

    cands = _iter_candidates(
        queries=queries,
        from_year=args.from_year,
        per_page=args.per_page,
        max_pages=args.max_pages,
        mailto=args.mailto.strip() or None,
    )

    out_path = Path(args.out) if args.out else Path("results") / (
        "related_work_recent_candidate_pool_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".md"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_to_markdown(cands, limit=args.limit), encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
