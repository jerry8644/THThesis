#!/usr/bin/env python3
"""
Curate a shortlist of recent related work from an OpenAlex-derived candidate pool.

Input: a markdown table produced by scripts/scan_recent_related_work_openalex.py
Output: a markdown shortlist with relevance scoring + download list for manual PDF intake.

This intentionally avoids adding items directly into the thesis bibliography; it produces a
ranked "to-download/to-intake" list the user can action.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


OPENALEX_WORKS_API = "https://api.openalex.org/works/"


@dataclass(frozen=True)
class PoolRow:
    year: Optional[int]
    title: str
    doi_url: Optional[str]
    pdf_url: Optional[str]
    openalex_url: str


@dataclass(frozen=True)
class CuratedItem:
    score: float
    priority: str
    year: Optional[int]
    title: str
    venue: str
    doi_url: Optional[str]
    pdf_url: Optional[str]
    openalex_url: str
    why: List[str]


def _http_get_json(url: str, *, timeout: float = 30.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "THThesis/1.0 (curation)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    return json.loads(data.decode("utf-8"))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _extract_openalex_id(openalex_url: str) -> Optional[str]:
    m = re.search(r"(W\d+)$", openalex_url.strip())
    if not m:
        return None
    return m.group(1)


def _parse_pool_markdown(path: Path) -> List[PoolRow]:
    rows: List[PoolRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        if line.startswith("| # |"):
            continue
        if line.startswith("|---"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 7:
            continue
        # parts: #, Year, Title, Venue, DOI, PDF, OpenAlex
        year = int(parts[1]) if parts[1].isdigit() else None
        title = _clean(parts[2])
        doi_url = parts[4] if parts[4].startswith("http") else None
        pdf_url = parts[5] if parts[5].startswith("http") else None
        openalex_url = parts[6] if parts[6].startswith("http") else ""
        rows.append(PoolRow(year=year, title=title, doi_url=doi_url, pdf_url=pdf_url, openalex_url=openalex_url))
    return rows


def _abstract_tokens(work: Dict[str, Any]) -> set[str]:
    inv = work.get("abstract_inverted_index")
    if not isinstance(inv, dict):
        return set()
    return {str(k).lower() for k in inv.keys()}


def _concept_tokens(work: Dict[str, Any]) -> set[str]:
    toks: set[str] = set()
    for c in work.get("concepts") or []:
        if not isinstance(c, dict):
            continue
        name = (c.get("display_name") or "").strip().lower()
        if name:
            toks.add(name)
    return toks


def _keyword_hits(text: str, tokens: set[str], keywords: Sequence[str]) -> int:
    t = text.lower()
    hits = 0
    for k in keywords:
        k_l = k.lower()
        # Count a hit if it appears in title/venue string or in abstract inverted keys.
        if k_l in t:
            hits += 1
            continue
        if " " in k_l:
            # Approximate phrase hit by token overlap.
            words = [w for w in re.split(r"[\s\-]+", k_l) if w]
            if words and sum(1 for w in words if w in tokens) >= max(2, len(words) // 2):
                hits += 1
        else:
            if k_l in tokens:
                hits += 1
    return hits


def _keyword_hits_title_only(text: str, keywords: Sequence[str]) -> int:
    t = text.lower()
    hits = 0
    for k in keywords:
        k_l = k.lower()
        if k_l in t:
            hits += 1
    return hits


def _score_work(row: PoolRow, work: Dict[str, Any]) -> CuratedItem:
    title = row.title
    year = row.year or work.get("publication_year")
    venue = ""
    host = work.get("host_venue") or {}
    if isinstance(host, dict):
        venue = _clean(host.get("display_name") or "")

    doi_url = row.doi_url or (work.get("doi") or "")
    doi_url = doi_url if isinstance(doi_url, str) and doi_url.startswith("http") else None
    pdf_url = row.pdf_url
    best = work.get("best_oa_location") or {}
    if not pdf_url and isinstance(best, dict) and best.get("pdf_url"):
        pdf_url = str(best.get("pdf_url"))

    openalex_url = row.openalex_url or str(work.get("id") or "")

    tokens = _abstract_tokens(work)
    concepts = _concept_tokens(work)
    title_l = title.lower()

    why: List[str] = []
    score = 0.0

    # Hard relevance: gait + IMU/inertial + detection/segmentation/estimation.
    if "gait" not in title_l:
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["no_gait_in_title"])

    imu_markers = [
        "imu",
        "inertial",
        "inertial measurement unit",
        "inertial sensor",
        "accelerometer",
        "gyroscope",
        "wearable",
    ]
    imu_hit = _keyword_hits(title, tokens, imu_markers) or any(
        c in concepts for c in ["inertial measurement unit", "accelerometer", "gyroscope", "wearable sensors", "wearable sensor"]
    )
    if not imu_hit:
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["not_imu_based"])

    task_words = ["detect", "detection", "segmentation", "segment", "recognition", "estimate", "estimation", "prediction", "predict"]
    if not any(w in title_l for w in task_words):
        return CuratedItem(
            0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["not_about_detection_or_estimation"]
        )

    include_kw = [
        "gait event",
        "event detection",
        "heel strike",
        "toe off",
        "initial contact",
        "terminal contact",
        "phase detection",
        "phase estimation",
        "phase recognition",
        "stride segmentation",
        "gait segmentation",
        "partitioning",
        "real-world",
        "free-living",
        "turning",
        "curved walking",
        "terrain",
        "pathological",
        "parkinson",
        "stroke",
        "older adults",
        "smartphone",
        "single imu",
        "waist",
        "pocket",
        "sacrum",
        "ear-worn",
        "head-worn",
        "imu",
        "inertial",
        "gyroscope",
        "accelerometer",
        "unsupervised",
        "self-supervised",
        "domain adaptation",
        "cross-subject",
        "cross-session",
    ]
    exclude_kw = [
        "activity recognition",
        "human activity recognition",
        "har",
        "gesture",
        "biometric",
        "person identification",
        "identification",
        "authentication",
        "localization",
        "pdr",
        "pedestrian dead reckoning",
        "fall detection",
        "freezing of gait",
        "fog",
        "local position",
        "uwb",
        "ultrawideband",
    ]

    inc = _keyword_hits(title, tokens, include_kw)
    # Exclusion is title-only to avoid over-penalizing papers whose abstract mentions (e.g.) datasets.
    exc = _keyword_hits_title_only(title, exclude_kw)

    if inc == 0:
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["missing_event_phase_terms"])

    score += 5.0 * inc
    if exc:
        score -= 12.0 * exc
        why.append(f"exclude_hits={exc}")

    # Prefer recent.
    if isinstance(year, int):
        if year >= 2025:
            score += 18
            why.append("recent>=2025")
        elif year >= 2023:
            score += 12
            why.append("recent>=2023")
        elif year >= 2021:
            score += 6
            why.append("recent>=2021")
        else:
            score += 0

    # Prefer topics that directly stress-test robustness (good for our novelty positioning).
    robustness_markers = [
        "turning",
        "curved",
        "terrain",
        "free-living",
        "real-world",
        "placement",
        "pocket",
        "orientation",
        "pathological",
        "parkinson",
        "stroke",
    ]
    rob = _keyword_hits(title, tokens, robustness_markers)
    if rob:
        score += 8.0 * rob
        why.append(f"robustness_markers={rob}")

    # Prefer single-sensor smartphone/waist (closest to our setting).
    placement_markers = ["smartphone", "waist", "pocket", "sacrum", "single imu"]
    pm = _keyword_hits(title, tokens, placement_markers)
    if pm:
        score += 6.0 * pm
        why.append(f"single_device_markers={pm}")

    # Penalize if the concepts suggest it's mainly robotics/exoskeleton control (still relevant, but secondary).
    if any(c in concepts for c in ["exoskeleton", "robot", "robotics", "prosthesis"]):
        score -= 8
        why.append("robotics_penalty")

    # Boost for unsupervised/self-supervised/adaptive framing (close to our "label-free proxy" narrative).
    label_free_markers = ["unsupervised", "self-supervised", "adaptive", "weakly supervised", "label-free"]
    lfm = _keyword_hits(title, tokens, label_free_markers)
    if lfm:
        score += 10.0 * lfm
        why.append(f"label_free_markers={lfm}")

    # Prefer if we have a PDF URL (faster to intake).
    if pdf_url:
        score += 4
        why.append("has_pdf_url")

    # Some titles are too generic; keep but lower priority.
    if len(title) < 20:
        score -= 10
        why.append("title_too_short")

    # Decide priority buckets.
    priority = "medium"
    if score >= 75:
        priority = "high"
    elif score >= 50:
        priority = "medium"
    else:
        priority = "low"

    # Add positive why tags for interpretability.
    if inc:
        why.append(f"include_hits={inc}")

    return CuratedItem(score, priority, year if isinstance(year, int) else None, title, venue, doi_url, pdf_url, openalex_url, why)


def _score_row_title_only(row: PoolRow) -> CuratedItem:
    title = row.title
    year = row.year
    venue = ""
    doi_url = row.doi_url
    pdf_url = row.pdf_url
    openalex_url = row.openalex_url

    title_l = title.lower()
    why: List[str] = []
    score = 0.0

    if "gait" not in title_l:
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["no_gait_in_title"])

    # Require sensor/IMU hint in the title (title-only mode cannot use abstracts).
    imu_markers = [
        "imu",
        "inertial",
        "inertial measurement",
        "accelerometer",
        "gyroscope",
        "wearable",
        "smartphone",
        "sacral",
        "sacrum",
        "pocket",
        "waist",
        "shank",
        "ankle",
        "thigh",
        "foot",
        "ear-worn",
        "head-mounted",
    ]
    if not any(m in title_l for m in imu_markers):
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["no_imu_marker_in_title"])

    # Require method-task intent (avoid biomechanics-only gait-phase papers).
    task_words = ["detect", "detection", "segmentation", "segment", "recognition", "estimate", "estimation", "prediction", "predict"]
    if not any(w in title_l for w in task_words):
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, ["no_detection_intent_in_title"])

    # Exclusions (title-only).
    exclude_kw = [
        "activity recognition",
        "human activity recognition",
        "har",
        "gesture",
        "biometric",
        "person identification",
        "identification",
        "authentication",
        "localization",
        "pdr",
        "pedestrian dead reckoning",
        "fall detection",
        "freezing of gait",
        "fog",
        "uwb",
        "ultrawideband",
    ]
    exc = _keyword_hits_title_only(title, exclude_kw)
    if exc:
        return CuratedItem(0.0, "drop", year, title, venue, doi_url, pdf_url, openalex_url, [f"exclude_title_hits={exc}"])

    include_kw = [
        "gait event",
        "event detection",
        "heel strike",
        "toe off",
        "initial contact",
        "terminal contact",
        "phase detection",
        "phase estimation",
        "phase recognition",
        "stride segmentation",
        "gait segmentation",
    ]
    inc = sum(1 for k in include_kw if k in title_l)
    score += 8.0 * inc
    if inc:
        why.append(f"include_hits={inc}")

    if isinstance(year, int):
        if year >= 2025:
            score += 18
            why.append("recent>=2025")
        elif year >= 2023:
            score += 12
            why.append("recent>=2023")
        elif year >= 2021:
            score += 6
            why.append("recent>=2021")

    robustness_markers = ["turning", "curved", "terrain", "free-living", "real-world", "placement", "orientation", "pathological", "parkinson", "stroke"]
    rob = sum(1 for k in robustness_markers if k in title_l)
    if rob:
        score += 8.0 * rob
        why.append(f"robustness_markers={rob}")

    if "smartphone" in title_l or "pocket" in title_l or "waist" in title_l or "sacrum" in title_l:
        score += 6
        why.append("phone_or_trunk_placement")

    if pdf_url:
        score += 2
        why.append("has_pdf_url")

    priority = "low"
    if score >= 55:
        priority = "high"
    elif score >= 35:
        priority = "medium"

    return CuratedItem(score, priority, year, title, venue, doi_url, pdf_url, openalex_url, why)


def _dedupe(items: List[CuratedItem]) -> List[CuratedItem]:
    seen: set[str] = set()
    out: List[CuratedItem] = []
    for it in sorted(items, key=lambda x: x.score, reverse=True):
        key = (it.doi_url or it.title).lower().strip()
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _to_markdown(items: List[CuratedItem], *, top_n: int, min_score: float) -> str:
    picked = [i for i in sorted(items, key=lambda x: x.score, reverse=True) if i.score >= min_score][:top_n]

    lines: List[str] = []
    lines.append("# Curated shortlist (recent related work for gait event/phase IMU)")
    lines.append("")
    lines.append("This is a filtered shortlist for manual PDF download + local intake.")
    lines.append("")
    lines.append("## Download list (copy/paste DOI into browser)")
    for i, it in enumerate(picked, start=1):
        lines.append(f"{i}. {it.doi_url or it.openalex_url} — {it.title}")
    lines.append("")
    lines.append("## Shortlist table")
    lines.append("| Rank | Score | Year | Title | Venue | DOI | PDF | OpenAlex | Why |")
    lines.append("|---:|---:|---:|---|---|---|---|---|---|")
    for i, it in enumerate(picked, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(i),
                    f"{it.score:.1f}",
                    str(it.year or ""),
                    it.title.replace("|", "\\|"),
                    it.venue.replace("|", "\\|"),
                    it.doi_url or "",
                    it.pdf_url or "",
                    it.openalex_url,
                    ", ".join(it.why).replace("|", "\\|"),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("- I intentionally down-rank generic HAR/biometrics/localization and prioritize GED/GPD/segmentation + robustness (turning/free-living/placement/pathology).")
    lines.append("- If you want, I can generate a second list focused on **smartphone-only** placement, or a list focused on **label-free/unsupervised** methods only.")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--sleep", type=float, default=0.15)
    ap.add_argument("--title-only", action="store_true", help="Curate using title heuristics only (no OpenAlex fetch).")
    ap.add_argument("--min-score", type=float, default=25.0)
    args = ap.parse_args(argv)

    pool_path = Path(args.pool)
    rows = _parse_pool_markdown(pool_path)

    items: List[CuratedItem] = []
    if args.title_only:
        for row in rows:
            items.append(_score_row_title_only(row))
    else:
        for row in rows:
            wid = _extract_openalex_id(row.openalex_url)
            if not wid:
                continue
            url = OPENALEX_WORKS_API + urllib.parse.quote(wid)
            try:
                work = _http_get_json(url)
            except Exception:
                time.sleep(args.sleep)
                continue
            items.append(_score_work(row, work))
            time.sleep(args.sleep)

    items = [i for i in items if i.priority != "drop"]
    items = _dedupe(items)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_to_markdown(items, top_n=args.top, min_score=args.min_score), encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
