#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]


def _latest_run_dir(root: Path) -> Optional[Path]:
    if not root.exists():
        return None
    runs = [p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}", p.name)]
    if not runs:
        return None
    return sorted(runs, key=lambda p: p.name)[-1]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _paper_title(num: int) -> str:
    preview = REPO_ROOT / "results" / "paper_intake" / str(num) / "preview.txt"
    text = _read_text(preview)
    # Heuristic: first title-ish line containing "gait"/"walking"/"event"/"phase", else fallback.
    candidates: List[str] = []
    for raw in text.splitlines()[:80]:
        ln = raw.strip().replace("\x00", " ")
        if not ln:
            continue
        low = ln.lower()
        if low.startswith(("abstract", "keywords", "citation", "received", "revised", "accepted", "published", "doi")):
            continue
        if sum(ch.isdigit() for ch in ln) > max(6, len(ln) // 3):
            continue
        if len(ln) < 18:
            continue
        candidates.append(ln)
    for ln in candidates:
        low = ln.lower()
        if any(k in low for k in ("gait", "walk", "event", "phase", "stride", "step")):
            return ln
    return candidates[0] if candidates else "(title not found)"


def _paper_doi(num: int) -> str:
    summary = REPO_ROOT / "results" / "paper_intake" / str(num) / "summary.md"
    text = _read_text(summary)
    m = re.search(r"- doi: `([^`]+)`", text)
    if m:
        return m.group(1)
    return "NOT_FOUND"


@dataclass(frozen=True)
class PaperHit:
    num: int
    doi: str
    title: str


def _has_any(snips: Iterable[str], needles: Iterable[str]) -> bool:
    hay = " ".join(snips).lower()
    return any(n.lower() in hay for n in needles)


def main() -> int:
    ap = argparse.ArgumentParser(description="Triage related-work PDFs by keyword families (from deep snippet JSONs).")
    ap.add_argument(
        "--snippets-root",
        default="results/related_work_deep_snippets_full_clean",
        help="Root containing timestamped runs from scripts/paper_deep_snippets.py",
    )
    ap.add_argument("--run-dir", default="", help="Specific run dir (overrides latest).")
    ap.add_argument("--out", default="results/related_work_keyword_triage.md", help="Output markdown file.")
    args = ap.parse_args()

    root = (REPO_ROOT / args.snippets_root).resolve()
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (_latest_run_dir(root) or root)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    snippets_json = run_dir / "snippets.json"
    if not snippets_json.exists():
        raise FileNotFoundError(snippets_json)

    entries = _load_json(snippets_json)
    by_num: Dict[int, dict] = {}
    for e in entries:
        pdf = e.get("pdf", "")
        try:
            num = int(Path(pdf).stem)
        except Exception:
            continue
        by_num[num] = e

    groups: List[Tuple[str, List[str]]] = [
        ("Label Ground Truth: GRF / force plates", ["force plate", "forceplate", "grf", "ground reaction"]),
        ("Label Ground Truth: pressure / insole / FSR", ["insole", "pressure", "fsr", "force-sensing resistor"]),
        ("Reference: MoCap / Vicon / markers", ["motion capture", "mocap", "vicon", "marker"]),
        ("Hard conditions: terrain / turning / outdoors", ["terrain", "irregular", "outdoor", "turning"]),
        ("Phase / oscillator", ["phase", "oscillator", "afo", "adaptive frequency"]),
        ("Deep learning (supervised)", ["cnn", "lstm", "transformer"]),
        ("Self-supervised / unsupervised / free-living", ["self-supervised", "unsupervised", "free-living", "contrastive"]),
        ("Smartphone / trunk / waist", ["smartphone", "waist", "trunk", "pelvis"]),
    ]

    md: List[str] = []
    md.append("# Related Work Keyword Triage (from local PDFs)")
    md.append("")
    md.append(f"- snippets_run: `{run_dir}`")
    md.append(f"- papers_dir: `{REPO_ROOT / 'papers' / 'manual'}`")
    md.append("")
    md.append("Purpose: quickly find papers relevant to our Phase2D/Phase3 story (labels vs label-free, conditions, sensors).")
    md.append("")

    for title, needles in groups:
        hits: List[PaperHit] = []
        for num, e in sorted(by_num.items()):
            snips = (e.get("keyword_snippets") or []) + (e.get("number_snippets") or [])
            if _has_any(snips, needles):
                hits.append(PaperHit(num=num, doi=_paper_doi(num), title=_paper_title(num)))

        md.append(f"## {title}")
        if not hits:
            md.append("- (no hits)")
            md.append("")
            continue
        for h in hits:
            md.append(f"- #{h.num:02d} `{h.doi}` — {h.title}")
            md.append(f"  - [pdf]({REPO_ROOT}/papers/manual/{h.num}.pdf)")
        md.append("")

    out_path = (REPO_ROOT / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

