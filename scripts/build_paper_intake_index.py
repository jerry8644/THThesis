#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _find_doi(text: str) -> Optional[str]:
    def normalize(d: str) -> Optional[str]:
        dd = re.sub(r"\s+", "", d.strip())
        if not dd:
            return None
        if dd.lower().startswith("10.13039/"):
            return None
        # Common extraction artifact: IEEE DOIs concatenated with a word (no whitespace),
        # e.g. "...3643042motion" -> "...3643042".
        if dd.lower().startswith("10.1109/"):
            dd2 = re.sub(r"[a-z]+$", "", dd, flags=re.IGNORECASE)
            if dd2 and "10.1109/" in dd2:
                dd = dd2
        if len(dd) > 120:
            return None
        return dd

    m = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", text, flags=re.IGNORECASE)
    if m:
        return normalize(m.group(0))
    m2 = re.search(r"\b10\.(?:\d\s*){4,9}/(?:[-._;()/:A-Z0-9]\s*)+\b", text, flags=re.IGNORECASE)
    if not m2:
        return None
    return normalize(m2.group(0))


def _find_title(text: str) -> Optional[str]:
    bad_prefixes = (
        "#",
        "- ",
        "paper intake",
        "academic editor",
        "academic editors",
        "received:",
        "revised:",
        "accepted:",
        "published:",
        "citation:",
        "doi:",
        "digital object identifier",
        "copyright",
        "license",
        "open access",
        "available online",
        "preprint",
        "keywords:",
        "index terms",
        "abstract",
        "article",
    )

    candidates: List[str] = []
    for raw in text.splitlines():
        ln = raw.strip().replace("\x00", " ")
        if not ln:
            continue
        low = ln.lower()
        if any(low.startswith(p) for p in bad_prefixes):
            continue
        # Avoid mostly-numeric / metadata lines.
        if sum(ch.isdigit() for ch in ln) > max(6, len(ln) // 3):
            continue
        # Require something title-like (>=3 words, reasonable length).
        words = [w for w in re.split(r"\s+", ln) if w]
        if len(words) < 3:
            continue
        if len(ln) < 18:
            continue
        candidates.append(ln)

    if not candidates:
        return None

    def score(line: str) -> Tuple[int, int]:
        l = line.lower()
        s = 0
        if "gait" in l:
            s += 60
        if "walk" in l:
            s += 40
        if "event" in l:
            s += 25
        if "phase" in l:
            s += 25
        if "imu" in l or "inertial" in l:
            s += 10
        if "neural" in l or "cnn" in l or "lstm" in l or "transformer" in l:
            s += 5
        if "@" in line:
            s -= 50
        s -= sum(ch.isdigit() for ch in line) * 3
        # Second key: prefer shorter lines when scores equal.
        return (s, -len(line))

    head = candidates[:50]
    head.sort(key=score, reverse=True)
    return head[0]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intake-dir", default="results/paper_intake", help="Directory containing per-paper intake subfolders.")
    ap.add_argument("--out", default="results/related_work_paper_intake_index.md", help="Output markdown path.")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    intake_dir = (REPO_ROOT / args.intake_dir).resolve()
    out_path = (REPO_ROOT / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries: List[Tuple[int, Dict[str, str]]] = []

    for sub in sorted(intake_dir.iterdir()) if intake_dir.exists() else []:
        if not sub.is_dir():
            continue
        if not sub.name.isdigit():
            continue
        num = int(sub.name)
        summary = sub / "summary.md"
        source = sub / "source.txt"
        preview = sub / "preview.txt"

        summary_text = _read_text(summary)
        preview_text = _read_text(preview)
        doi = _find_doi(summary_text) or _find_doi(preview_text) or "NOT_FOUND"
        title = _find_title(preview_text) or _find_title(summary_text) or "TITLE_NOT_FOUND"

        src = _read_text(source).strip()
        pdf_path = Path(src) if src else (REPO_ROOT / "papers" / "manual" / f"{num}.pdf")

        entries.append(
            (
                num,
                {
                    "doi": doi,
                    "title": title,
                    "pdf": str(pdf_path),
                    "summary": str(summary),
                    "preview": str(preview),
                },
            )
        )

    md: List[str] = []
    md.append("# Paper Intake Index (local PDFs)")
    md.append("")
    md.append(f"- intake_dir: `{intake_dir}`")
    md.append(f"- generated: `{out_path}`")
    md.append("")
    md.append("Each item links to:")
    md.append("- the numbered PDF under `papers/manual/`")
    md.append("- the per-paper intake summary/preview under `results/paper_intake/`")
    md.append("")
    for num, e in sorted(entries, key=lambda x: x[0]):
        pdf = e["pdf"]
        doi = e["doi"]
        title = e["title"]
        summary = e["summary"]
        preview = e["preview"]
        md.append(f"- #{num:02d} `{doi}` — {title}")
        md.append(f"  - [pdf]({pdf})")
        md.append(f"  - [intake]({summary})")
        md.append(f"  - [preview]({preview})")
    md.append("")

    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
