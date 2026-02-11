#!/usr/bin/env python3
"""
Overnight helper to keep related-work artifacts consistent after manual downloads.

This does NOT scrape paywalled sites. It operates only on local artifacts:
- `papers/manual/<N>.pdf`
- shortlist markdown
- local intake outputs

Typical use:
  ./venv/bin/python scripts/related_work_overnight_runner.py --snippets
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
from pathlib import Path
from typing import List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: List[str], *, timeout_s: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
        cwd=str(REPO_ROOT),
    )


def _now_tag() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        return path.read_bytes()[:4] == b"%PDF"
    except Exception:
        return False


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _intake_needs_refresh(intake_dir: Path) -> bool:
    summary = intake_dir / "summary.md"
    if not summary.exists():
        return True
    txt = _read_text(summary)
    return "doi: `NOT_FOUND`" in txt


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shortlist", default="results/related_work_recent_curated_shortlist_title_only.md")
    ap.add_argument("--papers-dir", default="papers/manual")
    ap.add_argument("--drop-list", default="configs/related_work_drop_list.txt")
    ap.add_argument("--intake-dir", default="results/paper_intake")
    ap.add_argument("--max-pages", type=int, default=12, help="Pages to scan for DOI/preview during intake.")
    ap.add_argument("--snippets", action="store_true", help="Run deep snippet extraction on recent/priority PDFs.")
    ap.add_argument("--snippets-max-pages", type=int, default=24)
    ap.add_argument(
        "--snippets-nums",
        default="",
        help="Comma-separated shortlist numbers to run snippets for (empty => auto-pick recent ones).",
    )
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    shortlist = Path(args.shortlist)
    papers_dir = Path(os.path.expanduser(args.papers_dir))
    drop_list = Path(args.drop_list)
    intake_dir = Path(args.intake_dir)

    run_dir = REPO_ROOT / "results" / "related_work_overnight_runner" / _now_tag()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.md"

    lines: List[str] = []
    lines.append("# Related-work overnight runner")
    lines.append("")
    lines.append(f"- shortlist: `{(REPO_ROOT / shortlist).resolve()}`")
    lines.append(f"- papers_dir: `{(REPO_ROOT / papers_dir).resolve()}`")
    lines.append(f"- intake_dir: `{(REPO_ROOT / intake_dir).resolve()}`")
    lines.append(f"- drop_list: `{(REPO_ROOT / drop_list).resolve()}`")
    lines.append("")

    def log_step(title: str, proc: subprocess.CompletedProcess) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("```")
        lines.append(proc.stdout.strip())
        lines.append("```")
        lines.append("")

    # Step 1: audit numbering correctness.
    proc = _run(
        [
            str(REPO_ROOT / "venv" / "bin" / "python"),
            "scripts/audit_related_work_pdfs.py",
            "--shortlist",
            str(shortlist),
            "--papers-dir",
            str(papers_dir),
            "--drop-list",
            str(drop_list),
            "--out",
            "results/related_work_pdf_audit.md",
        ],
        timeout_s=900,
    )
    log_step("Audit numbered PDFs", proc)

    # Step 2: download status report.
    proc = _run(
        [
            str(REPO_ROOT / "venv" / "bin" / "python"),
            "scripts/report_related_work_download_status.py",
            "--shortlist",
            str(shortlist),
            "--papers-dir",
            str(papers_dir),
            "--drop-list",
            str(drop_list),
            "--out",
            "results/related_work_download_status.md",
        ],
        timeout_s=300,
    )
    log_step("Download status", proc)

    # Step 3: ensure intake exists (or DOI is not NOT_FOUND).
    refreshed = 0
    skipped = 0
    if papers_dir.exists():
        for pdf in sorted(papers_dir.glob("*.pdf"), key=lambda p: int(p.stem) if p.stem.isdigit() else 10**9):
            if not pdf.stem.isdigit():
                continue
            n = int(pdf.stem)
            if not _is_pdf(pdf):
                continue
            target_dir = REPO_ROOT / intake_dir / str(n)
            if not target_dir.exists() or _intake_needs_refresh(target_dir):
                proc = _run(
                    [
                        str(REPO_ROOT / "venv" / "bin" / "python"),
                        "scripts/paper_intake.py",
                        str(pdf),
                        "--out",
                        str(intake_dir),
                        "--max-pages",
                        str(int(args.max_pages)),
                    ],
                    timeout_s=600,
                )
                refreshed += 1
                log_step(f"Intake refresh #{n}", proc)
            else:
                skipped += 1

    lines.append("## Intake summary")
    lines.append("")
    lines.append(f"- refreshed: {refreshed}")
    lines.append(f"- skipped_existing_ok: {skipped}")
    lines.append("")

    # Step 4: rebuild intake index.
    proc = _run(
        [
            str(REPO_ROOT / "venv" / "bin" / "python"),
            "scripts/build_paper_intake_index.py",
            "--intake-dir",
            str(intake_dir),
            "--out",
            "results/related_work_paper_intake_index.md",
        ],
        timeout_s=300,
    )
    log_step("Rebuild intake index", proc)

    # Step 5 (optional): deep snippet extraction for quick reading.
    if args.snippets:
        if args.snippets_nums.strip():
            # When specific nums are requested, pass explicit PDFs (small list).
            nums: List[int] = []
            for t in args.snippets_nums.split(","):
                t = t.strip()
                if not t:
                    continue
                try:
                    nums.append(int(t))
                except Exception:
                    continue
            pdfs = []
            for n in nums:
                p = papers_dir / f"{n}.pdf"
                if _is_pdf(p):
                    pdfs.append(str(p))
            if not pdfs:
                pdfs = []
        else:
            # Default: scan the whole directory with exclusions (avoids long CLI args).
            pdfs = None

        if pdfs is None:
            proc = _run(
                [
                    str(REPO_ROOT / "venv" / "bin" / "python"),
                    "scripts/paper_deep_snippets.py",
                    "--pdf-dir",
                    str(papers_dir),
                    "--exclude-nums",
                    "10,25,27,43,57",
                    "--out",
                    "results/related_work_deep_snippets_full_clean",
                    "--max-pages",
                    str(int(args.snippets_max_pages)),
                ],
                timeout_s=5400,
            )
            log_step("Deep snippets (pdf-dir mode)", proc)
        elif pdfs:
            proc = _run(
                [
                    str(REPO_ROOT / "venv" / "bin" / "python"),
                    "scripts/paper_deep_snippets.py",
                    *pdfs,
                    "--out",
                    "results/related_work_deep_snippets_full_clean",
                    "--max-pages",
                    str(int(args.snippets_max_pages)),
                ],
                timeout_s=1800,
            )
            log_step("Deep snippets (selected PDFs)", proc)

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(log_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
