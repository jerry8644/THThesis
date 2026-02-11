#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a dataset coverage report from results/*/*/datasets_used.csv artifacts.")
    p.add_argument(
        "--results-root",
        default=str(REPO_ROOT / "results"),
        help="Root directory to scan for datasets_used.csv (default: results/).",
    )
    p.add_argument(
        "--output",
        default=str(REPO_ROOT / "results" / "dataset_coverage_report.md"),
        help="Output markdown report path.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    results_root = Path(args.results_root).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    artifacts = sorted(results_root.glob("**/datasets_used.csv"))
    sections: List[str] = []
    sections.append("# Dataset coverage report")
    sections.append("")
    sections.append("This report lists which datasets each experiment actually processed.")
    sections.append("It is generated from `datasets_used.csv` artifacts emitted by scripts (fail-fast selection design).")
    sections.append("")
    sections.append(f"- results_root: `{results_root}`")
    sections.append(f"- artifacts_found: `{len(artifacts)}`")
    sections.append("")

    for art in artifacts:
        rel = art.parent.relative_to(REPO_ROOT)
        try:
            lines = art.read_text(encoding="utf-8").splitlines()
        except Exception:
            lines = []
        keys = [ln.strip() for ln in lines[1:] if ln.strip()] if lines else []

        sections.append(f"## `{rel}`")
        sections.append("")
        sections.append(f"- datasets: `{len(keys)}`")
        if keys:
            # show first few; keep the report compact
            preview = keys[:12]
            sections.append("- preview:")
            for k in preview:
                sections.append(f"  - `{k}`")
            if len(keys) > len(preview):
                sections.append(f"- (and {len(keys) - len(preview)} more)")
        sections.append("")

    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()

