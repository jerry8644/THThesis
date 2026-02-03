#!/usr/bin/env python3
"""
Fix broken absolute paths to /Users/jerry/Desktop/THThesis/results/... that were invalidated by results/ reorg.

This script is intentionally conservative:
- Only rewrites absolute paths under /Users/jerry/Desktop/THThesis/results/
- Only applies a rewrite when it can find a *unique* match in the current results/ tree
  and the reconstructed target path exists.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


ABS_RESULTS_PREFIX = "/Users/jerry/Desktop/THThesis/results/"


PATH_RE = re.compile(r"/Users/jerry/Desktop/THThesis/results/[^\s`)>\"\']+")


@dataclass(frozen=True)
class Replacement:
    old: str
    new: str
    reason: str


def _iter_md_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.md") if p.is_file())


def _find_unique_dir(results_root: Path, name: str) -> Path | None:
    matches = [p for p in results_root.rglob(name) if p.is_dir() and p.name == name]
    if len(matches) == 1:
        return matches[0]
    return None


def _find_unique_file(results_root: Path, filename: str) -> Path | None:
    matches = [p for p in results_root.rglob(filename) if p.is_file() and p.name == filename]
    if len(matches) == 1:
        return matches[0]
    return None


def _build_replacements(texts: dict[Path, str], results_root: Path) -> list[Replacement]:
    missing: set[str] = set()
    for s in texts.values():
        for m in PATH_RE.finditer(s):
            missing.add(m.group(0))

    replacements: list[Replacement] = []

    for old in sorted(missing):
        p = Path(old)
        if p.exists():
            continue
        try:
            rel = p.relative_to("/Users/jerry/Desktop/THThesis/results")
        except Exception:
            continue
        parts = rel.parts
        if not parts:
            continue

        top = parts[0]
        rest = Path(*parts[1:]) if len(parts) > 1 else Path()

        # Strategy 1: directory name match (move bucket), then reconstruct rest path.
        moved_dir = _find_unique_dir(results_root, top)
        if moved_dir is not None:
            candidate = moved_dir / rest
            if candidate.exists():
                replacements.append(
                    Replacement(
                        old=old,
                        new=str(candidate),
                        reason=f"unique_dir:{top}",
                    )
                )
                continue

        # Strategy 2: unique basename match anywhere under results/.
        basename = p.name
        moved_file = _find_unique_file(results_root, basename)
        if moved_file is not None:
            replacements.append(
                Replacement(
                    old=old,
                    new=str(moved_file),
                    reason=f"unique_file:{basename}",
                )
            )

    return replacements


def _apply_replacements(path: Path, s: str, reps: list[Replacement]) -> tuple[bool, str]:
    out = s
    changed = False
    for r in reps:
        if r.old in out:
            out = out.replace(r.old, r.new)
            changed = True
    if changed:
        path.write_text(out, encoding="utf-8")
    return changed, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes-root", type=Path, default=Path("Thesis/20_Research_Phase"))
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    args = ap.parse_args()

    notes_root = args.notes_root
    results_root = args.results_root
    if not notes_root.exists():
        raise SystemExit(f"notes root not found: {notes_root}")
    if not results_root.exists():
        raise SystemExit(f"results root not found: {results_root}")

    md_files = _iter_md_files(notes_root)
    texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in md_files}

    reps = _build_replacements(texts, results_root)
    print(f"[scan] candidate_replacements={len(reps)}")
    for r in reps[:30]:
        print(f"  - {r.reason}: {r.old} -> {r.new}")
    if len(reps) > 30:
        print(f"  ... ({len(reps) - 30} more)")

    touched = 0
    for p in md_files:
        changed, _ = _apply_replacements(p, texts[p], reps)
        if changed:
            touched += 1
    print(f"[apply] updated_files={touched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

