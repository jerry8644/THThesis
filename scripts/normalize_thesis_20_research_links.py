#!/usr/bin/env python3
"""
Normalize links/paths inside Thesis/20_Research_Phase to be stable and clickable.

Design goals:
- Avoid fragile relative paths from nested notes (user edits/readability first).
- Prefer absolute paths rooted at /Users/jerry/Desktop/THThesis for local navigation.
- Fix duplicated path segments introduced by earlier naive rewrites (e.g. .../40_Phase3/40_Phase3/...).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


REPO_ROOT_DEFAULT = Path("/Users/jerry/Desktop/THThesis")


SEGMENTS = [
    "00_Overview",
    "10_Problem",
    "20_Phase0-1",
    "30_Phase2",
    "40_Phase3",
    "50_RelatedWork",
    "90_Archive",
    "Phase2A",
    "Phase2B",
    "Phase2C",
    "Phase2D",
]


def _collapse_duplicate_segments(text: str) -> str:
    # Collapse duplicated folder names in both absolute and relative paths.
    for seg in SEGMENTS:
        text = text.replace(f"/{seg}/{seg}/", f"/{seg}/")
        text = text.replace(f"{seg}/{seg}/", f"{seg}/")

    # Collapse a common two-segment duplication seen in earlier rewrites:
    # .../30_Phase2/Phase2D/30_Phase2/Phase2D/... -> .../30_Phase2/Phase2D/...
    for phase2 in ["Phase2A", "Phase2B", "Phase2C", "Phase2D"]:
        text = text.replace(
            f"/30_Phase2/{phase2}/30_Phase2/{phase2}/",
            f"/30_Phase2/{phase2}/",
        )
        text = text.replace(
            f"30_Phase2/{phase2}/30_Phase2/{phase2}/",
            f"30_Phase2/{phase2}/",
        )
    return text


def _to_abs(repo_root: Path, dest: str) -> str:
    dest = dest.strip()
    if not dest:
        return dest

    # Leave external links untouched.
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", dest):
        return dest

    # Already absolute filesystem path.
    if dest.startswith("/"):
        return _collapse_duplicate_segments(dest)

    # Convert a few known project-relative prefixes to absolute paths.
    if dest.startswith("results/"):
        return str(repo_root / dest)
    if dest.startswith("Thesis/"):
        return str(repo_root / dest)

    # Inside Thesis/20_Research_Phase we often refer to sibling folders like 40_Phase3/...
    for seg in [
        "00_Overview/",
        "10_Problem/",
        "20_Phase0-1/",
        "30_Phase2/",
        "40_Phase3/",
        "50_RelatedWork/",
        "90_Archive/",
    ]:
        if dest.startswith(seg):
            return str(repo_root / "Thesis/20_Research_Phase" / dest)

    return dest


MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BACKTICK_RE = re.compile(r"`([^`]+)`")
CODE_FENCE_RE = re.compile(r"^\s*```")


def normalize_file(path: Path, repo_root: Path) -> tuple[bool, str]:
    original = path.read_text(encoding="utf-8")
    text = _collapse_duplicate_segments(original)

    out_lines: list[str] = []
    in_code_fence = False

    def repl_md(m: re.Match[str]) -> str:
        label = m.group(1)
        dest = m.group(2).strip()
        # Preserve simple titles after spaces: (path "title")
        title = ""
        if " " in dest and not dest.startswith("http"):
            # naive split: keep first token as URL, rest as title.
            first, rest = dest.split(" ", 1)
            dest = first
            title = " " + rest
        new_dest = _to_abs(repo_root, dest)
        new_dest = _collapse_duplicate_segments(new_dest)
        return f"[{label}]({new_dest}{title})"

    def repl_bt(m: re.Match[str]) -> str:
        inner = m.group(1)
        # Only rewrite if it looks like a path we care about.
        if re.match(
            r"^(results/|Thesis/|00_Overview/|10_Problem/|20_Phase0-1/|30_Phase2/|40_Phase3/|50_RelatedWork/|90_Archive/)",
            inner,
        ):
            new_inner = _to_abs(repo_root, inner)
            new_inner = _collapse_duplicate_segments(new_inner)
            return f"`{new_inner}`"
        # Also fix duplicated absolute paths inside backticks.
        if inner.startswith("/") and "/Thesis/20_Research_Phase/" in inner:
            new_inner = _collapse_duplicate_segments(inner)
            return f"`{new_inner}`"
        return m.group(0)

    for line in text.splitlines(keepends=True):
        if CODE_FENCE_RE.match(line):
            in_code_fence = not in_code_fence
            out_lines.append(line)
            continue

        if in_code_fence:
            out_lines.append(line)
            continue

        line2 = MD_LINK_RE.sub(repl_md, line)
        line2 = BACKTICK_RE.sub(repl_bt, line2)
        out_lines.append(line2)

    normalized = "".join(out_lines)
    changed = normalized != original
    if changed:
        path.write_text(normalized, encoding="utf-8")
    return changed, normalized


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT_DEFAULT,
        help="Repo root path for absolute link rewriting.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("Thesis/20_Research_Phase"),
        help="Folder to normalize.",
    )
    args = parser.parse_args()

    root = args.root
    if not root.exists():
        raise SystemExit(f"Root not found: {root}")

    changed_files: list[Path] = []
    for md in sorted(root.rglob("*.md")):
        changed, _ = normalize_file(md, args.repo_root)
        if changed:
            changed_files.append(md)

    print(f"[normalize] updated {len(changed_files)} file(s)")
    for p in changed_files[:50]:
        print(f"  - {p}")
    if len(changed_files) > 50:
        print(f"  ... ({len(changed_files) - 50} more)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
