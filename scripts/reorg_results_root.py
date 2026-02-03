#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


KEEP_DIRS = {
    "assets",
    "cloud",
    "cloud_sandbox_repo",
    "dataset_cache",
    "inbox",
    "jobs",
    "logs",
    "night_run_20260201",
    "phase1",
    "phase2",
    "phase3",
    "related_work",
    "tmp",
}
KEEP_FILES = {
    ".gitkeep",
    "README.md",
    "README.txt",
    "Thesis Kanban.md",
    "monitor.jsonl",
    "last_run.json",
    "last_phase2d_bpzc_refine_run.txt",
    "cloud_task_thesis_contribution_exec.log",
}


@dataclass(frozen=True)
class Move:
    src: Path
    dst: Path


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _category_for_name(name: str, is_dir: bool) -> str | None:
    # tmp/smoke first
    if name.startswith("_tmp_") or name.startswith("_smoke_"):
        return "tmp"
    if name.startswith("night_run_"):
        return "tmp"

    # phase buckets
    if name.startswith("phase1"):
        return "phase1"
    if name.startswith("phase2"):
        return "phase2"
    if name.startswith("phase3"):
        return "phase3"
    if name.startswith("routeA_"):
        return "phase3/routeA"
    if name.startswith("phyphox_extract_"):
        return "dataset_cache/reports"

    # related work / web scraps
    if name.startswith("related_work_") or name.startswith("paper_"):
        return "related_work"
    if name.startswith(("ieee_", "mdpi_", "elsevier_", "sciencedirect_", "aip_", "springer_")):
        return "related_work"

    # cloud
    if name.startswith("cloud_"):
        return "cloud"

    # dataset cache created during earlier runs
    if name.startswith("iphone_walk_"):
        return "dataset_cache"

    # otherwise leave as-is (unknown)
    return None


def _planned_moves() -> List[Move]:
    if not RESULTS_ROOT.exists():
        raise FileNotFoundError(f"Missing results/: {RESULTS_ROOT}")

    moves: List[Move] = []
    for entry in sorted(RESULTS_ROOT.iterdir()):
        name = entry.name
        if entry.is_dir() and name in KEEP_DIRS:
            continue
        if entry.is_file() and name in KEEP_FILES:
            continue
        if name.startswith("."):
            continue

        cat = _category_for_name(name, entry.is_dir())
        if cat is None:
            continue
        # Do not move category root folders into themselves (e.g., results/phase2 -> results/phase2/phase2)
        if entry.is_dir() and name == cat:
            continue

        dst_dir = RESULTS_ROOT / cat
        dst = dst_dir / name
        if entry.resolve() == dst.resolve():
            continue
        # extra safety: never move a directory into its own subtree
        if entry.is_dir():
            try:
                if dst.resolve().is_relative_to(entry.resolve()):
                    continue
            except AttributeError:
                # Python <3.9 compat: best-effort string check
                if str(dst.resolve()).startswith(str(entry.resolve()) + os.sep):
                    continue
        moves.append(Move(src=entry, dst=dst))
    return moves


def _write_map(path: Path, moves: List[Move]) -> None:
    data = [
        {
            "src": str(m.src),
            "dst": str(m.dst),
            "is_dir": bool(m.src.is_dir()),
            "exists": bool(m.src.exists()),
        }
        for m in moves
    ]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _iter_text_files(roots: Iterable[Path]) -> Iterable[Path]:
    exts = {".md", ".json", ".txt"}
    for r in roots:
        if not r.exists():
            continue
        if r.is_file():
            if r.suffix.lower() in exts:
                yield r
            continue
        for p in r.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() in exts:
                yield p


def _replace_in_file(path: Path, replacements: Dict[str, str]) -> int:
    try:
        s = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return 0
    orig = s
    for a, b in replacements.items():
        s = s.replace(a, b)
    if s == orig:
        return 0
    path.write_text(s, encoding="utf-8")
    return 1


def _build_replacements(moves: List[Move]) -> Dict[str, str]:
    # Update absolute-path references only.
    rep: Dict[str, str] = {}
    for m in moves:
        rep[str(m.src)] = str(m.dst)
    return rep


def _apply_moves(moves: List[Move], *, do_symlink: bool) -> None:
    # create destination dirs
    for m in moves:
        _ensure_dir(m.dst.parent)

    # execute
    for m in moves:
        if not m.src.exists():
            continue
        if m.dst.exists():
            raise FileExistsError(f"Destination already exists: {m.dst}")
        shutil.move(str(m.src), str(m.dst))
        if do_symlink:
            # create a symlink at old location pointing to the new location
            m.src.symlink_to(m.dst)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reorganize results/ top-level entries into category subfolders.")
    p.add_argument("--apply", action="store_true", help="Actually move files/dirs. Default: dry-run.")
    p.add_argument(
        "--symlink-stubs",
        action="store_true",
        help="After moving, leave a symlink at the old path pointing to the new path (keeps old absolute links working).",
    )
    p.add_argument(
        "--update-links",
        action="store_true",
        help="Update absolute-path references in results/Thesis Kanban.md and Thesis/**/*.md/json/txt to new locations.",
    )
    p.add_argument(
        "--map-out",
        default="",
        help="Write move map JSON here. Default: results/tmp/results_reorg_map_<tag>.json",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    moves = _planned_moves()
    tag = _now_tag()
    map_path = Path(args.map_out) if str(args.map_out).strip() else (RESULTS_ROOT / "tmp" / f"results_reorg_map_{tag}.json")
    _ensure_dir(map_path.parent)
    _write_map(map_path, moves)

    print(f"[map] {map_path}")
    print(f"[planned] moves={len(moves)}")
    for m in moves[:30]:
        print(f"- {m.src.name} -> {m.dst.relative_to(RESULTS_ROOT)}")
    if len(moves) > 30:
        print(f"... ({len(moves)-30} more)")

    if not args.apply:
        print("[dry-run] no changes made. Use --apply to execute.")
        return

    _apply_moves(moves, do_symlink=bool(args.symlink_stubs))

    if args.update_links:
        rep = _build_replacements(moves)
        touched = 0
        for p in _iter_text_files([REPO_ROOT / "results", REPO_ROOT / "Thesis"]):
            touched += _replace_in_file(p, rep)
        print(f"[links] updated_files={touched}")

    print("[done]")


if __name__ == "__main__":
    main()
