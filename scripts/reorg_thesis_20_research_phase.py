#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "Thesis" / "20_Research_Phase"

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class Move:
    src: Path
    dst: Path


KEEP_FILES = {"README.md"}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _target_subpath(name: str) -> Path | None:
    # Overview / navigation
    if name.startswith("00_") or name.startswith("01_") or name == "20_Research_Phase.md":
        return Path("00_Overview") / name

    # Problem / positioning
    if name in {"Research-Problem-and-Contribution.md", "Thesis-Figures-and-Tables-Plan.md"}:
        return Path("10_Problem") / name

    # Phase0/1
    if name.startswith("Phase0-") or name.startswith("Phase1-"):
        return Path("20_Phase0-1") / name

    # Phase2
    if name.startswith("Phase2A_"):
        return Path("30_Phase2") / "Phase2A" / name
    if name.startswith("Phase2A-"):
        return Path("30_Phase2") / "Phase2A" / name
    if name.startswith("Phase2B-") or name.startswith("Phase2B_"):
        return Path("30_Phase2") / "Phase2B" / name
    if name.startswith("Phase2C-") or name.startswith("Phase2C_"):
        return Path("30_Phase2") / "Phase2C" / name
    if name.startswith("Phase2D-") or name.startswith("Phase2D_"):
        return Path("30_Phase2") / "Phase2D" / name
    if name.startswith("Phase2-"):
        return Path("30_Phase2") / name

    # Phase3
    if name.startswith("Phase3-"):
        return Path("40_Phase3") / name

    # Related work
    if name.startswith("RelatedWork-") or name.startswith("Related-Work-") or name.startswith("Novelty-Check-") or name.startswith("Contribution-and-Novelty-"):
        return Path("50_RelatedWork") / name
    if name.startswith("Notes-"):
        # keep only one “Placement-Study.md” in main, archive duplicates
        if name.endswith("Placement-Study.md"):
            return Path("50_RelatedWork") / name
        return Path("90_Archive") / name

    # Phase4 empty placeholder → archive
    if name.startswith("Phase4-"):
        return Path("90_Archive") / name

    return None


def _planned_moves() -> List[Move]:
    if not ROOT.exists():
        raise FileNotFoundError(f"Missing: {ROOT}")

    moves: List[Move] = []
    for p in sorted(ROOT.iterdir()):
        if p.is_dir():
            continue
        if p.name in KEEP_FILES:
            continue
        rel = _target_subpath(p.name)
        if rel is None:
            continue
        dst = ROOT / rel
        moves.append(Move(src=p, dst=dst))
    return moves


def _write_map(path: Path, moves: List[Move]) -> None:
    data = [{"src": str(m.src), "dst": str(m.dst)} for m in moves]
    _ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _apply_moves(moves: List[Move]) -> None:
    for m in moves:
        _ensure_dir(m.dst.parent)
    for m in moves:
        if not m.src.exists():
            continue
        if m.dst.exists():
            raise FileExistsError(f"Destination exists: {m.dst}")
        shutil.move(str(m.src), str(m.dst))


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
            if p.is_file() and p.suffix.lower() in exts:
                yield p


def _replace_in_file(path: Path, rep: Dict[str, str]) -> bool:
    try:
        s = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return False
    orig = s
    for a, b in rep.items():
        s = s.replace(a, b)
    if s == orig:
        return False
    path.write_text(s, encoding="utf-8")
    return True


def _build_replacements(moves: List[Move]) -> Dict[str, str]:
    rep: Dict[str, str] = {}
    for m in moves:
        # absolute path
        rep[str(m.src)] = str(m.dst)
        # repo-relative path
        try:
            rep[str(m.src.relative_to(REPO_ROOT))] = str(m.dst.relative_to(REPO_ROOT))
        except Exception:
            pass
        # within Thesis/20_Research_Phase relative (for README links like `Phase2D-...md`)
        try:
            rep[m.src.name] = str(m.dst.relative_to(ROOT))
        except Exception:
            pass
    return rep


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reorganize Thesis/20_Research_Phase into readable subfolders.")
    p.add_argument("--apply", action="store_true", help="Actually move files. Default: dry-run.")
    p.add_argument("--update-links", action="store_true", help="Rewrite references in Thesis/ and results/ .")
    p.add_argument("--map-out", default="", help="Write move map JSON here (default: Thesis/20_Research_Phase/90_Archive/reorg_map_<tag>.json)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    moves = _planned_moves()
    tag = _now_tag()
    map_path = Path(args.map_out) if str(args.map_out).strip() else (ROOT / "90_Archive" / f"reorg_map_{tag}.json")
    _write_map(map_path, moves)

    print(f"[map] {map_path}")
    print(f"[planned] moves={len(moves)}")
    for m in moves:
        print(f"- {m.src.name} -> {m.dst.relative_to(ROOT)}")
    if not args.apply:
        print("[dry-run] no changes made. Use --apply to execute.")
        return

    _apply_moves(moves)

    if args.update_links:
        rep = _build_replacements(moves)
        touched = 0
        for p in _iter_text_files([REPO_ROOT / "Thesis", REPO_ROOT / "results"]):
            if _replace_in_file(p, rep):
                touched += 1
        print(f"[links] updated_files={touched}")

    print("[done]")


if __name__ == "__main__":
    main()

