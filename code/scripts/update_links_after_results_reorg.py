#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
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


def _load_maps(dir_path: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for p in sorted(dir_path.glob("results_reorg_map_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            src = str(row.get("src", "")).strip()
            dst = str(row.get("dst", "")).strip()
            if not src or not dst or src == dst:
                continue
            pairs.append((src, dst))
    return pairs


def _build_replacements(pairs: List[Tuple[str, str]]) -> Dict[str, str]:
    rep: Dict[str, str] = {}
    for src, dst in pairs:
        rep[src] = dst
        # Also update repo-relative references like "results/<name>".
        try:
            src_p = Path(src)
            dst_p = Path(dst)
            if RESULTS_ROOT in src_p.parents and RESULTS_ROOT in dst_p.parents:
                src_rel = src_p.relative_to(REPO_ROOT)
                dst_rel = dst_p.relative_to(REPO_ROOT)
                rep[str(src_rel)] = str(dst_rel)
        except Exception:
            pass
    return rep


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Update links after results/ folder reorg using saved map files.")
    p.add_argument("--maps-dir", default=str(RESULTS_ROOT / "tmp"), help="Directory containing results_reorg_map_*.json")
    p.add_argument("--roots", default="results,Thesis", help="Comma-separated repo-relative roots to rewrite (default: results,Thesis)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    maps_dir = Path(args.maps_dir).expanduser().resolve()
    pairs = _load_maps(maps_dir)
    rep = _build_replacements(pairs)
    print(f"[maps] {maps_dir} pairs={len(pairs)} unique={len(rep)}")

    roots: List[Path] = []
    for r in str(args.roots).split(","):
        r = r.strip()
        if not r:
            continue
        roots.append((REPO_ROOT / r).resolve())

    touched = 0
    for p in _iter_text_files(roots):
        if _replace_in_file(p, rep):
            touched += 1
    print(f"[done] updated_files={touched}")


if __name__ == "__main__":
    main()

