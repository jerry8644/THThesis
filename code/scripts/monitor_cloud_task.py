#!/usr/bin/env python3
"""
Poll `codex cloud status <task_id>` until terminal state and write a small log.

Designed for hands-off monitoring while the user does other work.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_status(task_id: str) -> str:
    proc = subprocess.run(
        ["codex", "cloud", "status", task_id],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        cwd=str(REPO_ROOT),
    )
    return proc.stdout.strip()


def _parse_state(output: str) -> Optional[str]:
    # Best-effort: look for bracketed state tokens printed by codex-cli.
    for token in ("READY", "ERROR", "RUNNING", "PENDING"):
        if f"[{token}]" in output:
            return token
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--out", default=None, help="Log path (default: results/cloud_watchdog/<task_id>.log)")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (REPO_ROOT / "results" / "cloud_watchdog" / f"{args.task_id}.log")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    last_state = None
    while True:
        out = _run_status(args.task_id)
        state = _parse_state(out) or "UNKNOWN"
        if state != last_state:
            out_path.write_text(out + "\n", encoding="utf-8")
            last_state = state
        if state in ("READY", "ERROR"):
            break
        time.sleep(float(args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

