#!/usr/bin/env python3
"""
Generate a copy-paste resume-work prompt for Cursor / Codex / Claude.

Usage:
  python3 code/scripts/generate_handoff_prompt.py --target codex
  python3 code/scripts/generate_handoff_prompt.py --target claude --output /tmp/handoff.txt
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import subprocess
import sys
from typing import Dict


TARGET_CONFIG: Dict[str, Dict[str, str]] = {
    "codex": {
        "assistant_name": "Codex",
        "instruction_path": "cowork/state/ai-handoff-codex-instructions.md",
        "platform_guide_path": "CODEX.md",
    },
    "claude": {
        "assistant_name": "Claude",
        "instruction_path": "cowork/state/ai-handoff-claude-instructions.md",
        "platform_guide_path": "CLAUDE.md",
    },
    "cursor": {
        "assistant_name": "Cursor",
        "instruction_path": "cowork/state/ai-handoff-from-external-instructions.md",
    },
}


def run_git(args: list[str], repo_root: pathlib.Path) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def build_prompt(
    target: str,
    assistant_name: str,
    instruction_path: str,
    platform_guide_path: str,
    current_context_path: str,
    ai_handoff_path: str,
    git_branch: str,
    git_head: str,
    git_dirty: str,
) -> str:
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    read_files = [
        path
        for path in [instruction_path, platform_guide_path, current_context_path, ai_handoff_path]
        if path
    ]
    read_files_text = "\n".join(
        f"{idx}. {path}" for idx, path in enumerate(read_files, start=1)
    )
    return f"""這個 repo 是 THThesis。這是一個跨平台 resume-work prompt，請先用最小上下文接手，再開始工作。

[Session]
- 時間: {timestamp}
- Git branch: {git_branch}
- Git HEAD: {git_head}
- Working tree: {git_dirty}

[必讀檔案]
{read_files_text}

[規則]
- 你現在是研究助理，預設模式是研究架構 / 實驗 / 分析，不是論文正文代寫。
- `cowork/state/current-experiment-context.md` 是預設入口，`cowork/state/ai-handoff.md` 只用來 resume 上一輪工作。
- 不要主動讀 `cowork/notes/`、`papers/`、`archive/`。

[你第一個回覆必須只做四件事]
1. 明確說你已讀完必讀檔案。
2. 用 1 句話重述目前 phase / 問題。
3. 列出最多 2 個可直接執行的下一步。
4. 問我「要先做哪一個？」或建議一個起手步驟。
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate handoff prompt")
    parser.add_argument(
        "--target",
        required=True,
        choices=sorted(TARGET_CONFIG.keys()),
        help="Target assistant",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output file path",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    ai_handoff_rel = "cowork/state/ai-handoff.md"
    current_context_rel = "cowork/state/current-experiment-context.md"

    ai_handoff_path = repo_root / ai_handoff_rel
    if not ai_handoff_path.exists():
        print(f"ERROR: missing {ai_handoff_rel}", file=sys.stderr)
        return 1
    current_context_path = repo_root / current_context_rel
    if not current_context_path.exists():
        print(f"ERROR: missing {current_context_rel}", file=sys.stderr)
        return 1

    config = TARGET_CONFIG[args.target]
    instruction_rel = config["instruction_path"]
    platform_guide_rel = config.get("platform_guide_path", "")
    instruction_path = repo_root / instruction_rel
    if not instruction_path.exists():
        print(f"ERROR: missing {instruction_rel}", file=sys.stderr)
        return 1
    if platform_guide_rel:
        platform_guide_path = repo_root / platform_guide_rel
        if not platform_guide_path.exists():
            print(f"ERROR: missing {platform_guide_rel}", file=sys.stderr)
            return 1

    git_branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    git_head = run_git(["rev-parse", "--short", "HEAD"], repo_root)
    status = run_git(["status", "--short"], repo_root)
    git_dirty = "clean" if not status else f"dirty ({len(status.splitlines())} changed files)"

    prompt = build_prompt(
        target=args.target,
        assistant_name=config["assistant_name"],
        instruction_path=instruction_rel,
        platform_guide_path=platform_guide_rel,
        current_context_path=current_context_rel,
        ai_handoff_path=ai_handoff_rel,
        git_branch=git_branch,
        git_head=git_head,
        git_dirty=git_dirty,
    )

    if args.output:
        output_path = pathlib.Path(args.output).expanduser()
        output_path.write_text(prompt, encoding="utf-8")

    print(prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
