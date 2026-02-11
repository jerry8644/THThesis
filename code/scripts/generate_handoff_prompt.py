#!/usr/bin/env python3
"""
Generate a copy-paste handoff prompt for Cursor / Codex / Claude.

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


def extract_section(markdown: str, section_key: str) -> str:
    lines = markdown.splitlines()
    start = None
    end = None

    for i, line in enumerate(lines):
        if line.startswith("## ") and section_key in line:
            start = i + 1
            continue
        if start is not None and line.startswith("## "):
            end = i
            break

    if start is None:
        return "(section not found)"
    if end is None:
        end = len(lines)

    body = "\n".join(lines[start:end]).strip()
    if not body:
        return "(empty)"
    return body


def clip_lines(text: str, max_lines: int) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    clipped = lines[:max_lines]
    if len(lines) > max_lines:
        clipped.append("... (truncated)")
    return "\n".join(clipped) if clipped else "(empty)"


def build_prompt(
    target: str,
    assistant_name: str,
    platform_guide_path: str,
    instruction_path: str,
    contract_path: str,
    ai_handoff_path: str,
    current_focus: str,
    last_action: str,
    next_todo: str,
    git_branch: str,
    git_head: str,
    git_dirty: str,
) -> str:
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    read_files = [instruction_path, contract_path, ai_handoff_path]
    if platform_guide_path:
        read_files.insert(0, platform_guide_path)
    read_files_text = "\n".join(
        f"{idx}. {path}" for idx, path in enumerate(read_files, start=1)
    )
    return f"""這個 repo 是 THThesis。請你先完成接手握手，再開始工作。

[Session]
- 時間: {timestamp}
- Git branch: {git_branch}
- Git HEAD: {git_head}
- Working tree: {git_dirty}

[必讀檔案]
{read_files_text}

[硬性定位鎖]
- 你現在是研究助理，預設模式是「研究架構/實驗/分析討論」。
- 除非我明確說 Mode W，不要主動寫論文正文或做潤稿。
- 若你偏向寫作代筆，請立刻輸出：RESET-FOCUS: THThesis-Research-Mode，然後回到研究設計討論。

[你第一個回覆必須只做四件事]
1. 明確說你已讀完必讀檔案。
2. 用 3-6 句重述目前研究焦點（非論文文風）。
3. 列出 1-3 個可直接執行的下一步（研究/實驗/分析導向）。
4. 問我「要先做哪一個？」或建議一個起手步驟。

[目前狀態快照：{assistant_name} 必須以此為主]
Current focus:
{current_focus}

Last action:
{last_action}

Next todo:
{next_todo}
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
    contract_rel = "cowork/state/cross-agent-session-contract.md"

    ai_handoff_path = repo_root / ai_handoff_rel
    if not ai_handoff_path.exists():
        print(f"ERROR: missing {ai_handoff_rel}", file=sys.stderr)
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

    contract_path = repo_root / contract_rel
    if not contract_path.exists():
        print(f"ERROR: missing {contract_rel}", file=sys.stderr)
        return 1

    handoff_text = ai_handoff_path.read_text(encoding="utf-8")
    current_focus = clip_lines(extract_section(handoff_text, "Current focus"), 8)
    last_action = clip_lines(extract_section(handoff_text, "Last action"), 8)
    next_todo = clip_lines(extract_section(handoff_text, "Next todo"), 8)

    git_branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    git_head = run_git(["rev-parse", "--short", "HEAD"], repo_root)
    status = run_git(["status", "--short"], repo_root)
    git_dirty = "clean" if not status else f"dirty ({len(status.splitlines())} changed files)"

    prompt = build_prompt(
        target=args.target,
        assistant_name=config["assistant_name"],
        platform_guide_path=platform_guide_rel,
        instruction_path=instruction_rel,
        contract_path=contract_rel,
        ai_handoff_path=ai_handoff_rel,
        current_focus=current_focus,
        last_action=last_action,
        next_todo=next_todo,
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
