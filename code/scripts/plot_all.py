#!/usr/bin/env python3
"""Generate plots into results/ using existing plotting utilities in src/.

This is a lightweight wrapper so MCP can run a safe, whitelisted task.
"""
from pathlib import Path

from src.combine_plots import main as combine_main  # type: ignore


def main():
    Path("results").mkdir(exist_ok=True)
    combine_main()


if __name__ == "__main__":
    main()
