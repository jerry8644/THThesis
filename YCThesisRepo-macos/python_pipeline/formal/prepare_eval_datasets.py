from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def normalize_text(text: object) -> str:
    return " ".join(str(text).strip().split())


def row_text(row: Dict[str, object]) -> str:
    for key in ("text", "sentence", "passage", "context"):
        if key in row:
            text = normalize_text(row[key])
            if text:
                return text
    return normalize_text(row)


def is_usable_prompt(text: str, min_chars: int) -> bool:
    if len(text) < min_chars:
        return False
    if text.startswith("=") and text.endswith("="):
        return False
    return True


def load_hf_dataset(dataset: str, name: str | None, split: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required. Install it in the conda env you use for experiments."
        ) from exc

    if name:
        return load_dataset(dataset, name, split=split)
    return load_dataset(dataset, split=split)


def collect_prompts(rows: Iterable[Dict[str, object]], max_samples: int, min_chars: int) -> List[str]:
    prompts: List[str] = []
    seen = set()
    for row in rows:
        text = row_text(row)
        if not is_usable_prompt(text, min_chars):
            continue
        if text in seen:
            continue
        seen.add(text)
        prompts.append(text)
        if len(prompts) >= max_samples:
            break
    return prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare local one-prompt-per-line evaluation text files.")
    parser.add_argument("--dataset", default="lambada", help="Hugging Face dataset id.")
    parser.add_argument("--dataset-name", default="plain_text", help="Optional Hugging Face dataset config name.")
    parser.add_argument("--split", default="validation", help="Dataset split.")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--output", default="data/eval_texts/lambada_1000.txt")
    parser.add_argument("--metadata-output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_name = None if str(args.dataset_name).lower() in {"", "none", "null"} else args.dataset_name
    rows = load_hf_dataset(args.dataset, dataset_name, args.split)
    prompts = collect_prompts(rows, args.max_samples, args.min_chars)

    if not prompts:
        raise RuntimeError("No usable prompts were collected.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(prompts) + "\n", encoding="utf-8")

    metadata = {
        "dataset": args.dataset,
        "dataset_name": dataset_name,
        "split": args.split,
        "max_samples": args.max_samples,
        "min_chars": args.min_chars,
        "prompt_count": len(prompts),
        "output": str(output_path),
    }
    metadata_path = Path(args.metadata_output) if args.metadata_output else output_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[Saved] {output_path}")
    print(f"[Saved] {metadata_path}")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
