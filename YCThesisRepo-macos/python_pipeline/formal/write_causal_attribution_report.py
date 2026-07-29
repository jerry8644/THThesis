"""Write tables, report, and artifact index from accepted causal results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from .causal_attribution import render_causal_attribution_report
except ImportError:
    from causal_attribution import render_causal_attribution_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/corpus_conditioned_causal_attribution"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_report_bundle(output_dir: Path) -> dict[str, Any]:
    summary_path = output_dir / "summary.json"
    cohort_path = output_dir / "cohort.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    report_path = output_dir / "REPORT.zh-TW.md"
    report_path.write_text(
        render_causal_attribution_report(summary, cohort),
        encoding="utf-8",
    )

    layer_rows = []
    token_rows = []
    for key, cell in sorted(summary["cells"].items()):
        model, corpus = key.split("|", 1)
        for layer, contribution in enumerate(
            cell["layer_contribution_mean"]
        ):
            position = (layer + 0.5) / len(
                cell["layer_contribution_mean"]
            )
            region = (
                "early"
                if position < 1 / 3
                else "middle"
                if position < 2 / 3
                else "late"
            )
            layer_rows.append(
                {
                    "model": model,
                    "corpus": corpus,
                    "layer": layer,
                    "region": region,
                    "mean_contribution": contribution,
                    "mean_order_disagreement": cell[
                        "layer_order_disagreement_mean"
                    ][layer],
                }
            )
        for token in cell["top_tokens_by_absolute_delta_nll"]:
            token_rows.append(
                {
                    "model": model,
                    "corpus": corpus,
                    **token,
                }
            )
    _write_csv(
        output_dir / "layer_contributions.csv",
        [
            "model",
            "corpus",
            "layer",
            "region",
            "mean_contribution",
            "mean_order_disagreement",
        ],
        layer_rows,
    )
    _write_csv(
        output_dir / "top_tokens.csv",
        [
            "model",
            "corpus",
            "sample_id",
            "sample_index",
            "token_position",
            "token_id",
            "token",
            "baseline_nll",
            "delta_nll",
            "top_layer",
            "top_layer_contribution",
        ],
        token_rows,
    )

    artifact_paths = [
        path
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "artifacts.json"
    ]
    artifacts = {
        "schema_version": "causal-attribution-artifacts-v1",
        "protocol_sha256": summary["protocol_sha256"],
        "run_identity_sha256": summary["run_identity_sha256"],
        "record_count": summary["record_count"],
        "files": {
            path.name: {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in artifact_paths
        },
        "validation": {
            "all_cells_match_population_direction": all(
                cell["cohort_direction"]
                == (
                    "positive"
                    if cell["population_anchor"][
                        "relative_perplexity_change"
                    ]
                    > 0
                    else "negative"
                    if cell["population_anchor"][
                        "relative_perplexity_change"
                    ]
                    < 0
                    else "zero"
                )
                for cell in summary["cells"].values()
            ),
            "maximum_attribution_residual": max(
                cell["maximum_completeness_residual"]
                for cell in summary["cells"].values()
            ),
            "maximum_source_delta_nll_mismatch": max(
                cell["maximum_source_delta_nll_mismatch"]
                for cell in summary["cells"].values()
            ),
        },
    }
    (output_dir / "artifacts.json").write_text(
        json.dumps(
            artifacts,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    artifacts = write_report_bundle(Path(args.output_dir).resolve())
    if not artifacts["validation"]["all_cells_match_population_direction"]:
        print(
            "[Report] retained cohort direction mismatch as a selection "
            "limitation"
        )
    if artifacts["validation"]["maximum_attribution_residual"] > 1e-6:
        raise ValueError("causal attribution residual exceeds tolerance")
    if (
        artifacts["validation"]["maximum_source_delta_nll_mismatch"]
        > 2e-6
    ):
        raise ValueError("source endpoint mismatch exceeds tolerance")
    print(
        f"[Report] wrote {len(artifacts['files'])} indexed artifacts to "
        f"{args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
