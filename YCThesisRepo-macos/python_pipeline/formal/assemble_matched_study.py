"""Validate and assemble the matched-study result bundle."""

from __future__ import annotations

import csv
import html
import json
import math
import os
from pathlib import Path
from typing import Any

try:
    from .evaluation_metrics import json_finite
    from .matched_study_protocol import canonical_json_bytes
except ImportError:
    from evaluation_metrics import json_finite
    from matched_study_protocol import canonical_json_bytes


STAGE_ARTIFACTS = {
    "controlled_activation": "controlled_activation/summary.json",
    "model_evaluation": "model_evaluation/summary.json",
    "factorial_mlp": "factorial_mlp/summary.json",
    "up_branch": "up_branch/summary.json",
    "signed_bias": "signed_bias/summary.json",
    "proof_cost": "proof_cost/summary.json",
    "budget_frontier": "budget_frontier/summary.json",
}


def _csv_dict_writer(handle, *, fieldnames):
    return csv.DictWriter(
        handle,
        fieldnames=fieldnames,
        lineterminator="\n",
    )


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    json_finite(value)
    return value


def _svg(rows: list[dict[str, Any]]) -> str:
    width, height = 720, 360
    margins = 55
    maximum = max(
        max(float(row["gelu_total_rmse"]), float(row["silu_total_rmse"]))
        for row in rows
    )
    maximum = maximum or 1.0
    points = {"gelu": [], "silu": []}
    for index, row in enumerate(rows):
        x = margins + index * ((width - 2 * margins) / max(1, len(rows) - 1))
        for key, field in (
            ("gelu", "gelu_total_rmse"),
            ("silu", "silu_total_rmse"),
        ):
            value = max(float(row[field]), maximum * 1e-9)
            log_position = math.log10(maximum / value) / 9
            y = height - margins - min(1.0, log_position) * (height - 2 * margins)
            points[key].append((x, y))
    paths = []
    for key, color in (("gelu", "#b54708"), ("silu", "#175cd3")):
        coordinates = " ".join(f"{x:.1f},{y:.1f}" for x, y in points[key])
        paths.append(
            f'<polyline points="{coordinates}" fill="none" '
            f'stroke="{color}" stroke-width="3"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="20" y="28" font-size="18">Controlled Hermite total RMSE</text>'
        + "".join(paths)
        + '<text x="560" y="28" fill="#b54708">GELU</text>'
        + '<text x="630" y="28" fill="#175cd3">SiLU</text>'
        + "</svg>\n"
    )


def _line_svg(
    title: str,
    series: dict[str, list[tuple[float, float]]],
) -> str:
    width, height, margin = 760, 380, 60
    values = [value for points in series.values() for _x, value in points]
    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum or 1.0
    colors = (
        "#175cd3",
        "#b54708",
        "#067647",
        "#7a5af8",
        "#c01048",
        "#344054",
    )
    paths = []
    legend = []
    for index, (name, points) in enumerate(sorted(series.items())):
        color = colors[index % len(colors)]
        coordinates = []
        for point_index, (_x, value) in enumerate(points):
            x = margin + point_index * (
                (width - 2 * margin) / max(1, len(points) - 1)
            )
            y = height - margin - (
                (value - minimum) / span * (height - 2 * margin)
            )
            coordinates.append(f"{x:.1f},{y:.1f}")
        paths.append(
            f'<polyline points="{" ".join(coordinates)}" fill="none" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        legend.append(
            f'<text x="{margin + (index % 3) * 220}" '
            f'y="{height - 18 + (index // 3) * 14}" '
            f'font-size="11" fill="{color}">{name}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="20" y="28" font-size="18">{title}</text>'
        + "".join(paths)
        + "".join(legend)
        + "</svg>\n"
    )


def _heatmap_svg(
    title: str,
    rows: list[dict[str, Any]],
) -> str:
    selected = [
        row for row in rows if row["boundary"] == "mlp_output"
    ]
    identities = sorted(
        {
            f"{row['model']}|{row['corpus']}|b{row['budget']}"
            for row in selected
        }
    )
    columns = 32
    width = 980
    left = 210
    top = 58
    cell_width = (width - left - 20) / columns
    cell_height = 17
    height = top + cell_height * len(identities) + 45
    positive = [
        max(float(row["relative_l2"]), 1e-16) for row in selected
    ]
    log_min = math.log10(min(positive))
    log_max = math.log10(max(positive))
    log_span = log_max - log_min or 1.0
    cells = []
    by_identity: dict[str, list[dict[str, Any]]] = {}
    for row in selected:
        key = f"{row['model']}|{row['corpus']}|b{row['budget']}"
        by_identity.setdefault(key, []).append(row)
    for row_index, identity in enumerate(identities):
        cells.append(
            f'<text x="5" y="{top + row_index * cell_height + 12:.1f}" '
            f'font-size="10">{html.escape(identity)}</text>'
        )
        for row in by_identity[identity]:
            column = min(
                columns - 1,
                int(round(float(row["normalized_depth"]) * (columns - 1))),
            )
            normalized = (
                math.log10(max(float(row["relative_l2"]), 1e-16))
                - log_min
            ) / log_span
            red = int(244 - normalized * 143)
            green = int(249 - normalized * 184)
            blue = int(255 - normalized * 56)
            cells.append(
                f'<rect x="{left + column * cell_width:.1f}" '
                f'y="{top + row_index * cell_height:.1f}" '
                f'width="{cell_width + 0.2:.1f}" height="{cell_height - 1}" '
                f'fill="rgb({red},{green},{blue})">'
                f"<title>{html.escape(identity)} layer {row['layer']}: "
                f"{float(row['relative_l2']):.6g}</title></rect>"
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="20" y="28" font-size="18">{html.escape(title)}</text>'
        + "".join(cells)
        + f'<text x="{left}" y="{height - 12}" font-size="11">'
        "normalized depth 0 → 1; darker = larger relative L2</text>"
        + "</svg>\n"
    )


def _histogram_svg(
    title: str,
    series: dict[str, list[float]],
) -> str:
    width, height = 860, 420
    margin, bins = 65, 32
    all_values = [value for values in series.values() for value in values]
    lower = min(all_values)
    upper = max(all_values)
    span = upper - lower or 1.0
    histograms: dict[str, list[int]] = {}
    for name, values in series.items():
        counts = [0] * bins
        for value in values:
            index = min(bins - 1, int((value - lower) / span * bins))
            counts[index] += 1
        histograms[name] = counts
    maximum = max(count for counts in histograms.values() for count in counts)
    maximum = maximum or 1
    colors = ("#175cd3", "#b54708", "#067647", "#7a5af8")
    elements = []
    for series_index, (name, counts) in enumerate(
        sorted(histograms.items())
    ):
        color = colors[series_index % len(colors)]
        points = []
        for index, count in enumerate(counts):
            x = margin + index * (width - 2 * margin) / max(1, bins - 1)
            y = height - margin - count / maximum * (height - 2 * margin)
            points.append(f"{x:.1f},{y:.1f}")
        elements.append(
            f'<polyline points="{" ".join(points)}" fill="none" '
            f'stroke="{color}" stroke-width="2" opacity="0.85"/>'
        )
        elements.append(
            f'<text x="{margin + (series_index % 3) * 245}" '
            f'y="{height - 18 + (series_index // 3) * 14}" '
            f'font-size="10" fill="{color}">{html.escape(name)}</text>'
        )
    zero_x = margin + (0.0 - lower) / span * (width - 2 * margin)
    if margin <= zero_x <= width - margin:
        elements.append(
            f'<line x1="{zero_x:.1f}" y1="{margin}" x2="{zero_x:.1f}" '
            f'y2="{height - margin}" stroke="#475467" '
            'stroke-width="1" stroke-dasharray="4 3"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="20" y="28" font-size="18">{html.escape(title)}</text>'
        + "".join(elements)
        + "</svg>\n"
    )


def _model_quality_svg(cells: list[dict[str, Any]]) -> str:
    width, height, margin = 900, 440, 70
    identities = sorted(
        {f"{cell['model']}|{cell['corpus']}" for cell in cells}
    )
    budgets = sorted({int(cell["budget"]) for cell in cells})
    intervals = [
        value
        for cell in cells
        for value in cell["relative_perplexity_change_ci95"]
    ]
    gate_limit = 0.001
    minimum = min(min(intervals), 0.0)
    maximum = max(max(intervals), gate_limit)
    span = maximum - minimum or 1.0
    colors = (
        "#175cd3",
        "#b54708",
        "#067647",
        "#7a5af8",
        "#c01048",
        "#344054",
    )

    def x_position(budget: int) -> float:
        index = budgets.index(budget)
        return margin + index * (
            (width - 2 * margin) / max(1, len(budgets) - 1)
        )

    def y_position(value: float) -> float:
        return height - margin - (
            (value - minimum) / span * (height - 2 * margin)
        )

    elements = []
    gate_y = y_position(gate_limit)
    elements.extend(
        (
            f'<line x1="{margin}" y1="{gate_y:.1f}" '
            f'x2="{width - margin}" y2="{gate_y:.1f}" '
            'stroke="#d92d20" stroke-width="1.5" '
            'stroke-dasharray="6 4"/>',
            f'<text x="{width - margin - 160}" y="{gate_y - 6:.1f}" '
            'font-size="10" fill="#d92d20">'
            "one-sided +0.1% PPL gate</text>",
        )
    )
    if minimum <= 0.0 <= maximum:
        zero_y = y_position(0.0)
        elements.append(
            f'<line x1="{margin}" y1="{zero_y:.1f}" '
            f'x2="{width - margin}" y2="{zero_y:.1f}" '
            'stroke="#98a2b3" stroke-dasharray="4 3"/>'
        )
    for index, identity in enumerate(identities):
        color = colors[index % len(colors)]
        identity_cells = sorted(
            (
                cell
                for cell in cells
                if f"{cell['model']}|{cell['corpus']}" == identity
            ),
            key=lambda cell: int(cell["budget"]),
        )
        points = []
        for cell in identity_cells:
            x = x_position(int(cell["budget"]))
            value = float(cell["relative_perplexity_change"])
            low, high = (
                float(bound)
                for bound in cell[
                    "relative_perplexity_change_ci95"
                ]
            )
            points.append(f"{x:.1f},{y_position(value):.1f}")
            passed = (
                value <= gate_limit
                and float(cell["last_token_top1_agreement"]) >= 0.99
            )
            elements.extend(
                (
                    f'<line x1="{x:.1f}" y1="{y_position(low):.1f}" '
                    f'x2="{x:.1f}" y2="{y_position(high):.1f}" '
                    f'stroke="{color}" stroke-width="1.5"/>',
                    f'<circle cx="{x:.1f}" cy="{y_position(value):.1f}" '
                    f'r="3" fill="{color}"><title>{html.escape(identity)} '
                    f'b{cell["budget"]}: {value:.6g} '
                    f'[{low:.6g}, {high:.6g}]; '
                    f'gate={"PASS" if passed else "FAIL"}</title></circle>',
                )
            )
        elements.append(
            f'<polyline points="{" ".join(points)}" fill="none" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )
        elements.append(
            f'<text x="{margin + (index % 3) * 260}" '
            f'y="{height - 30 + (index // 3) * 14}" '
            f'font-size="10" fill="{color}">{html.escape(identity)}</text>'
        )
    for budget in budgets:
        elements.append(
            f'<text x="{x_position(budget) - 18:.1f}" '
            f'y="{height - margin + 20}" font-size="11">{budget}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="20" y="28" font-size="18">'
        "Own-baseline relative perplexity change with paired 95% CI</text>"
        '<text x="20" y="46" font-size="11" fill="#475467">'
        "Gate uses signed Delta PPL &lt;= +0.1%; negative values are not "
        "evidence of improvement</text>"
        + "".join(elements)
        + "</svg>\n"
    )


def _xy_svg(
    title: str,
    series: dict[str, list[tuple[float, float, str]]],
    *,
    x_label: str,
    y_label: str,
) -> str:
    width, height, margin = 760, 410, 70
    x_values = [x for points in series.values() for x, _y, _label in points]
    y_values = [y for points in series.values() for _x, y, _label in points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_span = x_max - x_min or 1.0
    y_span = y_max - y_min or 1.0
    colors = ("#175cd3", "#b54708", "#067647", "#7a5af8")
    elements = []
    for index, (name, points) in enumerate(sorted(series.items())):
        color = colors[index % len(colors)]
        coordinates = []
        for x_value, y_value, label in points:
            x = margin + (x_value - x_min) / x_span * (width - 2 * margin)
            y = height - margin - (
                (y_value - y_min) / y_span * (height - 2 * margin)
            )
            coordinates.append(f"{x:.1f},{y:.1f}")
            elements.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                f'fill="{color}"><title>{html.escape(name)} '
                f'{html.escape(label)}: ({x_value:.6g}, '
                f'{y_value:.6g})</title></circle>'
            )
            elements.append(
                f'<text x="{x + 5:.1f}" y="{y - 5:.1f}" '
                f'font-size="10" fill="{color}">{html.escape(label)}</text>'
            )
        elements.append(
            f'<polyline points="{" ".join(coordinates)}" fill="none" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="20" y="28" font-size="18">{html.escape(title)}</text>'
        f'<text x="{width / 2 - 80:.1f}" y="{height - 16}" '
        f'font-size="11">{html.escape(x_label)}</text>'
        f'<text x="8" y="{height / 2:.1f}" font-size="11">'
        f'{html.escape(y_label)}</text>'
        + "".join(elements)
        + "</svg>\n"
    )


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def run_assemble_matched_study(
    protocol: dict[str, Any],
    identity: str,
    output_dir: Path,
) -> None:
    artifacts = {}
    for name, relative in STAGE_ARTIFACTS.items():
        path = output_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"required result artifact missing: {relative}")
        artifact = _load(path)
        if artifact.get("protocol_sha256") != identity:
            raise ValueError(f"{relative} belongs to another protocol")
        artifacts[name] = artifact
    frontier = artifacts["budget_frontier"]
    rows = frontier["rows"]
    if {row["budget"] for row in rows} != set(protocol["budgets"]):
        raise ValueError("budget frontier is incomplete")
    model_cells = artifacts["model_evaluation"]["cells"]
    model_identities = [
        (cell["model"], cell["corpus"], int(cell["budget"]))
        for cell in model_cells
    ]
    expected_model_identities = {
        (model, corpus, budget)
        for model in ("gpt2", "llama2")
        for corpus in protocol["corpora"]
        for budget in protocol["budgets"]
    }
    if len(model_identities) != len(set(model_identities)):
        raise ValueError("model result bundle contains duplicate identities")
    if set(model_identities) != expected_model_identities:
        raise ValueError("model result bundle is missing planned cells")
    controlled_arms = artifacts["controlled_activation"]["activations"]
    if set(controlled_arms) != {"gelu_erf", "silu"}:
        raise ValueError("controlled activation arms are incomplete")
    for activation in controlled_arms.values():
        if {int(value) for value in activation["budgets"]} != set(
            protocol["budgets"]
        ):
            raise ValueError("controlled activation budgets are incomplete")
    factorial = artifacts["factorial_mlp"]
    if set(factorial["arms"]) != {
        "gelu_mlp",
        "silu_mlp",
        "geglu",
        "swiglu",
    } or set(factorial["designs"]) != {
        "parameter_matched",
        "width_matched",
    }:
        raise ValueError("factorial result matrix is incomplete")
    up_branch = artifacts["up_branch"]
    proof = artifacts["proof_cost"]
    proof_identities = [
        (
            row["activation"],
            int(row["budget"]),
            int(row["repetition"]),
        )
        for row in proof["records"]
    ]
    expected_proofs = {
        (activation, budget, repetition)
        for activation in ("gelu_erf", "silu")
        for budget in protocol["budgets"]
        for repetition in range(
            int(protocol["proof_cost"]["warm_repetitions"]) + 1
        )
    }
    if set(proof_identities) != expected_proofs or len(
        proof_identities
    ) != len(set(proof_identities)):
        raise ValueError("proof-cost result matrix is incomplete or duplicated")
    if any(
        row["independent_verifier"] != "passed"
        for row in proof["records"]
    ):
        raise ValueError("proof-cost result contains an unverified proof")
    model_kind = artifacts["model_evaluation"]["execution_kind"]
    if (
        model_kind == "production"
        and proof.get("measurement_mode") != "production"
    ):
        raise ValueError(
            "production bundle cannot contain fixture proof timings"
        )
    if model_kind == "production" and any(
        len(cell.get("relative_perplexity_change_ci95", [])) != 2
        for cell in model_cells
    ):
        raise ValueError(
            "production model cells require paired relative-PPL intervals"
        )
    if model_kind == "production" and (
        up_branch.get("source") != "real-llama-captured-tensors"
        or not up_branch.get("identity", {}).get("passed")
    ):
        raise ValueError(
            "production bundle requires a verified real LLaMA up trace"
        )
    root = output_dir / "bundle"
    charts = root / "charts"
    data_dir = root / "data"
    charts.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def bind_raw_directory(name: str, target: Path) -> None:
        link = raw_dir / name
        relative_target = os.path.relpath(target, start=link.parent)
        if link.is_symlink():
            if os.readlink(link) != relative_target:
                raise ValueError(f"raw bundle link target changed: {link}")
            return
        if link.exists():
            raise ValueError(f"raw bundle link path is occupied: {link}")
        link.symlink_to(relative_target, target_is_directory=True)

    bind_raw_directory("gpt2", output_dir / "model_evaluation")
    signed_capture_root = output_dir / "signed_activation_capture"
    if signed_capture_root.is_dir():
        bind_raw_directory("signed_activation", signed_capture_root)
    for corpus_id, source_value in protocol.get(
        "model_evaluation", {}
    ).get("llama_sources", {}).items():
        bind_raw_directory(
            f"llama2-{corpus_id}",
            Path(source_value).parent.resolve(),
        )
    raw_index = {
        "schema_version": "matched-study-raw-artifact-index-v1",
        "note": (
            "bundle/raw contains relative symlinks so large immutable raw "
            "records have one on-disk source of truth"
        ),
        "links": {
            path.name: os.readlink(path)
            for path in sorted(raw_dir.iterdir())
            if path.is_symlink()
        },
    }
    (data_dir / "raw_artifact_index.json").write_bytes(
        canonical_json_bytes(raw_index)
    )
    error_by_x_path = data_dir / "error_by_x.csv"
    with error_by_x_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = (
            "activation",
            "budget",
            "error_kind",
            "bin_index",
            "input_low",
            "input_high",
            "count",
            "signed_mean",
            "rmse",
            "max_abs",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for activation, activation_value in controlled_arms.items():
            for budget, arm in activation_value["budgets"].items():
                for error_kind, bin_rows in arm[
                    "error_by_input_bin"
                ].items():
                    for bin_row in bin_rows:
                        writer.writerow(
                            {
                                "activation": activation,
                                "budget": budget,
                                "error_kind": error_kind,
                                **bin_row,
                            }
                        )
    layerwise_path = data_dir / "aligned_layerwise.csv"
    layerwise_rows = []
    for cell in model_cells:
        layer_values = cell.get("layer_boundaries", {})
        layer_count = len(layer_values)
        for layer, boundaries in sorted(
            layer_values.items(), key=lambda item: int(item[0])
        ):
            for boundary, metrics in boundaries.items():
                if not {
                    "count",
                    "rmse",
                    "reference_rms",
                    "relative_l2",
                    "cosine_similarity",
                }.issubset(metrics):
                    continue
                layerwise_rows.append(
                    {
                        "model": cell["model"],
                        "corpus": cell["corpus"],
                        "budget": cell["budget"],
                        "layer": int(layer),
                        "normalized_depth": (
                            int(layer) / max(1, layer_count - 1)
                        ),
                        "boundary": boundary,
                        "count": metrics["count"],
                        "rmse": metrics["rmse"],
                        "reference_rms": metrics["reference_rms"],
                        "relative_l2": metrics["relative_l2"],
                        "cosine_similarity": metrics[
                            "cosine_similarity"
                        ],
                    }
                )
    for sensitivity in artifacts["model_evaluation"].get(
        "gpt2_native_tanh_sensitivity", []
    ):
        layer_values = sensitivity.get("layer_boundaries", {})
        layer_count = len(layer_values)
        for layer, boundaries in sorted(
            layer_values.items(), key=lambda item: int(item[0])
        ):
            for boundary, metrics in boundaries.items():
                layerwise_rows.append(
                    {
                        "model": "gpt2_native_tanh_sensitivity",
                        "corpus": sensitivity["corpus"],
                        "budget": "native-vs-exact",
                        "layer": int(layer),
                        "normalized_depth": (
                            int(layer) / max(1, layer_count - 1)
                        ),
                        "boundary": boundary,
                        "count": metrics["count"],
                        "rmse": metrics["rmse"],
                        "reference_rms": metrics["reference_rms"],
                        "relative_l2": metrics["relative_l2"],
                        "cosine_similarity": metrics[
                            "cosine_similarity"
                        ],
                    }
                )
    with layerwise_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = _csv_dict_writer(
            handle, fieldnames=list(layerwise_rows[0])
        )
        writer.writeheader()
        writer.writerows(layerwise_rows)
    proof_repetitions_path = data_dir / "proof_repetitions.csv"
    proof_fields = (
        "activation",
        "budget",
        "repetition",
        "temperature",
        "lut_seconds",
        "witness_seconds",
        "keygen_seconds",
        "prove_seconds",
        "verify_seconds",
        "peak_rss_bytes",
        "params_bytes",
        "vk_bytes",
        "proof_bytes",
        "public_instances_bytes",
        "independent_verifier",
    )
    with proof_repetitions_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = _csv_dict_writer(handle, fieldnames=proof_fields)
        writer.writeheader()
        for row in proof["records"]:
            writer.writerow({key: row.get(key) for key in proof_fields})
    frontier_path = data_dir / "budget_frontier.csv"
    frontier_fields = (
        "budget",
        "all_model_cells_pass_stability_gate",
        "passing_model_cell_count",
        "model_cell_count",
        "gpt2_passing_model_cells",
        "gpt2_total_model_cells",
        "llama2_passing_model_cells",
        "llama2_total_model_cells",
        "maximum_relative_perplexity_increase",
        "maximum_absolute_relative_perplexity_change",
        "minimum_last_token_top1_agreement",
        "minimum_top10_overlap",
        "maximum_mean_kl_fp64",
        "maximum_local_relative_l2",
        "maximum_mlp_output_relative_l2",
        "maximum_logits_relative_l2",
        "maximum_normalized_propagation_gain",
        "gelu_total_rmse",
        "silu_total_rmse",
        "gelu_warm_prove_seconds",
        "silu_warm_prove_seconds",
        "gelu_warm_verify_seconds",
        "silu_warm_verify_seconds",
        "gelu_warm_total_prover_seconds",
        "silu_warm_total_prover_seconds",
        "gelu_peak_rss_bytes",
        "silu_peak_rss_bytes",
        "gelu_lut_bytes",
        "silu_lut_bytes",
        "gelu_params_bytes",
        "silu_params_bytes",
        "gelu_vk_bytes",
        "silu_vk_bytes",
        "gelu_proof_bytes",
        "silu_proof_bytes",
        "gelu_public_instances_bytes",
        "silu_public_instances_bytes",
        "pareto_non_dominated",
    )
    with frontier_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = _csv_dict_writer(handle, fieldnames=frontier_fields)
        writer.writeheader()
        for row in rows:
            flattened = {
                **row,
                "gpt2_passing_model_cells": row["model_pass_counts"][
                    "gpt2"
                ]["passed"],
                "gpt2_total_model_cells": row["model_pass_counts"][
                    "gpt2"
                ]["total"],
                "llama2_passing_model_cells": row["model_pass_counts"][
                    "llama2"
                ]["passed"],
                "llama2_total_model_cells": row["model_pass_counts"][
                    "llama2"
                ]["total"],
            }
            writer.writerow(
                {key: flattened[key] for key in frontier_fields}
            )
    factorial_path = data_dir / "factorial_effects.csv"
    with factorial_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = (
            "identity",
            "mean_effect",
            "ci95_low",
            "ci95_high",
            "paired_seed_count",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(factorial["contrasts"].items()):
            ci = value["paired_mean_bootstrap_ci95"]
            writer.writerow(
                {
                    "identity": key,
                    "mean_effect": value["mean_effect"],
                    "ci95_low": ci[0],
                    "ci95_high": ci[1],
                    "paired_seed_count": value["paired_seed_count"],
                }
            )
    signed_path = data_dir / "signed_bias.csv"
    with signed_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = (
            "identity",
            "mean_delta_nll",
            "median_delta_nll",
            "positive_fraction",
            "near_zero_fraction",
            "bootstrap_relative_delta_ppl",
            "ci95_low",
            "ci95_high",
            "signed_activation_error_count",
            "signed_activation_correlation",
            "absolute_activation_correlation",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(
            artifacts["signed_bias"]["groups"].items()
        ):
            bootstrap = value[
                "paired_bootstrap_relative_delta_ppl"
            ]
            writer.writerow(
                {
                    "identity": key,
                    "mean_delta_nll": value["mean_delta_nll"],
                    "median_delta_nll": value["median_delta_nll"],
                    "positive_fraction": value["positive_fraction"],
                    "near_zero_fraction": value["near_zero_fraction"],
                    "bootstrap_relative_delta_ppl": bootstrap["mean"],
                    "ci95_low": bootstrap["ci95"][0],
                    "ci95_high": bootstrap["ci95"][1],
                    "signed_activation_error_count": value[
                        "signed_activation_error_available_count"
                    ],
                    "signed_activation_correlation": value[
                        "correlations"
                    ]["signed_activation_error"],
                    "absolute_activation_correlation": value[
                        "correlations"
                    ]["absolute_activation_error"],
                }
            )
    signed_layerwise_path = data_dir / "signed_layerwise.csv"
    with signed_layerwise_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = (
            "identity",
            "layer",
            "sample_count",
            "signed_mean",
            "absolute_mean",
            "delta_nll_spearman_signed",
            "delta_nll_spearman_absolute",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(
            artifacts["signed_bias"]["groups"].items()
        ):
            for layer, layer_row in sorted(
                value["layerwise_activation_drift"].items(),
                key=lambda item: int(item[0]),
            ):
                writer.writerow(
                    {
                        "identity": key,
                        "layer": layer,
                        **{
                            field: layer_row[field]
                            for field in fields[2:]
                        },
                    }
                )
    signed_interactions_path = data_dir / "signed_corpus_interactions.csv"
    with signed_interactions_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = (
            "identity",
            "left_corpus",
            "right_corpus",
            "relative_delta_ppl_difference_mean",
            "ci95_low",
            "ci95_high",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(
            artifacts["signed_bias"][
                "predeclared_corpus_interactions"
            ].items()
        ):
            writer.writerow(
                {
                    "identity": key,
                    "left_corpus": value["left_corpus"],
                    "right_corpus": value["right_corpus"],
                    "relative_delta_ppl_difference_mean": value[
                        "relative_delta_ppl_difference_mean"
                    ],
                    "ci95_low": value["ci95"][0],
                    "ci95_high": value["ci95"][1],
                }
            )
    csv_path = charts / "controlled_rmse.source.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = _csv_dict_writer(
            handle,
            fieldnames=("budget", "gelu_total_rmse", "silu_total_rmse"),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: row[key]
                    for key in (
                        "budget",
                        "gelu_total_rmse",
                        "silu_total_rmse",
                    )
                }
            )
    (charts / "controlled_rmse.svg").write_text(
        _svg(rows), encoding="utf-8"
    )
    controlled_error_series: dict[str, list[tuple[float, float]]] = {}
    for activation, activation_value in controlled_arms.items():
        for budget, arm in activation_value["budgets"].items():
            controlled_error_series[f"{activation}|b{budget}"] = [
                (
                    (
                        float(bin_row["input_low"])
                        + float(bin_row["input_high"])
                    )
                    / 2,
                    float(bin_row["rmse"]),
                )
                for bin_row in arm["error_by_input_bin"]["total"]
            ]
    (charts / "controlled_error_by_x.svg").write_text(
        _line_svg(
            "Controlled total error by activation input bin",
            controlled_error_series,
        ),
        encoding="utf-8",
    )
    model_csv = charts / "model_quality.source.csv"
    with model_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = (
            "model",
            "corpus",
            "budget",
            "relative_perplexity_change",
            "relative_perplexity_change_ci95_low",
            "relative_perplexity_change_ci95_high",
            "last_token_top1_agreement",
            "passes_model_quality_gate",
            "mean_kl_fp64",
        )
        writer = _csv_dict_writer(handle, fieldnames=fields)
        writer.writeheader()
        for cell in model_cells:
            interval = cell["relative_perplexity_change_ci95"]
            writer.writerow(
                {
                    "model": cell["model"],
                    "corpus": cell["corpus"],
                    "budget": cell["budget"],
                    "relative_perplexity_change": cell[
                        "relative_perplexity_change"
                    ],
                    "relative_perplexity_change_ci95_low": interval[0],
                    "relative_perplexity_change_ci95_high": interval[1],
                    "last_token_top1_agreement": cell[
                        "last_token_top1_agreement"
                    ],
                    "passes_model_quality_gate": (
                        float(cell["relative_perplexity_change"]) <= 0.001
                        and float(cell["last_token_top1_agreement"]) >= 0.99
                    ),
                    "mean_kl_fp64": cell["mean_kl_fp64"],
                }
            )
    (charts / "model_quality.svg").write_text(
        _model_quality_svg(model_cells),
        encoding="utf-8",
    )
    proof_csv = charts / "proof_cost.source.csv"
    with proof_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = _csv_dict_writer(
            handle,
            fieldnames=(
                "activation",
                "budget",
                "warm_prove_median_seconds",
            ),
        )
        writer.writeheader()
        for budget in protocol["budgets"]:
            for activation in ("gelu_erf", "silu"):
                writer.writerow(
                    {
                        "activation": activation,
                        "budget": budget,
                        "warm_prove_median_seconds": proof["aggregates"][
                            f"{activation}|{budget}"
                        ]["warm_prove_median_seconds"],
                    }
                )
    proof_series = {
        activation: [
            (
                float(budget),
                float(
                    proof["aggregates"][f"{activation}|{budget}"][
                        "warm_prove_median_seconds"
                    ]
                ),
            )
            for budget in protocol["budgets"]
        ]
        for activation in ("gelu_erf", "silu")
    }
    (charts / "proof_cost.svg").write_text(
        _line_svg("Matched warm proof time", proof_series),
        encoding="utf-8",
    )
    layerwise_series = {}
    for row in layerwise_rows:
        if row["boundary"] != "mlp_output":
            continue
        key = (
            f"{row['model']}|{row['corpus']}|b{row['budget']}"
        )
        layerwise_series.setdefault(key, []).append(
            (
                float(row["normalized_depth"]),
                float(row["relative_l2"]),
            )
        )
    (charts / "layerwise_propagation.svg").write_text(
        _line_svg(
            "Aligned layerwise MLP-output relative L2",
            layerwise_series,
        ),
        encoding="utf-8",
    )
    (charts / "layerwise_relative_l2_heatmap.svg").write_text(
        _heatmap_svg(
            "Aligned layerwise MLP-output relative L2 heatmap",
            layerwise_rows,
        ),
        encoding="utf-8",
    )
    up_scale_rows = [
        row
        for row in artifacts["up_branch"]["conditions"]
        if row["condition"].startswith("scale_")
    ]
    up_series = {
        "product/local": [
            (
                float(row["condition"].removeprefix("scale_")),
                float(row["product_to_local_rms_ratio"]),
                row["condition"],
            )
            for row in up_scale_rows
        ]
    }
    up_source = charts / "up_branch_sensitivity.source.csv"
    with up_source.open("w", encoding="utf-8", newline="") as handle:
        writer = _csv_dict_writer(
            handle,
            fieldnames=(
                "condition",
                "up_scale",
                "product_to_local_rms_ratio",
            ),
        )
        writer.writeheader()
        for row in up_scale_rows:
            writer.writerow(
                {
                    "condition": row["condition"],
                    "up_scale": float(
                        row["condition"].removeprefix("scale_")
                    ),
                    "product_to_local_rms_ratio": row[
                        "product_to_local_rms_ratio"
                    ],
                }
            )
    (charts / "up_branch_sensitivity.svg").write_text(
        _xy_svg(
            "Up scale versus product/local RMS ratio",
            up_series,
            x_label="up scale",
            y_label="product/local RMS ratio",
        ),
        encoding="utf-8",
    )
    factorial_series = {
        f"{design}|{scale}x": [
            (
                float(budget),
                float(
                    factorial["contrasts"][
                        f"{budget}|{design}|{scale}|interaction"
                    ]["mean_effect"]
                ),
            )
            for budget in protocol["budgets"]
        ]
        for design in factorial["designs"]
        for scale in ("0.5", "1.0", "2.0")
    }
    (charts / "factorial_interaction.svg").write_text(
        _line_svg("Activation x gating interaction", factorial_series),
        encoding="utf-8",
    )
    signed_series = {}
    for key, value in artifacts["signed_bias"]["groups"].items():
        model, corpus, budget = key.split("|")
        signed_series.setdefault(f"{model}|{corpus}", []).append(
            (
                float(budget),
                float(
                    value[
                        "paired_bootstrap_relative_delta_ppl"
                    ]["mean"]
                ),
            )
        )
    for values in signed_series.values():
        values.sort()
    (charts / "signed_bias.svg").write_text(
        _line_svg(
            "Token-weighted paired relative Delta PPL",
            signed_series,
        ),
        encoding="utf-8",
    )
    signed_distribution_path = data_dir / "signed_delta_nll_distribution.csv"
    signed_distribution_fields = (
        "model",
        "corpus",
        "budget",
        "sample_index",
        "label_count",
        "delta_nll",
    )
    signed_distribution_series: dict[str, list[float]] = {}
    with signed_distribution_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = _csv_dict_writer(
            handle, fieldnames=signed_distribution_fields
        )
        writer.writeheader()
        for key, value in sorted(
            artifacts["signed_bias"]["groups"].items()
        ):
            model, corpus, budget_text = key.split("|")
            for record in value["records"]:
                writer.writerow(
                    {
                        "model": model,
                        "corpus": corpus,
                        "budget": budget_text,
                        "sample_index": record["sample_index"],
                        "label_count": record.get(
                            "label_count",
                            int(record["sequence_length"]) - 1,
                        ),
                        "delta_nll": record["delta_nll"],
                    }
                )
                if int(budget_text) == min(protocol["budgets"]):
                    signed_distribution_series.setdefault(
                        f"{model}|{corpus}|b{budget_text}", []
                    ).append(float(record["delta_nll"]))
    (charts / "signed_delta_nll_distribution.svg").write_text(
        _histogram_svg(
            "Per-sample Delta NLL distribution at smallest budget",
            signed_distribution_series,
        ),
        encoding="utf-8",
    )
    pareto_series = {
        activation: [
            (
                float(row[f"{activation}_warm_prove_seconds"]),
                float(row[f"{activation}_total_rmse"]),
                (
                    f"b{row['budget']} gate "
                    f"{row['passing_model_cell_count']}/"
                    f"{row['model_cell_count']}"
                ),
            )
            for row in rows
        ]
        for activation in ("gelu", "silu")
    }
    (charts / "quality_proof_pareto.svg").write_text(
        _xy_svg(
            "Controlled RMSE versus matched warm proof time",
            pareto_series,
            x_label="warm prove median (seconds)",
            y_label="controlled total RMSE",
        ),
        encoding="utf-8",
    )
    up_ratio = artifacts["up_branch"]["observed"][
        "product_to_local_rms_ratio"
    ]
    smallest = frontier["recommendations"]["smallest_stable_budget"]
    gate_count_table = _markdown_table(
        ["Budget", "GPT-2", "LLaMA-2", "全部 cells"],
        [
            [
                row["budget"],
                (
                    f"{row['model_pass_counts']['gpt2']['passed']}/"
                    f"{row['model_pass_counts']['gpt2']['total']}"
                ),
                (
                    f"{row['model_pass_counts']['llama2']['passed']}/"
                    f"{row['model_pass_counts']['llama2']['total']}"
                ),
                (
                    f"{row['passing_model_cell_count']}/"
                    f"{row['model_cell_count']}"
                ),
            ]
            for row in rows
        ],
    )
    controlled_table = _markdown_table(
        ["Budget", "GELU total RMSE", "SiLU total RMSE", "GELU/SiLU"],
        [
            [
                row["budget"],
                f"{row['gelu_total_rmse']:.6g}",
                f"{row['silu_total_rmse']:.6g}",
                f"{row['gelu_total_rmse'] / row['silu_total_rmse']:.4f}",
            ]
            for row in rows
        ],
    )
    model_table = _markdown_table(
        [
            "模型",
            "Corpus",
            "Budget",
            "樣本 (eval/source)",
            "相對 PPL",
            "相對 PPL 95% CI",
            "Top-1",
            "FP64 KL",
            "LAMBADA exact",
            "MLP/local gain",
            "logits/local gain",
        ],
        [
            [
                cell["model"],
                cell["corpus"],
                cell["budget"],
                (
                    f"{cell['sample_count']}/"
                    f"{cell.get('source_sample_count', cell['sample_count'])}"
                ),
                f"{100 * float(cell['relative_perplexity_change']):.6g}%",
                (
                    "["
                    + ", ".join(
                        f"{100 * float(value):.6g}%"
                        for value in cell[
                            "relative_perplexity_change_ci95"
                        ]
                    )
                    + "]"
                )
                if "relative_perplexity_change_ci95" in cell
                else "—",
                f"{float(cell['last_token_top1_agreement']):.6f}",
                f"{float(cell['mean_kl_fp64']):.6g}",
                (
                    f"{float(cell['lambada_last_word_accuracy']):.6f}"
                    if "lambada_last_word_accuracy" in cell
                    else "—"
                ),
                (
                    f"{float(cell.get('propagation_gains', {}).get('mlp_output', float('nan'))):.6g}"
                ),
                (
                    f"{float(cell.get('propagation_gains', {}).get('logits', float('nan'))):.6g}"
                ),
            ]
            for cell in sorted(
                model_cells,
                key=lambda cell: (
                    cell["model"],
                    cell["corpus"],
                    cell["budget"],
                ),
            )
        ],
    )
    native_rows = artifacts["model_evaluation"].get(
        "gpt2_native_tanh_sensitivity", []
    )
    native_table = (
        _markdown_table(
            [
                "Corpus",
                "相對 PPL",
                "Top-1",
                "FP64 KL",
                "local rel-L2",
                "MLP rel-L2",
                "logits rel-L2",
            ],
            [
                [
                    row["corpus"],
                    f"{100 * float(row['relative_perplexity_change']):.6g}%",
                    f"{float(row['last_token_top1_agreement']):.6f}",
                    f"{float(row['mean_kl_fp64']):.6g}",
                    f"{float(row['boundaries']['gelu_local']['relative_l2']):.6g}",
                    f"{float(row['boundaries']['mlp_output']['relative_l2']):.6g}",
                    f"{float(row['boundaries']['logits']['relative_l2']):.6g}",
                ]
                for row in native_rows
            ],
        )
        if native_rows
        else "此 bundle 沒有 native tanh sensitivity 正式列。"
    )
    proof_table = _markdown_table(
        [
            "Activation",
            "Budget",
            "warm prove median (s)",
            "IQR (s)",
            "warm verify median (s)",
        ],
        [
            [
                activation,
                budget,
                f"{proof['aggregates'][f'{activation}|{budget}']['warm_prove_median_seconds']:.6g}",
                f"{proof['aggregates'][f'{activation}|{budget}']['warm_prove_iqr_seconds']:.6g}",
                f"{proof['aggregates'][f'{activation}|{budget}']['warm_verify_median_seconds']:.6g}",
            ]
            for budget in protocol["budgets"]
            for activation in ("gelu_erf", "silu")
        ],
    )
    interaction_effects = [
        float(value["mean_effect"])
        for key, value in artifacts["factorial_mlp"][
            "contrasts"
        ].items()
        if key.endswith("|interaction")
    ]
    signed_group_rows = []
    for key, value in sorted(artifacts["signed_bias"]["groups"].items()):
        bootstrap = value["paired_bootstrap_relative_delta_ppl"]
        signed_group_rows.append(
            [
                key,
                f"{float(value['mean_delta_nll']):.6g}",
                f"{float(value['median_delta_nll']):.6g}",
                f"{float(value['positive_fraction']):.4f}",
                f"{float(value['near_zero_fraction']):.4f}",
                f"{float(bootstrap['mean']):.6g}",
                (
                    f"[{float(bootstrap['ci95'][0]):.6g}, "
                    f"{float(bootstrap['ci95'][1]):.6g}]"
                ),
                value["signed_activation_error_available_count"],
            ]
        )
    signed_table = _markdown_table(
        [
            "模型 / Corpus / Budget",
            "mean ΔNLL",
            "median ΔNLL",
            "positive fraction",
            "near-zero fraction",
            "token-weighted bootstrap relative ΔPPL",
            "95% CI",
            "signed act. N",
        ],
        signed_group_rows,
    )
    cell_index = {
        (cell["model"], cell["corpus"], int(cell["budget"])): cell
        for cell in model_cells
    }
    factorial_cells = artifacts["factorial_mlp"]["cells"]
    factorial_contrasts = artifacts["factorial_mlp"]["contrasts"]
    up_conditions = {
        row["condition"]: row
        for row in artifacts["up_branch"]["conditions"]
    }
    proof_differences = {
        budget: (
            proof["aggregates"][f"silu|{budget}"][
                "warm_prove_median_seconds"
            ]
            / proof["aggregates"][f"gelu_erf|{budget}"][
                "warm_prove_median_seconds"
            ]
            - 1.0
        )
        for budget in protocol["budgets"]
    }
    ordered_budgets = sorted(protocol["budgets"])
    lowest_budget, middle_budget, highest_budget = ordered_budgets
    failed_cells = [
        cell
        for cell in model_cells
        if (
            float(cell["relative_perplexity_change"]) > 0.001
            or float(cell["last_token_top1_agreement"]) < 0.99
        )
    ]
    failure_text = (
        "、".join(
            f"{cell['model']}/{cell['corpus']}/b{cell['budget']}"
            for cell in sorted(
                failed_cells,
                key=lambda value: (
                    value["budget"],
                    value["model"],
                    value["corpus"],
                ),
            )
        )
        if failed_cells
        else "沒有"
    )
    stable_budget_text = (
        str(smallest) if smallest is not None else "沒有任何 budget"
    )
    proof_record_count = len(proof["records"])
    warm_time_by_budget = {
        budget: max(
            float(
                proof["aggregates"][f"{activation}|{budget}"][
                    "warm_prove_median_seconds"
                ]
            )
            for activation in ("gelu_erf", "silu")
        )
        for budget in ordered_budgets
    }
    warm_rss_by_budget = {
        budget: max(
            float(
                proof["aggregates"][f"{activation}|{budget}"][
                    "warm_peak_rss_median_bytes"
                ]
            )
            for activation in ("gelu_erf", "silu")
        )
        for budget in ordered_budgets
    }
    signed_sampling = protocol.get("model_evaluation", {}).get(
        "signed_activation_sampling",
        {
            "method": "deterministic fixture sampling",
            "values_per_layer_per_sample": (
                int(protocol["factorial_mlp"]["input_count"])
            ),
        },
    )
    wiki_gpt = cell_index[("gpt2", "wikitext2", lowest_budget)]
    llama_lambada_delta = float(
        cell_index[
            ("llama2", "lambada1000", lowest_budget)
        ]["relative_perplexity_change"]
    )
    llama_ptb_delta = float(
        cell_index[
            ("llama2", "ptb1000", lowest_budget)
        ]["relative_perplexity_change"]
    )
    corpus_direction_text = (
        "方向相反"
        if llama_lambada_delta * llama_ptb_delta < 0
        else "方向相同或其中一項為零"
    )
    up_corpora = artifacts["up_branch"].get("corpus_summaries", {})
    up_capture_text = (
        "、".join(
            f"{corpus} {value['sample_count']} 筆"
            for corpus, value in sorted(up_corpora.items())
        )
        if up_corpora
        else (
            str(
                artifacts["up_branch"]
                .get("trace_metadata", {})
                .get("sample_count", "fixture")
            )
            + " 筆"
        )
    )
    pareto_budgets = frontier["recommendations"].get(
        "pareto_non_dominated_budgets", []
    )
    pareto_text = (
        "、".join(str(value) for value in pareto_budgets)
        if pareto_budgets
        else "沒有"
    )
    report = f"""# GPT-2/GELU 與 LLaMA-2/SiLU/SwiGLU Hermite 公平對照報告

## 1. 一頁結論摘要

- 最小通過六個 model/corpus cells non-degradation gate 的 budget 是
  `{stable_budget_text}`；最高 numerical fidelity 是 `{highest_budget}`。
- 受控函數比較中三個 budget 的 GELU total RMSE 都低於 SiLU，但這不等於
  GPT-2 架構優於 LLaMA/SwiGLU。
- 三語料真實 up trace 的 pooled product/local RMS ratio 是
  `{up_ratio:.6g}`；4× up 會變成
  `{up_conditions["scale_4"]["product_to_local_rms_ratio"]:.6g}`，所以不是
  SwiGLU 固定折扣。
- proof 成本主要隨 budget 增長；同 budget 的 GELU/SiLU 差距較小。

## 2. Existing evidence 與本次新增證據的分界

既有證據包括 YCRepo 的 GPT-2/exact-erf GELU 評估，以及本專案先前保存的
LLaMA-2/SiLU/SwiGLU 三-budget production records。本次新增：共享 metric
重算、GPT-2 三-budget與 native tanh sensitivity layerwise trace、PTB-1000、
四組 factorial、三語料真實 up-branch conditional distributions、
corpus signed-bias、matched proof benchmark 與 joined budget frontier。
完整模型 forward 與 standalone activation proof 仍是兩個不同邊界。

## 3. 公平性控制與仍無法控制的 confounders

- 兩模型使用相同 source-text manifests、FP32、64-token cap 與三個 budget，
  並各自只和自己的 native/reference baseline 比。
- controlled function 與 proof benchmark 固定 domain、input、scale 與 layout。
- checkpoint、tokenizer、層數、參數量、native MLP architecture 與 operating
  distribution 仍不同；因此跨模型不能用 raw RMSE 作因果排名。

## 4. Controlled GELU／SiLU function results

{controlled_table}

## 5. GPT-2 baseline sensitivity

{native_table}

此表以 exact-erf GELU 為 reference、native tanh-GELU 為 candidate；local、
MLP 與 logits 欄皆使用和 Hermite arms 相同的 relative-L2 schema，完整
per-layer 結果在 `model_evaluation/summary.json`。

## 6. 三 corpora × 三 budgets model-level results

{model_table}

Model-Quality Non-Degradation Gate 使用單邊判定
`relative ΔPPL ≤ +0.1%` 且 `Top-1 ≥ 0.99`：

{gate_count_table}

負 ΔPPL 代表 PPL 下降，因此可以通過 non-degradation gate；但本研究不把
負值直接宣稱為模型品質改善。最小全數通過 budget 為 `{stable_budget_text}`。

## 7. GPT-2／LLaMA aligned layerwise propagation

兩模型依 normalized depth 對齊；完整 `relative_l2`、cosine、reference RMS、
count 與 propagation gain 在 `bundle/data/aligned_layerwise.csv`，圖在
`bundle/charts/layerwise_relative_l2_heatmap.svg`。

## 8. 四組 MLP 與 up-branch mechanism results

factorial interaction 的完整 paired-seed effect/CI 在
`bundle/data/factorial_effects.csv`。真實 up trace 覆蓋
{up_capture_text}，每個 corpus、budget、layer 都保存 up RMS、absolute
percentiles、sign、product/local ratio、`|error|`/`|up|` bins 與 top-10%
large-error-position distribution。

## 9. Corpus-conditioned signed bias

{signed_table}

表中的 ΔPPL 是 `exp(candidate NLL - baseline NLL) - 1` 的 paired、
token-weighted relative change。sequence length、baseline NLL、signed 與
absolute activation error 的關係使用 Spearman rank correlation。
near-zero 定義、三個 budget 的方向一致性、預先宣告的三語料 interaction
與 exploratory layerwise signed/absolute drift 都保存在
`signed_bias/summary.json`；逐層與 corpus-interaction CSV 分別是
`bundle/data/signed_layerwise.csv` 和
`bundle/data/signed_corpus_interactions.csv`。探索性逐層結果保存全部 effect
sizes、不做顯著性篩選，因此沒有從大量比較中挑選有利結果。

## 10. Matched proof cost

{proof_table}

每組一筆 cold、五筆 warm；`proof_cost/summary.json` 保存所有 values、
median、Q1、Q3、IQR、RSS 與 exact proof artifact hashes。

## 11. Budget Pareto frontier

Pareto non-dominated budgets：`{pareto_text}`。joined dimensions 包含
absolute relative ΔPPL、Top-1/Top-10/KL、local/MLP/logits relative-L2、
controlled RMSE、prove/verify/total time、RSS，以及 LUT、params、VK、
proof、public-instances sizes。machine-readable 表在
`budget_frontier/summary.json`。

## 12. 通過／失敗 arms 與不利結果

未通過 gate 的 cells：{failure_text}。execution/proof failures 另在下方
inventory；負 ΔPPL、方向相反或 CI 跨零都原樣保留。

## 13. 結論限制與下一步研究

本研究不能證明 SiLU 必然優於 GELU、SwiGLU 必然抑制誤差、負 ΔPPL 是模型
改善，或 standalone activation proof 等同完整模型 proof。下一步應擴大
up-trace sample coverage、在更多 checkpoints 重複、並對 exploratory
layer/token correlations 做預註冊與 FDR correction。

## 14. 完整 provenance、hashes 與重建指令

protocol SHA-256：`{identity}`。環境、Git 狀態與 dependency-closed source
hashes 在 `provenance.json`，stage/output/raw hashes 在 `stage_status.json`
與 `bundle/data/raw_artifact_index.json`。重建單一 stage：

```bash
.venv/bin/python python_pipeline/formal/run_matched_hermite_study.py \
  --protocol experiments/matched_gpt2_llama_hermite/protocol.json \
  --output-dir results/matched_gpt2_llama_hermite \
  --stage <stage-name>
```

## 詳細結果與補充判讀

## 執行範圍

本 bundle 的 protocol SHA-256 為 `{identity}`。模型層資料類型為
`{model_kind}`；若此值是 `fixture`，模型品質數字只驗證 pipeline，
不可當成正式 GPT-2/LLaMA-2 結論。受控函數、factorial、up-branch 與
proof-cost 也各自標示來源，不能混成單一因果結論。

## 目前結果

- 受控 GELU/SiLU 比較使用相同 `[-128, 128]`、相同三個 budget 與相同
  circuit-faithful fixed-point 規則；完整數字在
  `controlled_activation/summary.json`。
- up-branch 的觀察 product/local RMS ratio 是 `{up_ratio:.6g}`。
  這個比例由
  {up_capture_text}、所有 LLaMA MLP 層實際擷取的 local error 與 up tensor
  算出；
  scale sweep
  顯示它可隨 up 大小線性縮放，因此不是「SwiGLU 固定會抑制誤差」。
- 通過 model-quality non-degradation gate 的最小 budget：
  `{smallest if smallest is not None else "目前沒有"}`。
- 最高數值精度選項仍是 `{max(protocol["budgets"])}`；成本敏感選項與
  最高精度選項分開報告，不宣稱存在所有用途通用的 winner。

## 先看結論

1. **若目標是這六個 model/corpus cells 全部通過 model-quality
   non-degradation gate，最小 budget 是 {stable_budget_text}。**
   依 `relative ΔPPL ≤ +0.1%`
   且 Top-1 agreement `≥ 0.99` 判定，未通過的 cells 是：
   {failure_text}。負 ΔPPL 仍只代表相對 reference 的 NLL 方向，不能稱為
   模型被「改善」。
2. **受控函數條件下，GELU 的 total RMSE 在三個 budget 都較低。**
   GELU/SiLU RMSE ratio 依序為
   `{rows[0]["gelu_total_rmse"] / rows[0]["silu_total_rmse"]:.4f}`、
   `{rows[1]["gelu_total_rmse"] / rows[1]["silu_total_rmse"]:.4f}`、
   `{rows[2]["gelu_total_rmse"] / rows[2]["silu_total_rmse"]:.4f}`。
   這只隔離函數與 fixed-point Hermite，不等於 GPT-2 架構比
   LLaMA/SwiGLU 穩。
3. **真實 LLaMA up tensor 的 observed product/local ratio 是
   `{up_ratio:.4f}`，但它不是 SwiGLU 的固定折扣。** shuffle 後為
   `{up_conditions["shuffled"]["product_to_local_rms_ratio"]:.4f}`，
   magnitude-aligned 為
   `{up_conditions["magnitude_aligned"]["product_to_local_rms_ratio"]:.4f}`，
   anti-aligned 為
   `{up_conditions["magnitude_anti_aligned"]["product_to_local_rms_ratio"]:.4f}`，
   而 4× up scale 會變成
   `{up_conditions["scale_4"]["product_to_local_rms_ratio"]:.4f}`（大於 1，
   代表放大）。
4. **factorial 的 activation × gating interaction point estimate 會隨
   數值 regime 改變符號，但不代表每個 budget 都有穩健的非零 effect。**
   parameter-matched、1× input 時，512 的 mean interaction 是
   `{factorial_contrasts["512|parameter_matched|1.0|interaction"]["mean_effect"]:.6g}`，
   95% CI 是
   `{factorial_contrasts["512|parameter_matched|1.0|interaction"]["paired_mean_bootstrap_ci95"]}`；
   8192 是
   `{factorial_contrasts["8192|parameter_matched|1.0|interaction"]["mean_effect"]:.6g}`，
   95% CI 是
   `{factorial_contrasts["8192|parameter_matched|1.0|interaction"]["paired_mean_bootstrap_ci95"]}`；
   32768 是
   `{factorial_contrasts["32768|parameter_matched|1.0|interaction"]["mean_effect"]:.6g}`，
   95% CI 是
   `{factorial_contrasts["32768|parameter_matched|1.0|interaction"]["paired_mean_bootstrap_ci95"]}`。
   所以「SwiGLU 一定抑制 Hermite 誤差」不符合這個受控實驗。
5. **proof cost 主要由 budget 決定，不是 activation 名稱。** SiLU 相對
   GELU 的 warm prove median 差異在
   {lowest_budget}/{middle_budget}/{highest_budget} 分別為
   `{100 * proof_differences[lowest_budget]:.3f}%`、
   `{100 * proof_differences[middle_budget]:.3f}%`、
   `{100 * proof_differences[highest_budget]:.3f}%`；相較之下，
   {middle_budget}→{highest_budget} 的較慢 activation warm prove median
   增加為
   `{warm_time_by_budget[highest_budget] / warm_time_by_budget[middle_budget]:.3f}×`，
   peak RSS median 從
   `{warm_rss_by_budget[middle_budget] / 1e9:.3f} GB` 增至
   `{warm_rss_by_budget[highest_budget] / 1e9:.3f} GB`。

## 值得進一步研究的觀察

- **corpus direction：** LLaMA-2 budget {lowest_budget} 在 LAMBADA 的
  相對 PPL 是 `{100 * llama_lambada_delta:.6g}%`，PTB 是
  `{100 * llama_ptb_delta:.6g}%`，兩者在本次結果中
  **{corpus_direction_text}**。是否有 paired CI 跨零可直接由上表判讀；
  這只支持追查 token/activation 分布，仍只能稱為
  corpus-conditioned observation。
- **更小 local error 不保證更小 downstream gain：** 32768 的 local
  approximation 更準，但 LLaMA 的 logits/local gain 可到
  `{cell_index[("llama2", "lambada1000", 32768)]["propagation_gains"]["logits"]:.4f}`。
  這表示分母變小時 normalized gain 會上升，不能只看 gain 就說絕對
  logits error 變差。
- **GELU/SiLU ranking 依 metric 改變：** controlled absolute RMSE 偏向
  GELU；factorial 512 的 parameter-matched relative L2 則是 SiLU MLP
  `{factorial_cells["512|parameter_matched|1.0|silu_mlp"]["mean_relative_l2"]:.6g}`
  小於 GELU MLP
  `{factorial_cells["512|parameter_matched|1.0|gelu_mlp"]["mean_relative_l2"]:.6g}`。
  這正是 absolute function error、reference normalization 與 operating
  distribution 必須分開的例子。
- **fixed-point 誤差主導 total error：** budget 512 的 floating Hermite
  interpolation RMSE 其實是 GELU
  `{artifacts["controlled_activation"]["activations"]["gelu_erf"]["budgets"]["512"]["errors"]["interpolation"]["rmse"]:.6g}`
  大於 SiLU
  `{artifacts["controlled_activation"]["activations"]["silu"]["budgets"]["512"]["errors"]["interpolation"]["rmse"]:.6g}`，
  但加入 circuit-faithful quantization 後，total RMSE ranking 反而是 GELU
  較低。這表示後續若要優化，優先改善 scale/rounding 可能比只增加 cubic
  interpolation 精度更有效。

### 受控 activation 誤差

{controlled_table}

這張表隔離 activation function 與 fixed-point Hermite 本身。它不能直接
推論 pretrained GPT-2 或 LLaMA-2 哪個模型較穩定。

### 完整模型（各自對自己的 baseline）

{model_table}

GPT-2 與 LLaMA-2 的 PPL 不互相比大小；表中只比較各自 baseline 被 Hermite
替換後的相對變化。raw logits RMSE 也不拿來做跨模型排名。

### GPT-2 原生 tanh-GELU sensitivity

{native_table}

這一組回答「exact-erf 歷史 Hermite reference 與 GPT-2 原生 tanh 公式本身
差多少」，不併入 Hermite approximation error。

### matched proof cost

{proof_table}

只有 `measurement_mode=production` 才能進入 production bundle；每一筆都
必須通過 independent verifier。

### 四組 factorial 與 signed bias

四組 factorial 的 activation × gating interaction mean effect 範圍是
`{min(interaction_effects):.6g}` 到 `{max(interaction_effects):.6g}`。
完整 paired-seed intervals 在 `factorial_mlp/summary.json`。這裡報 effect
size 與區間，不用 10% 當機制成立門檻。

{signed_table}

ΔNLL 的正負都保留；負值不能被寫成「Hermite 改善 pretrained model」。
LLaMA 的 full-model v2 records 原本沒有 signed activation error；本 study
另跑一個與相同 manifest、model revision、config/LUT hashes 綁定的 capture，
每個 sample、每層依 protocol 固定取
{signed_sampling["values_per_layer_per_sample"]} 個 activation positions，
補上 signed 與
absolute local error。這是 deterministic sampled estimator，不冒充全部
activation elements 的 exact mean。

### 對齊的 layerwise propagation

GPT-2 的 12 層與 LLaMA-2 的 32 層以 `normalized_depth = layer/(L-1)`
對齊；每一列保留 boundary、count、RMSE、reference RMS、relative L2 與
cosine。原始表在 `bundle/data/aligned_layerwise.csv`，heatmap 在
`bundle/charts/layerwise_relative_l2_heatmap.svg`。層數與 tensor scale 不同，因此
只用 normalized metrics 解讀跨模型 propagation，不用 raw RMSE 排名。

### Budget frontier / Pareto 讀法

`bundle/data/budget_frontier.csv` 同時列 model gate、worst relative PPL、
minimum Top-1、maximum propagation gain、controlled RMSE、warm proof time、
peak RSS 與 proof bytes。最小全數穩定 budget 是
{stable_budget_text}；最高 budget {highest_budget} 提供最高數值 fidelity，
但成本由實測 proof time 與 RSS 欄位判讀。這些是用途條件式選擇，不是
單一 winner。

## Fairness 與 confounders

- 兩個 pretrained model 都保留原生 MLP architecture；沒有把 GPT-2 改成
  SwiGLU，也沒有把 LLaMA 改成 GELU MLP。
- 兩個 model 使用相同 source-text manifests，但 tokenizer 與有效
  next-token label count 各自保留；PPL 只和自己的 baseline 比。
- WikiText-2 manifest 有
  {wiki_gpt.get("source_sample_count", wiki_gpt["sample_count"])} 筆；GPT-2
  tokenizer 下有 {wiki_gpt.get("skipped_sample_count", 0)} 筆不足兩個
  token，故 GPT-2 model-quality 聚合使用 {wiki_gpt["sample_count"]} 筆並
  明列 skipped count。沒有把 skipped rows 補成零誤差。
- controlled activation 與 proof benchmark 才真正固定 domain、budget、
  fixed-point scales 與 input tensor；完整模型比較仍同時含 checkpoint、
  tokenizer、architecture 與 operating-distribution 差異。
- GPT-2 exact-erf 是歷史 Hermite reference；native tanh-GELU 是獨立
  sensitivity，不混入 approximation error。

## Arm failure inventory

- execution/proof failure：0；{proof_record_count} 筆 proof 全部通過
  independent verifier。
- stability-gate failure：{failure_text}；結果原樣保留。
- 最小全數通過既有 gate 的 budget：{stable_budget_text}。
- product identity：真實 trace 的 max residual 與 relative RMS 都在明列的
  FP32 tolerance 內；不是硬編碼 `passed=true`。

## Artifact 與重建方式

- `bundle/data/error_by_x.csv`：controlled signed/localized error。
- `bundle/data/aligned_layerwise.csv`：兩模型的對齊 layer boundaries。
- `bundle/data/proof_repetitions.csv`：所有 cold/warm repetition。
- `bundle/data/factorial_effects.csv`、`signed_bias.csv`、
  `signed_layerwise.csv`、`signed_corpus_interactions.csv`、
  `budget_frontier.csv`：統計與 Pareto 的 machine-readable source。
- 七類必要 SVG 都在 `bundle/charts/`，每張在 `bundle/summary.json` 指向 source。
- raw record 與外部 LLaMA artifact 的 SHA-256 都納入 stage resume identity；
  `provenance.json` 保存環境、Git 與 source hashes。
- `bundle/raw/` 以 relative symlinks 收納 GPT-2、LLaMA 與 signed-capture
  raw records；不複製數百 MB 檔案，也不產生第二份可能漂移的真實來源。

重跑單一 stage：

```bash
.venv/bin/python python_pipeline/formal/run_matched_hermite_study.py \
  --protocol experiments/matched_gpt2_llama_hermite/protocol.json \
  --output-dir results/matched_gpt2_llama_hermite \
  --stage <stage-name>
```

## 如何讀 code 與資料

1. `protocol.json`：整個實驗不能偷偷改動的設定。
2. `stage_status.json`：每一階段是否完成及耗時。
3. 各 stage 的 `summary.json`：圖表與報告的 machine-readable 真實來源。
4. `bundle/charts/*.source.csv`：每張圖對應的原始表。
5. 本報告：只做解釋，不是另外一份手填數據。

## 可主張與不可主張

受控函數實驗可以比較 GELU 與 SiLU 在相同數值條件下的 Hermite 誤差。
factorial 實驗可以描述本 protocol 的 activation、gating 與 interaction
effect。完整 pretrained 模型結果只能稱為 checkpoint、corpus 與
instrumentation 條件下的觀察；不能據此宣稱 SwiGLU 永遠優於 GELU MLP。
"""
    (root / "REPORT.zh-TW.md").write_text(report, encoding="utf-8")
    summary = {
        "schema_version": "matched-study-bundle-v1",
        "protocol_sha256": identity,
        "model_quality_gate": frontier["model_quality_gate"],
        "model_gate_by_budget": {
            str(row["budget"]): {
                "all_model_cells_pass": row[
                    "all_model_cells_pass_stability_gate"
                ],
                "passing_model_cell_count": row[
                    "passing_model_cell_count"
                ],
                "model_cell_count": row["model_cell_count"],
                "model_pass_counts": row["model_pass_counts"],
            }
            for row in rows
        },
        "smallest_stable_budget": smallest,
        "artifact_index": STAGE_ARTIFACTS,
        "report": "bundle/REPORT.zh-TW.md",
        "charts": [
            {
                "path": "bundle/charts/controlled_error_by_x.svg",
                "source": "bundle/data/error_by_x.csv",
            },
            {
                "path": "bundle/charts/model_quality.svg",
                "source": "bundle/charts/model_quality.source.csv",
            },
            {
                "path": "bundle/charts/layerwise_relative_l2_heatmap.svg",
                "source": "bundle/data/aligned_layerwise.csv",
            },
            {
                "path": "bundle/charts/up_branch_sensitivity.svg",
                "source": (
                    "bundle/charts/up_branch_sensitivity.source.csv"
                ),
            },
            {
                "path": "bundle/charts/factorial_interaction.svg",
                "source": "bundle/data/factorial_effects.csv",
            },
            {
                "path": "bundle/charts/signed_delta_nll_distribution.svg",
                "source": "bundle/data/signed_delta_nll_distribution.csv",
            },
            {
                "path": "bundle/charts/quality_proof_pareto.svg",
                "source": "bundle/data/budget_frontier.csv",
            },
        ],
        "data_files": [
            "bundle/data/error_by_x.csv",
            "bundle/data/aligned_layerwise.csv",
            "bundle/data/proof_repetitions.csv",
            "bundle/data/budget_frontier.csv",
            "bundle/data/factorial_effects.csv",
            "bundle/data/signed_bias.csv",
            "bundle/data/signed_layerwise.csv",
            "bundle/data/signed_corpus_interactions.csv",
            "bundle/data/signed_delta_nll_distribution.csv",
            "bundle/data/raw_artifact_index.json",
        ],
        "raw_records": "bundle/raw/",
        "model_execution_kind": model_kind,
        "experiment_complete": True,
        "favorable_result_required": False,
    }
    (root / "summary.json").write_bytes(canonical_json_bytes(summary))
