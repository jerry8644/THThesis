from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from python_pipeline.formal.causal_attribution import (
    collect_ordered_token_loss_paths,
    ordered_layer_attribution,
    select_causal_attribution_cohort,
    summarize_causal_attribution,
)
from python_pipeline.formal.causal_attribution import (
    render_causal_attribution_report,
)
from python_pipeline.formal.run_causal_attribution_study import (
    _model_run_identity,
    append_hashed_record,
    load_hashed_records,
    validate_or_write_identity,
)


class AdditiveHermiteEvaluator:
    def __init__(self, offset: float):
        self.offset = offset

    def evaluate_tensor(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(
            values, approximate="none"
        ) + self.offset


class CausalAttributionTests(unittest.TestCase):
    def test_resume_contract_rejects_identity_drift_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity_path = root / "identity.json"
            records_path = root / "records.jsonl"
            identity = {"protocol_sha256": "a", "model": "model"}
            identity_hash = validate_or_write_identity(
                identity_path, identity
            )
            self.assertEqual(
                identity_hash,
                validate_or_write_identity(identity_path, identity),
            )
            with self.assertRaisesRegex(ValueError, "identity"):
                validate_or_write_identity(
                    identity_path,
                    {"protocol_sha256": "b", "model": "model"},
                )
            append_hashed_record(
                records_path,
                {"sample_id": "sample-0", "value": 1.0},
                run_identity_sha256=identity_hash,
            )
            records = load_hashed_records(
                records_path,
                run_identity_sha256=identity_hash,
                expected_sample_ids=["sample-0"],
            )
            self.assertEqual(records[0]["sample_id"], "sample-0")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_hashed_records(
                    records_path,
                    run_identity_sha256=identity_hash,
                    expected_sample_ids=["sample-0"],
                    expected_schema_version="causal-attribution-record-v2",
                )
            records_path.write_text(
                records_path.read_text(encoding="utf-8").replace(
                    '"value":1.0', '"value":2.0'
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "hash"):
                load_hashed_records(
                    records_path,
                    run_identity_sha256=identity_hash,
                    expected_sample_ids=["sample-0"],
                )

    def test_cohort_selection_is_deterministic_and_stratified(self):
        rows = [
            {
                "model": "model",
                "corpus": "corpus",
                "budget": 512,
                "sample_index": index,
                "delta_nll": delta,
                "label_count": labels,
            }
            for index, (delta, labels) in enumerate(
                (
                    (-0.5, 2),
                    (-0.3, 1),
                    (-0.1, 1),
                    (-1e-9, 8),
                    (0.02, 8),
                    (0.1, 1),
                    (0.3, 1),
                    (0.5, 2),
                )
            )
        ]

        first = select_causal_attribution_cohort(
            rows,
            budget=512,
            per_stratum=2,
            near_zero_delta_nll=1e-6,
        )
        second = select_causal_attribution_cohort(
            list(reversed(rows)),
            budget=512,
            per_stratum=2,
            near_zero_delta_nll=1e-6,
        )

        self.assertEqual(first, second)
        cell = first["cells"]["model|corpus"]
        self.assertEqual(cell["population_direction"], "positive")
        self.assertEqual(
            set(row["stratum"] for row in cell["selected"]),
            {"direction_driver", "counter_driver", "near_zero"},
        )
        selected_ids = [
            row["sample_index"] for row in cell["selected"]
        ]
        self.assertEqual(len(selected_ids), len(set(selected_ids)))
        self.assertEqual(
            cell["stratum_counts"],
            {
                "direction_driver": 2,
                "counter_driver": 2,
                "near_zero": 2,
            },
        )
        self.assertIn("source_records_sha256", first)
        self.assertEqual(
            cell["population_strata"]["direction_driver"][
                "candidate_count"
            ],
            4,
        )
        self.assertGreater(
            cell["population_strata"]["direction_driver"][
                "token_weighted_signed_mass"
            ],
            0.0,
        )

    def test_cohort_selection_fails_closed_for_all_same_sign_cell(self):
        rows = [
            {
                "model": "model",
                "corpus": "corpus",
                "budget": 512,
                "sample_index": index,
                "delta_nll": 0.1 * (index + 1),
                "label_count": 1,
            }
            for index in range(4)
        ]

        with self.assertRaisesRegex(ValueError, "stratum contract"):
            select_causal_attribution_cohort(
                rows,
                budget=512,
                per_stratum=1,
                near_zero_delta_nll=1e-6,
            )

    def test_cohort_selection_breaks_signed_mass_ties_by_sample_index(self):
        rows = [
            {
                "model": "model",
                "corpus": "corpus",
                "budget": 512,
                "sample_index": sample_index,
                "delta_nll": delta_nll,
                "label_count": label_count,
            }
            for sample_index, delta_nll, label_count in (
                (10, 0.2, 1),
                (5, 0.1, 2),
                (20, -0.1, 1),
                (30, 0.0, 1),
            )
        ]

        cohort = select_causal_attribution_cohort(
            rows,
            budget=512,
            per_stratum=1,
            near_zero_delta_nll=1e-6,
        )

        directional = next(
            row
            for row in cohort["cells"]["model|corpus"]["selected"]
            if row["stratum"] == "direction_driver"
        )
        self.assertEqual(directional["sample_index"], 5)

    def test_ordered_attribution_reconstructs_each_token(self):
        forward = np.asarray(
            [
                [1.0, 2.0],
                [1.2, 1.9],
                [1.5, 2.4],
            ]
        )
        reverse = np.asarray(
            [
                [1.0, 2.0],
                [1.4, 2.3],
                [1.5, 2.4],
            ]
        )

        result = ordered_layer_attribution(forward, reverse)

        np.testing.assert_allclose(
            result["forward"],
            [[0.2, -0.1], [0.3, 0.5]],
        )
        np.testing.assert_allclose(
            result["reverse"],
            [[0.1, 0.1], [0.4, 0.3]],
        )
        np.testing.assert_allclose(
            np.sum(result["mean"], axis=0),
            [0.5, 0.4],
        )
        self.assertLess(result["maximum_completeness_residual"], 1e-12)

    def test_ordered_attribution_rejects_mismatched_endpoints(self):
        with self.assertRaisesRegex(ValueError, "endpoint"):
            ordered_layer_attribution(
                [[1.0], [1.1]],
                [[1.0], [1.2]],
            )

    def test_public_model_seam_collects_complete_layer_paths(self):
        torch.manual_seed(29)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=31,
                n_positions=16,
                n_ctx=16,
                n_embd=12,
                n_layer=2,
                n_head=2,
                activation_function="gelu_new",
                use_cache=False,
                bos_token_id=1,
                eos_token_id=2,
            )
        ).eval()
        encoded = {"input_ids": torch.tensor([[1, 4, 8, 2, 7]])}

        activation_modules = [
            block.mlp.act for block in model.transformer.h
        ]
        evaluator = AdditiveHermiteEvaluator(0.05)
        result = collect_ordered_token_loss_paths(
            model,
            encoded,
            activation_modules=activation_modules,
            exact_activation=lambda values: torch.nn.functional.gelu(
                values, approximate="none"
            ),
            hermite_activation=evaluator.evaluate_tensor,
        )

        self.assertEqual(result["layer_count"], 2)
        self.assertEqual(len(result["label_token_ids"]), 4)
        self.assertEqual(np.asarray(result["forward_losses"]).shape, (3, 4))
        self.assertEqual(np.asarray(result["reverse_losses"]).shape, (3, 4))
        self.assertEqual(result["forward_layer_sets"], [[], [0], [0, 1]])
        self.assertEqual(result["reverse_layer_sets"], [[], [1], [0, 1]])

        def independently_run_subset(layer_set):
            handles = []
            for index, module in enumerate(activation_modules):

                def replace(_module, inputs, _output, *, layer=index):
                    values = inputs[0]
                    if layer in layer_set:
                        return evaluator.evaluate_tensor(values)
                    return torch.nn.functional.gelu(
                        values, approximate="none"
                    )

                handles.append(module.register_forward_hook(replace))
            try:
                with torch.inference_mode():
                    logits = model(**encoded, use_cache=False).logits
                losses = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    encoded["input_ids"][:, 1:].reshape(-1),
                    reduction="none",
                )
                return losses.detach().cpu().numpy()
            finally:
                for handle in handles:
                    handle.remove()

        for losses, layer_set in zip(
            result["forward_losses"], result["forward_layer_sets"]
        ):
            np.testing.assert_allclose(
                losses,
                independently_run_subset(set(layer_set)),
                rtol=1e-6,
                atol=1e-6,
            )
        for losses, layer_set in zip(
            result["reverse_losses"], result["reverse_layer_sets"]
        ):
            np.testing.assert_allclose(
                losses,
                independently_run_subset(set(layer_set)),
                rtol=1e-6,
                atol=1e-6,
            )
        attribution = ordered_layer_attribution(
            result["forward_losses"],
            result["reverse_losses"],
        )
        self.assertLess(
            attribution["maximum_completeness_residual"], 1e-6
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        np.asarray(result["all_layer_token_nll"])
                        - np.asarray(result["baseline_token_nll"])
                    )
                )
            ),
            0.0,
        )

    def test_summary_keeps_population_anchor_separate(self):
        records = []
        for model, layer_count in (("gpt2", 2), ("llama2", 4)):
            records.append(
                {
                    "model": model,
                    "corpus": "corpus",
                    "sample_index": 0,
                    "sample_id": f"{model}-0",
                    "selection": {"delta_nll": 0.05},
                    "label_token_ids": [3, 4],
                    "label_tokens": ["a", "b"],
                    "baseline_token_nll": [1.0, 2.0],
                    "all_layer_token_nll": [1.2, 1.9],
                    "attribution": {
                        "mean": (
                            [
                                [
                                    0.2 / layer_count,
                                    -0.1 / layer_count,
                                ]
                            ]
                            * layer_count
                        ),
                        "order_disagreement": (
                            [[0.02, 0.01]] * layer_count
                        ),
                        "maximum_completeness_residual": 0.0,
                    },
                }
            )
        anchors = {
            "gpt2|corpus": {
                "relative_perplexity_change": -0.1,
                "sample_count": 10,
            },
            "llama2|corpus": {
                "relative_perplexity_change": 0.1,
                "sample_count": 12,
            },
        }

        summary = summarize_causal_attribution(records, anchors)

        self.assertEqual(
            summary["cells"]["gpt2|corpus"]["population_anchor"],
            anchors["gpt2|corpus"],
        )
        self.assertEqual(
            len(
                summary["cells"]["llama2|corpus"][
                    "layer_contribution_mean"
                ]
            ),
            4,
        )
        self.assertIn(
            "early",
            summary["cells"]["llama2|corpus"]["layer_regions"],
        )
        self.assertLess(
            summary["cells"]["llama2|corpus"][
                "maximum_source_delta_nll_mismatch"
            ],
            1e-12,
        )
        report = render_causal_attribution_report(
            summary,
            {"per_stratum": 2, "cells": {}},
        )
        self.assertIn("Population Direction Anchor", report)
        self.assertIn("Bidirectional Ordered", report)
        self.assertIn("不是 pretrained model 改善", report)
        self.assertIn("selection limitation", report)

    def test_model_run_identity_distinguishes_execution_device(self):
        common = {
            "study_identity_sha256": "study",
            "model_name": "llama2",
            "model_identity": {"checkpoint": "revision"},
            "evaluator_config_sha256": "config",
        }

        cpu = _model_run_identity(device="cpu", **common)
        mps = _model_run_identity(device="mps", **common)

        self.assertNotEqual(cpu, mps)
        self.assertEqual(cpu["source_device"], "cpu")
        self.assertEqual(mps["source_device"], "mps")

    def test_summary_rejects_source_endpoint_drift(self):
        record = {
            "model": "model",
            "corpus": "corpus",
            "sample_index": 0,
            "sample_id": "sample",
            "selection": {"delta_nll": 0.0},
            "label_token_ids": [3],
            "label_tokens": ["token"],
            "baseline_token_nll": [1.0],
            "all_layer_token_nll": [1.01],
            "attribution": {
                "mean": [[0.01]],
                "order_disagreement": [[0.0]],
                "maximum_completeness_residual": 0.0,
            },
        }
        with self.assertRaisesRegex(ValueError, "source delta"):
            summarize_causal_attribution(
                [record],
                {
                    "model|corpus": {
                        "relative_perplexity_change": 0.0
                    }
                },
            )


if __name__ == "__main__":
    unittest.main()
