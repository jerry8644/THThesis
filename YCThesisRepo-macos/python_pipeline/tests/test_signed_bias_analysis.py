from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from python_pipeline.formal.signed_bias_analysis import (
    run_signed_bias_analysis,
    summarize_signed_bias,
)


class SignedBiasAnalysisTests(unittest.TestCase):
    def test_known_sign_counts_and_separate_correlations(self):
        records = [
            {
                "delta_nll": delta,
                "sequence_length": 10 + index,
                "baseline_nll": 2 + index / 10,
                "signed_activation_error": delta * 2,
                "absolute_activation_error": abs(delta * 2),
                "layer_activation_errors": {
                    "0": {
                        "signed_mean": delta * 2,
                        "mean_abs": abs(delta * 2),
                    }
                },
            }
            for index, delta in enumerate((-0.2, -0.1, 0.0, 0.3, 0.4))
        ]
        result = summarize_signed_bias(records)
        self.assertEqual(result["positive_count"], 2)
        self.assertEqual(result["negative_count"], 2)
        self.assertEqual(result["zero_count"], 1)
        self.assertAlmostEqual(
            result["correlations"]["signed_activation_error"], 1.0
        )
        self.assertIn("Spearman", result["correlations"]["method"])
        self.assertIn(
            "absolute_activation_error", result["correlations"]
        )
        self.assertEqual(result["near_zero_count"], 1)
        self.assertEqual(
            result["layerwise_activation_drift"]["0"][
                "sample_count"
            ],
            5,
        )

    def test_delta_ppl_bootstrap_uses_label_counts(self):
        records = [
            {
                "delta_nll": 0.1,
                "sequence_length": 2,
                "label_count": 1,
                "baseline_nll": 2.0,
                "signed_activation_error": 0.1,
                "absolute_activation_error": 0.1,
            },
            {
                "delta_nll": -0.1,
                "sequence_length": 101,
                "label_count": 100,
                "baseline_nll": 2.0,
                "signed_activation_error": -0.1,
                "absolute_activation_error": 0.1,
            },
        ]

        result = summarize_signed_bias(records)

        self.assertLess(
            result["paired_bootstrap_relative_delta_ppl"]["mean"],
            0.0,
        )
        self.assertIn(
            "token-weighted",
            result[
                "paired_bootstrap_relative_delta_ppl"
            ]["aggregation"],
        )

    def test_full_analysis_reports_budget_direction_and_corpus_interactions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "model_evaluation"
            source.mkdir()
            rows = []
            for corpus, sign in (("wiki", 1.0), ("lambada", -1.0)):
                for budget in (512, 8192, 32768):
                    for sample in range(8):
                        delta = sign * (sample + 1) / budget
                        rows.append(
                            {
                                "model": "model",
                                "corpus": corpus,
                                "budget": budget,
                                "sample_index": sample,
                                "delta_nll": delta,
                                "sequence_length": 16,
                                "label_count": 15,
                                "baseline_nll": 2.0,
                                "signed_activation_error": delta,
                                "absolute_activation_error": abs(delta),
                                "layer_activation_errors": {
                                    "0": {
                                        "signed_mean": delta,
                                        "mean_abs": abs(delta),
                                    }
                                },
                            }
                        )
            (source / "signed_bias_records.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )

            run_signed_bias_analysis(
                {
                    "factorial_mlp": {"seeds": [1], "input_count": 8},
                    "corpora": {"wiki": {}, "lambada": {}},
                    "budgets": [512, 8192, 32768],
                    "signed_bias": {"near_zero_delta_nll": 1e-6},
                },
                "identity",
                output,
            )

            result = json.loads(
                (output / "signed_bias" / "summary.json").read_text()
            )
            self.assertEqual(
                result["schema_version"], "signed-bias-analysis-v3"
            )
            self.assertIn(
                "model|wiki",
                result["budget_direction_consistency"],
            )
            self.assertEqual(
                len(result["predeclared_corpus_interactions"]), 3
            )
            self.assertTrue(
                result["layerwise_corpus_interactions"]["rows"]
            )


if __name__ == "__main__":
    unittest.main()
