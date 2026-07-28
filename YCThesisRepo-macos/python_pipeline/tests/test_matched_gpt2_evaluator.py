from __future__ import annotations

import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from python_pipeline.formal.matched_model_stage import (
    _validate_gpt2_resume_identity,
)
from python_pipeline.formal.matched_gpt2_evaluator import (
    GPT2_BOUNDARIES,
    evaluate_encoded_sample,
    evaluate_lambada_encoded_sample,
)


class ExactErfEvaluator:
    def evaluate_tensor(self, values):
        return torch.nn.functional.gelu(values, approximate="none")


class MatchedGpt2EvaluatorTests(unittest.TestCase):
    def test_resume_rejects_runtime_drift(self):
        current = {
            "schema_version": "matched-gpt2-run-identity-v5",
            "protocol_sha256": "protocol-a",
            "runtime": {"sha256": "runtime-a"},
        }
        _validate_gpt2_resume_identity(current, current)
        with self.assertRaisesRegex(ValueError, "run identity"):
            _validate_gpt2_resume_identity(
                current,
                {
                    **current,
                    "runtime": {"sha256": "runtime-b"},
                },
            )
        with self.assertRaisesRegex(ValueError, "run identity"):
            _validate_gpt2_resume_identity(
                current,
                {
                    **current,
                    "protocol_sha256": "protocol-b",
                },
            )

    def test_exact_arm_has_all_layers_and_post_projection_boundary(self):
        torch.manual_seed(17)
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

        result = evaluate_encoded_sample(
            model,
            encoded,
            [
                {
                    "budget": 512,
                    "config_sha256": "c" * 64,
                    "lut_sha256": "l" * 64,
                    "evaluator": ExactErfEvaluator(),
                }
            ],
        )

        arm = result["arms"]["512"]
        self.assertEqual(len(arm["layers"]), 2)
        self.assertEqual(set(arm["layers"][0]), set(GPT2_BOUNDARIES))
        for layer in arm["layers"]:
            for boundary in GPT2_BOUNDARIES:
                self.assertEqual(layer[boundary]["rmse"], 0.0)
        self.assertEqual(arm["logits"]["rmse"], 0.0)
        self.assertEqual(arm["kl_sum"], 0.0)
        self.assertTrue(arm["last_token_top1_match"])
        self.assertEqual(
            arm["top10_overlap_sum"],
            arm["top10_overlap_count"],
        )
        self.assertIn("native_tanh_sensitivity", result)
        native = result["native_tanh_sensitivity"]
        self.assertEqual(len(native["layers"]), 2)
        self.assertEqual(
            set(native["layers"][0]), set(GPT2_BOUNDARIES)
        )
        for layer in native["layers"]:
            for boundary in GPT2_BOUNDARIES:
                self.assertIn("relative_l2", layer[boundary])
                self.assertIn("cosine_similarity", layer[boundary])
        self.assertIn("relative_l2", native["logits"])
        self.assertIn("cosine_similarity", native["logits"])

    def test_lambada_exact_arm_uses_every_target_token(self):
        torch.manual_seed(21)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=31,
                n_positions=16,
                n_ctx=16,
                n_embd=12,
                n_layer=1,
                n_head=2,
                activation_function="gelu_new",
                use_cache=False,
                bos_token_id=1,
                eos_token_id=2,
            )
        ).eval()
        encoded = {"input_ids": torch.tensor([[1, 4, 8, 6, 7]])}
        result = evaluate_lambada_encoded_sample(
            model,
            encoded,
            [6, 7],
            [
                {
                    "budget": 512,
                    "evaluator": ExactErfEvaluator(),
                }
            ],
        )
        self.assertEqual(result["target_token_ids"], [6, 7])
        self.assertEqual(
            result["arms"]["512"]["exact_match"],
            result["baseline_exact_match"],
        )


if __name__ == "__main__":
    unittest.main()
