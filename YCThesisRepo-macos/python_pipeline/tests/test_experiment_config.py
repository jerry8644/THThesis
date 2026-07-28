from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from python_pipeline.formal.archive_silu_experiment import (
    sha256_file,
    verify_hash,
)
from python_pipeline.formal.derive_silu_experiment import (
    build_silu_config,
    smallest_symmetric_power_of_two,
)
from python_pipeline.formal.zk_activation_config import (
    UINT64_MAX,
    load_zk_activation_config,
    validate_activation_config,
)
from python_pipeline.formal.zk_gelu_config import load_zk_gelu_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def scan_fixture(minimum=-33.25, maximum=65.0):
    return {
        "schema_version": "llama-silu-scan-v1",
        "model": {"id": "meta-llama/Llama-2-7b-hf"},
        "dataset": {
            "id": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "split": "test",
        },
        "global_extrema": {"minimum": minimum, "maximum": maximum},
        "selection": {
            "filtered_sample_index": 7,
            "source_line_index": 11,
            "layer_index": 3,
            "flattened_count": 176,
        },
    }


class SiluExperimentDerivationTests(unittest.TestCase):
    def test_domain_rounds_asymmetric_extrema_outward(self):
        self.assertEqual(
            smallest_symmetric_power_of_two(-33.25, 65.0),
            128,
        )

    def test_domain_does_not_expand_an_exact_power_of_two_boundary(self):
        self.assertEqual(
            smallest_symmetric_power_of_two(-64.0, 12.0),
            64,
        )

    def test_domain_expands_an_exact_positive_upper_boundary(self):
        self.assertEqual(
            smallest_symmetric_power_of_two(-12.0, 64.0),
            128,
        )

    def test_canonical_scale_equations_are_exact(self):
        config = build_silu_config(
            scan_fixture(),
            experiment_id="fixture",
            input_path="canonical_experiments/fixture/input.npy",
            experiment_dir="canonical_experiments/fixture",
        )

        self.assertEqual(config["input_range"], [-128, 128])
        self.assertEqual(config["budget"], 32768)
        self.assertEqual(config["layout"], "packed4")
        self.assertEqual(config["scale_in"], 32768**2 // 256)
        self.assertEqual(config["scale_step"], 32768)
        self.assertEqual(config["scale_coeff"], 32768**2)
        self.assertEqual(config["bias"], 128 * config["scale_in"])
        self.assertEqual(
            config["step_size"],
            config["scale_step"] / config["scale_in"],
        )
        self.assertEqual(
            config["derivation"]["observed_global_extrema"],
            {"minimum": -33.25, "maximum": 65.0},
        )
        self.assertEqual(
            validate_activation_config(config)["target_activation"],
            "silu",
        )

    def test_uint64_guard_rejects_step_fourth_power_overflow(self):
        config = build_silu_config(
            scan_fixture(-1.0, 1.0),
            experiment_id="overflow",
            input_path="input.npy",
            experiment_dir="canonical_experiments/overflow",
        )
        config["scale_step"] = 65536
        config["budget"] = 65536
        width = config["input_range"][1] - config["input_range"][0]
        radius = config["input_range"][1]
        config["scale_in"] = 65536**2 // width
        config["scale_coeff"] = 65536**2
        config["bias"] = radius * config["scale_in"]
        config["step_size"] = config["scale_step"] / config["scale_in"]

        self.assertGreater(config["scale_step"] ** 4, UINT64_MAX)
        with self.assertRaisesRegex(ValueError, r"scale_step\^4"):
            validate_activation_config(config)

    def test_three_evaluation_budgets_share_one_derived_domain(self):
        configs = [
            build_silu_config(
                scan_fixture(),
                experiment_id=f"fixture-{budget}",
                input_path="input.npy",
                experiment_dir=f"canonical_experiments/fixture-{budget}",
                budget=budget,
                sample_count=123,
            )
            for budget in (512, 8192, 32768)
        ]

        self.assertEqual(
            [config["budget"] for config in configs],
            [512, 8192, 32768],
        )
        self.assertEqual(
            {tuple(config["input_range"]) for config in configs},
            {(-128, 128)},
        )
        self.assertEqual(
            [config["sample_count"] for config in configs],
            [123, 123, 123],
        )

    def test_malformed_canonical_configs_are_rejected(self):
        config = build_silu_config(
            scan_fixture(),
            experiment_id="malformed",
            input_path="input.npy",
            experiment_dir="canonical_experiments/malformed",
        )

        cases = [
            ("activation", "gelu_erf", "different activations"),
            ("approximation", "linear", "cubic_hermite"),
            ("input_range", [-128, 64], "symmetric"),
            ("scale_coeff", 17, "scale_coeff"),
            ("layout", "unpacked", "packed4"),
        ]
        for field, value, message in cases:
            with self.subTest(field=field):
                malformed = dict(config)
                malformed[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_activation_config(malformed)

    def test_loader_accepts_bom_and_legacy_gelu_config(self):
        legacy_path = (
            PROJECT_ROOT
            / "canonical_experiments"
            / "extreme_wikitext2_sample120_layer2_hermite_erf_budget32768"
            / "config.wsl.json"
        )

        generic = load_zk_activation_config(legacy_path)
        compatibility = load_zk_gelu_config(legacy_path)

        self.assertEqual(generic["budget"], 32768)
        self.assertEqual(generic["layout"], "packed4")
        self.assertEqual(generic["target_activation"], "gelu_erf")
        self.assertEqual(compatibility, generic)

    def test_loader_accepts_bare_gelu_smoke_config_without_new_paths(self):
        legacy_path = PROJECT_ROOT / "macos" / "configs" / "budget512-smoke.json"

        config = load_zk_activation_config(legacy_path)

        self.assertEqual(config["target_activation"], "gelu_tanh")
        self.assertEqual(config["activation"], "gelu")
        self.assertEqual(config["budget"], 512)
        self.assertEqual(config["layout"], "packed4")
        self.assertNotIn("input_path", config)
        self.assertNotIn("approximation_metadata_path", config)

    def test_loader_rejects_missing_artifact_path(self):
        config = build_silu_config(
            scan_fixture(),
            experiment_id="missing-path",
            input_path="input.npy",
            experiment_dir="canonical_experiments/missing-path",
        )
        del config["witness_path"]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "witness_path"):
                load_zk_activation_config(path)

    def test_archive_hash_guard_rejects_a_changed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proof.bin"
            path.write_bytes(b"original proof")
            expected = sha256_file(path)
            self.assertEqual(
                verify_hash(path, expected, "proof"),
                expected,
            )

            path.write_bytes(b"changed proof")
            with self.assertRaisesRegex(ValueError, "proof SHA-256 mismatch"):
                verify_hash(path, expected, "proof")


if __name__ == "__main__":
    unittest.main()
