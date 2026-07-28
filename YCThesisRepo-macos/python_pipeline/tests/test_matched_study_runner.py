from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from python_pipeline.formal.budget_frontier import run_budget_frontier
from python_pipeline.formal.matched_study_protocol import validate_protocol
from python_pipeline.formal.run_matched_hermite_study import (
    STAGE_IMPLEMENTATIONS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMAND = (
    PROJECT_ROOT
    / "python_pipeline"
    / "formal"
    / "run_matched_hermite_study.py"
)


def fixture_protocol() -> dict:
    return {
        "schema_version": "matched-hermite-study-protocol-v1",
        "study_id": "fixture-matched-study",
        "stages": ["prepare"],
        "budgets": [512, 8192, 32768],
        "model_precision": "fp32",
        "max_length": 64,
        "models": {
            "gpt2": {"model": "fixture-gpt2", "tokenizer": "fixture-gpt2"},
            "llama2": {
                "model": "fixture-llama",
                "tokenizer": "fixture-llama",
            },
        },
        "corpora": {
            "wikitext2": {"manifest": "fixture-wikitext.json"},
            "lambada1000": {"manifest": "fixture-lambada.json"},
            "ptb1000": {"manifest": "fixture-ptb.json"},
        },
        "controlled_activation": {
            "domain": [-128, 128],
            "grid_points": 1048576,
        },
        "factorial_mlp": {
            "seeds": [2026072800],
            "input_count": 2,
        },
        "proof_cost": {"layout": "packed4", "warm_repetitions": 5},
    }


class MatchedStudyRunnerCommandTests(unittest.TestCase):
    def test_prepare_identity_covers_every_declared_stage_implementation(self):
        prepare_files = set(STAGE_IMPLEMENTATIONS["prepare"])
        all_files = {
            relative
            for values in STAGE_IMPLEMENTATIONS.values()
            for relative in values
        }
        self.assertTrue(all_files.issubset(prepare_files))

    def test_budget_frontier_treats_ppl_decrease_as_quality_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            (output_dir / "controlled_activation").mkdir()
            (output_dir / "model_evaluation").mkdir()
            (output_dir / "proof_cost").mkdir()
            (output_dir / "controlled_activation" / "summary.json").write_text(
                json.dumps(
                    {
                        "activations": {
                            activation: {
                                "budgets": {
                                    "512": {
                                        "errors": {
                                            "total": {"rmse": 0.01}
                                        }
                                    }
                                }
                            }
                            for activation in ("gelu_erf", "silu")
                        }
                    }
                ),
                encoding="utf-8",
            )
            (output_dir / "model_evaluation" / "summary.json").write_text(
                json.dumps(
                    {
                        "cells": [
                            {
                                "model": "gpt2",
                                "budget": 512,
                                "relative_perplexity_change": -0.0024,
                                "last_token_top1_agreement": 0.99,
                                "propagation_gains": {},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (output_dir / "proof_cost" / "summary.json").write_text(
                json.dumps(
                    {
                        "aggregates": {
                            f"{activation}|512": {
                                "warm_prove_median_seconds": 1.0,
                                "warm_peak_rss_median_bytes": 1,
                                "proof_bytes_median": 1,
                            }
                            for activation in ("gelu_erf", "silu")
                        }
                    }
                ),
                encoding="utf-8",
            )

            run_budget_frontier(
                {"budgets": [512]},
                "quality-gate-fixture",
                output_dir,
            )

            summary = json.loads(
                (
                    output_dir / "budget_frontier" / "summary.json"
                ).read_text(encoding="utf-8")
            )
            self.assertTrue(
                summary["rows"][0][
                    "all_model_cells_pass_stability_gate"
                ]
            )
            self.assertEqual(
                summary["rows"][0][
                    "maximum_relative_perplexity_increase"
                ],
                0.0,
            )
            self.assertEqual(
                summary["recommendations"]["smallest_stable_budget"],
                512,
            )
            self.assertEqual(
                summary["rows"][0]["model_pass_counts"],
                {"gpt2": {"passed": 1, "total": 1}},
            )
            self.assertTrue(
                summary["model_quality_gate"][
                    "relative_perplexity_change_is_signed"
                ]
            )

    def test_production_protocol_requires_complete_signed_sources(self):
        protocol = fixture_protocol()
        for model in protocol["models"].values():
            model["model_revision"] = "revision"
            model["tokenizer_revision"] = "revision"
        for corpus in protocol["corpora"].values():
            corpus["manifest_sha256"] = "manifest"
        protocol["metrics"] = {
            "kl_precision": "fp64",
            "nll_aggregation": "token_weighted",
        }
        protocol["model_evaluation"] = {
            "llama_sources": {
                corpus: f"{corpus}/summary.json"
                for corpus in protocol["corpora"]
            },
            "signed_activation_sources": {
                "wikitext2": "wikitext2/signed.json"
            },
        }

        with self.assertRaisesRegex(
            ValueError, "signed activation sources"
        ):
            validate_protocol(protocol)

    def test_prepare_is_deterministic_and_rejects_identity_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol_path = root / "protocol.json"
            output_dir = root / "results"
            protocol_path.write_text(
                json.dumps(fixture_protocol()),
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(COMMAND),
                "--protocol",
                str(protocol_path),
                "--output-dir",
                str(output_dir),
                "--stage",
                "prepare",
            ]

            first = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            status = json.loads(
                (output_dir / "stage_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["stages"]["prepare"]["status"], "complete")
            self.assertTrue(status["protocol_sha256"])
            self.assertTrue((output_dir / "protocol.json").is_file())
            self.assertTrue((output_dir / "provenance.json").is_file())
            before = (output_dir / "stage_status.json").read_bytes()

            resumed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertIn("[Resume] prepare already complete", resumed.stdout)
            self.assertEqual(
                (output_dir / "stage_status.json").read_bytes(),
                before,
            )

            changed = fixture_protocol()
            changed["study_id"] = "another-valid-study"
            protocol_path.write_text(
                json.dumps(changed),
                encoding="utf-8",
            )
            rejected = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("protocol identity mismatch", rejected.stderr)

    def test_controlled_activation_stage_compares_both_functions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = fixture_protocol()
            protocol["stages"] = ["prepare", "controlled_activation"]
            protocol["controlled_activation"]["grid_points"] = 257
            protocol_path = root / "protocol.json"
            output_dir = root / "results"
            protocol_path.write_text(
                json.dumps(protocol),
                encoding="utf-8",
            )
            base_command = [
                sys.executable,
                str(COMMAND),
                "--protocol",
                str(protocol_path),
                "--output-dir",
                str(output_dir),
            ]
            prepared = subprocess.run(
                [*base_command, "--stage", "prepare"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(prepared.returncode, 0, prepared.stderr)

            compared = subprocess.run(
                [*base_command, "--stage", "controlled_activation"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(compared.returncode, 0, compared.stderr)
            summary_path = (
                output_dir / "controlled_activation" / "summary.json"
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["shared_grid"]["minimum"], -128.0)
            self.assertLess(summary["shared_grid"]["maximum"], 128.0)
            self.assertEqual(
                sorted(summary["activations"]),
                ["gelu_erf", "silu"],
            )
            for activation in summary["activations"].values():
                self.assertEqual(
                    sorted(activation["budgets"]),
                    ["32768", "512", "8192"],
                )
                for arm in activation["budgets"].values():
                    self.assertEqual(
                        sorted(arm["errors"]),
                        ["fixed_point", "interpolation", "total"],
                    )
                    self.assertEqual(arm["sample_count"], 257 + arm["budget"])
                    self.assertTrue(arm["config_sha256"])
                    self.assertTrue(arm["lut_sha256"])
                    self.assertGreaterEqual(arm["generation_seconds"], 0.0)
                    self.assertEqual(
                        len(arm["error_by_input_bin"]["total"]),
                        64,
                    )
                    self.assertGreaterEqual(
                        arm["errors"]["total"]["reference_rms"],
                        0.0,
                    )
            before = summary_path.read_bytes()
            resumed = subprocess.run(
                [*base_command, "--stage", "controlled_activation"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertIn(
                "[Resume] controlled_activation already complete",
                resumed.stdout,
            )
            self.assertEqual(summary_path.read_bytes(), before)
            summary_path.write_text("{}\n", encoding="utf-8")
            corrupted = subprocess.run(
                [*base_command, "--stage", "controlled_activation"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(corrupted.returncode, 0)
            self.assertIn(
                "completed stage identity mismatch",
                corrupted.stderr,
            )

    def test_tiny_protocol_produces_complete_fixture_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = fixture_protocol()
            protocol["stages"] = [
                "prepare",
                "controlled_activation",
                "model_evaluation",
                "factorial_mlp",
                "signed_bias",
                "proof_cost",
                "budget_frontier",
                "assemble",
            ]
            protocol["controlled_activation"]["grid_points"] = 65
            protocol["factorial_mlp"] = {
                "seeds": [7, 11],
                "input_count": 16,
            }
            protocol_path = root / "protocol.json"
            output_dir = root / "results"
            protocol_path.write_text(
                json.dumps(protocol),
                encoding="utf-8",
            )
            base = [
                sys.executable,
                str(COMMAND),
                "--protocol",
                str(protocol_path),
                "--output-dir",
                str(output_dir),
            ]
            for stage in protocol["stages"]:
                completed = subprocess.run(
                    [*base, "--stage", stage],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    f"{stage}\n{completed.stdout}\n{completed.stderr}",
                )

            bundle = json.loads(
                (output_dir / "bundle" / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(bundle["experiment_complete"])
            self.assertEqual(bundle["model_execution_kind"], "fixture")
            self.assertEqual(len(bundle["charts"]), 7)
            self.assertEqual(
                {
                    Path(chart["path"]).name
                    for chart in bundle["charts"]
                },
                {
                    "controlled_error_by_x.svg",
                    "model_quality.svg",
                    "layerwise_relative_l2_heatmap.svg",
                    "factorial_interaction.svg",
                    "up_branch_sensitivity.svg",
                    "signed_delta_nll_distribution.svg",
                    "quality_proof_pareto.svg",
                },
            )
            for chart in bundle["charts"]:
                self.assertTrue((output_dir / chart["path"]).is_file())
                self.assertTrue((output_dir / chart["source"]).is_file())
            self.assertTrue(
                (output_dir / "bundle" / "REPORT.zh-TW.md").is_file()
            )
            self.assertTrue(
                (
                    output_dir
                    / "bundle"
                    / "charts"
                    / "controlled_rmse.source.csv"
                ).is_file()
            )
            for name in ("model_quality", "proof_cost"):
                self.assertTrue(
                    (
                        output_dir
                        / "bundle"
                        / "charts"
                        / f"{name}.svg"
                    ).is_file()
                )
                self.assertTrue(
                    (
                        output_dir
                        / "bundle"
                        / "charts"
                        / f"{name}.source.csv"
                    ).is_file()
                )


if __name__ == "__main__":
    unittest.main()
