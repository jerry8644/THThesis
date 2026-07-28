from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM
from transformers import PreTrainedTokenizerFast

from python_pipeline.formal.activation_spec import resolve_activation
from python_pipeline.formal.assemble_silu_swiglu_result_bundle import (
    _frontier,
    _proof_costs,
    _validate_local_proof_artifacts,
    _validate_proof_family_binding,
    _validate_recomputed_summary,
    _validated_execution,
)
from python_pipeline.formal.evaluation_manifests import (
    build_wikitext_manifest,
    write_manifest,
)
from python_pipeline.formal.evaluation_metrics import (
    BOUNDARY_NAMES,
    LAYER_BOUNDARY_NAMES,
    empty_error_state,
)
from python_pipeline.formal.evaluate_llama_swiglu import (
    _load_execution_checkpoint,
    _merge_execution_checkpoint,
    _run_batched_lambada_task,
    _run_lambada_task,
    _validate_evaluator_matrix,
)
from python_pipeline.formal.gen_activation_params import generate_lut
from python_pipeline.formal.model_evaluation_results import (
    _mean_kl_divergence,
    aggregate_records,
    finish_record,
)
from python_pipeline.formal.research_result_invariance import (
    research_result_digest,
)
from python_pipeline.formal.zk_activation_config import (
    validate_activation_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMAND = (
    PROJECT_ROOT
    / "python_pipeline"
    / "formal"
    / "evaluate_llama_swiglu.py"
)


class LlamaSwiGLUMetricTests(unittest.TestCase):
    def test_ppl_quality_gate_only_rejects_increases_over_threshold(self):
        def error_state() -> dict:
            state = empty_error_state()
            state["count"] = 1
            return state

        layer_boundaries = {
            name: error_state() for name in LAYER_BOUNDARY_NAMES
        }
        boundaries = {
            name: error_state() for name in BOUNDARY_NAMES
        }
        relative_changes = {
            "512": -0.24,
            "8192": 0.05,
            "32768": 0.15,
            "65536": 0.05,
        }
        baseline_nll = 1.0
        arms = {}
        for budget, relative_change_percent in relative_changes.items():
            patched_nll = baseline_nll + np.log1p(
                relative_change_percent / 100.0
            )
            arms[budget] = {
                "config_sha256": f"config-{budget}",
                "lut_sha256": f"lut-{budget}",
                "loss_sum": patched_nll,
                "label_count": 1,
                "runtime_seconds": 1.0,
                "peak_rss_bytes": 1,
                "boundaries": boundaries,
                "layer_boundaries": {"0": layer_boundaries},
                "last_token_top1_match": budget != "65536",
                "kl_count": 1,
                "kl_sum": 0.0,
                "kl_max": 0.0,
                "last_token_kl": 0.0,
                "kl_raw_minimum": 0.0,
                "kl_negative_roundoff_count": 0,
                "top10_overlap_count": 1,
                "top10_overlap_sum": 1.0,
            }
        record = finish_record(
            {
                "schema_version": "silu-swiglu-sample-v2",
                "experiment_sha256": "quality-gate-fixture",
                "identity": {"corpus_id": "fixture"},
                "manifest_index": 0,
                "sample_id": "fixture-0",
                "text_sha256": "text",
                "input_ids": [1, 2],
                "input_ids_sha256": "tokens",
                "token_count": 2,
                "patched_layers": [0],
                "baseline": {
                    "loss_sum": baseline_nll,
                    "label_count": 1,
                    "last_token_top1": 2,
                    "runtime_seconds": 1.0,
                    "peak_rss_bytes": 1,
                },
                "arms": arms,
                "lambada_task": None,
            }
        )
        summary = aggregate_records(
            [record],
            {
                "experiment_sha256": "quality-gate-fixture",
                "corpus_id": "fixture",
                "configs": [
                    {
                        "budget": int(budget),
                        "config_sha256": f"config-{budget}",
                        "lut_sha256": f"lut-{budget}",
                    }
                    for budget in relative_changes
                ],
            },
        )

        self.assertTrue(summary["arms"]["512"]["stability_gate"]["passed"])
        self.assertTrue(summary["arms"]["8192"]["stability_gate"]["passed"])
        self.assertFalse(
            summary["arms"]["32768"]["stability_gate"]["passed"]
        )
        self.assertFalse(
            summary["arms"]["65536"]["stability_gate"]["passed"]
        )

    def test_quality_cost_frontier_uses_ppl_increase_not_magnitude(self):
        changes = {
            "512": (-0.24, -0.10),
            "8192": (0.05, 0.04),
            "32768": (0.01, 0.01),
        }
        corpora = {
            corpus: {
                "summary": {
                    "arms": {
                        budget: {
                            "relative_ppl_change_percent": values[index]
                        }
                        for budget, values in changes.items()
                    }
                }
            }
            for index, corpus in enumerate(("wiki", "lambada"))
        }
        costs = {
            budget: {"total_prover_seconds": cost}
            for budget, cost in zip(
                ("512", "8192", "32768"),
                (1.0, 2.0, 3.0),
                strict=True,
            )
        }

        self.assertEqual(_frontier(corpora, costs), ["512"])

    @staticmethod
    def _proof_matrix() -> dict:
        return {
            "status": "complete",
            "family_sha256": "family-hash",
            "results": [
                {
                    "budget": budget,
                    "status": "complete",
                    "mock_prover": {"succeeded": True, "k": 16},
                    "production_proof": {
                        "sanity_verification_succeeded": True,
                        "timings_ms": {
                            "proof_time_ms": 1000,
                            "total_time_ms": 2000,
                        },
                        "sizes_bytes": {
                            "proof_size_bytes": 10,
                            "params_size_bytes": 20,
                            "vk_size_bytes": 30,
                            "public_instances_size_bytes": 40,
                        },
                    },
                    "independent_verification": {
                        "succeeded": True,
                        "verify_time_ms": 100,
                    },
                    "artifact_hashes": {
                        "config": f"config-{budget}",
                        "lut": f"lut-{budget}",
                        "witness": f"witness-{budget}",
                    },
                }
                for budget in (512, 8192, 32768)
            ],
        }

    def test_negative_kl_cannot_be_hidden_during_aggregation(self):
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            _mean_kl_divergence(-1e-9, 10)
        with self.assertRaisesRegex(ValueError, "positive"):
            _mean_kl_divergence(0.0, 0)

    def test_evaluator_matrix_requires_one_shared_domain(self):
        entries = [
            {
                "budget": budget,
                "domain": [-4, 4],
                "scale_in": budget**2 // 8,
                "scale_step": budget,
                "scale_coeff": budget**2,
                "bias": 4 * (budget**2 // 8),
            }
            for budget in (512, 8192, 32768)
        ]
        _validate_evaluator_matrix(entries)
        entries[-1]["domain"] = [-8, 8]
        with self.assertRaisesRegex(ValueError, "share one input domain"):
            _validate_evaluator_matrix(entries)

    def test_batched_lambada_task_preserves_results_with_one_forward(self):
        class ToyTokenizer:
            truncation_side = "right"

            def __call__(
                self,
                text,
                *,
                return_tensors=None,
                truncation=False,
                max_length=None,
                add_special_tokens=True,
            ):
                ids = (
                    [4, 5, 6]
                    if text == "alpha beta gamma"
                    else [6]
                )
                if truncation and max_length is not None:
                    ids = (
                        ids[-max_length:]
                        if self.truncation_side == "left"
                        else ids[:max_length]
                    )
                if return_tensors == "pt":
                    tensor = torch.tensor([ids])
                    return {
                        "input_ids": tensor,
                        "attention_mask": torch.ones_like(tensor),
                    }
                return {"input_ids": ids}

        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                activation = torch.nn.SiLU()
                self.model = SimpleNamespace(
                    layers=[
                        SimpleNamespace(
                            mlp=SimpleNamespace(act_fn=activation)
                        )
                    ]
                )
                self.forward_calls = 0

            def forward(self, input_ids, attention_mask, use_cache):
                del attention_mask, use_cache
                self.forward_calls += 1
                activated = self.model.layers[0].mlp.act_fn(
                    input_ids.to(torch.float32).unsqueeze(-1)
                )
                logits = torch.zeros(
                    (*input_ids.shape, 9),
                    dtype=torch.float32,
                )
                logits[:, :-1].scatter_(
                    2,
                    input_ids[:, 1:].unsqueeze(-1),
                    10.0 + activated[:, :-1],
                )
                return SimpleNamespace(logits=logits)

        class IdentityEvaluator:
            def evaluate_model(self, values):
                return SimpleNamespace(
                    output=np.asarray(values, dtype=np.float32)
                )

        entries = [
            {"budget": budget, "evaluator": IdentityEvaluator()}
            for budget in (512, 8192, 32768)
        ]
        kwargs = {
            "model": ToyModel(),
            "tokenizer": ToyTokenizer(),
            "sample": {
                "text": "alpha beta gamma",
                "target": "gamma",
            },
            "evaluator_entries": entries,
            "max_length": 64,
            "device": torch.device("cpu"),
            "activation_path": "model",
        }

        sequential = _run_lambada_task(**kwargs)
        self.assertEqual(kwargs["model"].forward_calls, 4)
        kwargs["model"].forward_calls = 0
        batched = _run_batched_lambada_task(**kwargs)

        self.assertEqual(kwargs["model"].forward_calls, 1)
        self.assertEqual(
            sequential["baseline"]["exact_match"],
            batched["baseline"]["exact_match"],
        )
        self.assertEqual(
            {
                budget: arm["exact_match"]
                for budget, arm in sequential["arms"].items()
            },
            {
                budget: arm["exact_match"]
                for budget, arm in batched["arms"].items()
            },
        )

    def test_execution_checkpoint_accumulates_resume_segments(self):
        first = _merge_execution_checkpoint(
            None,
            formal_run_sha256="formal-run",
            wall_time_seconds=12.5,
            setup_and_warmup_seconds=2.0,
            peak_rss=100,
            peak_rss_unit="bytes",
        )
        resumed = _merge_execution_checkpoint(
            first,
            formal_run_sha256="formal-run",
            wall_time_seconds=3.25,
            setup_and_warmup_seconds=0.0,
            peak_rss=120,
            peak_rss_unit="bytes",
        )

        self.assertEqual(resumed["wall_time_seconds"], 15.75)
        self.assertEqual(resumed["setup_and_warmup_seconds"], 2.0)
        self.assertEqual(resumed["peak_rss"], 120)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution_checkpoint.json"
            path.write_text(json.dumps(resumed), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "checkpoint identity mismatch",
            ):
                _load_execution_checkpoint(
                    path,
                    formal_run_sha256="different-run",
                    peak_rss_unit="bytes",
                )

    def test_final_bundle_requires_model_runtime_and_memory(self):
        execution = _validated_execution(
            {
                "execution": {
                    "wall_time_seconds": 12.5,
                    "peak_rss": 1024,
                    "peak_rss_unit": "bytes",
                }
            }
        )
        self.assertEqual(execution["peak_rss_bytes"], 1024)
        with self.assertRaisesRegex(ValueError, "missing execution"):
            _validated_execution({})

    def test_final_bundle_rejects_summary_not_derived_from_records(self):
        expected = {"sample_count": 2, "arms": {"512": {"passed": True}}}
        _validate_recomputed_summary(
            {**expected, "execution": {"wall_time_seconds": 1.0}},
            expected,
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            _validate_recomputed_summary(
                {"sample_count": 2, "arms": {"512": {"passed": False}}},
                expected,
            )

    def test_final_bundle_rejects_failed_or_unbound_proofs(self):
        proof_matrix = self._proof_matrix()
        _proof_costs(proof_matrix)
        proof_matrix["results"][0]["mock_prover"]["succeeded"] = False
        with self.assertRaisesRegex(ValueError, "MockProver"):
            _proof_costs(proof_matrix)

        proof_matrix = self._proof_matrix()
        family = {
            "experiments": [
                {
                    "budget": budget,
                    "config_sha256": f"config-{budget}",
                    "lut_sha256": f"lut-{budget}",
                    "witness_sha256": f"witness-{budget}",
                }
                for budget in (512, 8192, 32768)
            ]
        }
        _validate_proof_family_binding(
            family,
            "family-hash",
            proof_matrix,
        )
        proof_matrix["family_sha256"] = "another-family"
        with self.assertRaisesRegex(ValueError, "not bound"):
            _validate_proof_family_binding(
                family,
                "family-hash",
                proof_matrix,
            )

    def test_final_bundle_rejects_missing_local_proof_artifacts(self):
        proof_matrix = self._proof_matrix()
        family = {
            "experiments": [
                {
                    "budget": budget,
                    "experiment_dir": f"budget-{budget}",
                    "config_path": f"budget-{budget}/config.json",
                }
                for budget in (512, 8192, 32768)
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "missing proof artifacts"):
                _validate_local_proof_artifacts(
                    Path(directory),
                    family,
                    proof_matrix,
                )


class LlamaSwiGLUEvaluationCommandTests(unittest.TestCase):
    def _write_fixture(
        self,
        root: Path,
        *,
        force_out_of_domain: bool = False,
    ) -> tuple[Path, Path, Path, list[Path]]:
        torch.manual_seed(17)
        config = LlamaConfig(
            vocab_size=9,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = LlamaForCausalLM(config).eval()
        if force_out_of_domain:
            with torch.no_grad():
                for layer in model.model.layers:
                    layer.mlp.gate_proj.weight.fill_(10.0)

        backend = Tokenizer(
            WordLevel(
                {
                    "<pad>": 0,
                    "<bos>": 1,
                    "<eos>": 2,
                    "<unk>": 3,
                    "alpha": 4,
                    "beta": 5,
                    "gamma": 6,
                    "delta": 7,
                },
                unk_token="<unk>",
            )
        )
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            bos_token="<bos>",
            eos_token="<eos>",
            pad_token="<pad>",
            unk_token="<unk>",
        )

        model_path = root / "model"
        tokenizer_path = root / "tokenizer"
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(tokenizer_path)

        source = root / "wiki.test.raw"
        source.write_text(
            "\nalpha beta gamma\n= Heading =\n"
            "delta alpha beta gamma\n",
            encoding="utf-8",
        )
        manifest_path = root / "manifest.json"
        write_manifest(
            manifest_path,
            build_wikitext_manifest(
                source,
                dataset_revision="fixture-revision",
            ),
        )

        config_paths: list[Path] = []
        radius = 1 if force_out_of_domain else 4
        for budget in (512, 8192, 32768):
            experiment = root / f"budget{budget}"
            experiment.mkdir()
            scale_in = budget**2 // (radius * 2)
            activation_config = validate_activation_config(
                {
                    "schema_version": "zk-activation-config-v1",
                    "experiment_id": f"fixture-budget-{budget}",
                    "activation": "silu",
                    "target_activation": "silu",
                    "approximation": "cubic_hermite",
                    "budget": budget,
                    "layout": "packed4",
                    "input_range": [-radius, radius],
                    "scale_in": scale_in,
                    "scale_step": budget,
                    "scale_coeff": budget**2,
                    "bias": radius * scale_in,
                    "lut_path": str(experiment / "lut.json"),
                    "witness_path": str(experiment / "witness.json"),
                    "input_path": str(experiment / "input.npy"),
                    "approximation_metadata_path": str(
                        experiment / "approximation_metadata.json"
                    ),
                }
            )
            config_path = experiment / "config.json"
            lut = generate_lut(
                activation_config,
                resolve_activation("silu", activation_config),
            )
            config_path.write_text(
                json.dumps(activation_config),
                encoding="utf-8",
            )
            (experiment / "lut.json").write_text(
                json.dumps(lut),
                encoding="utf-8",
            )
            config_paths.append(config_path)

        return model_path, tokenizer_path, manifest_path, config_paths

    def _command(
        self,
        root: Path,
        *,
        force_out_of_domain: bool = False,
    ) -> tuple[list[str], Path]:
        model, tokenizer, manifest, configs = self._write_fixture(
            root,
            force_out_of_domain=force_out_of_domain,
        )
        output = root / "results"
        command = [
            sys.executable,
            str(COMMAND),
            "--manifest",
            str(manifest),
            "--model",
            str(model),
            "--tokenizer",
            str(tokenizer),
            "--device",
            "cpu",
            "--output-dir",
            str(output),
            "--progress-every",
            "0",
        ]
        for config in configs:
            command.extend(["--config", str(config)])
        return command, output

    def test_complete_command_patches_all_layers_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, output = self._command(root)

            first = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)

            records = [
                json.loads(line)
                for line in (output / "samples.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(
                    sorted(record["arms"]),
                    ["32768", "512", "8192"],
                )
                self.assertEqual(record["patched_layers"], [0, 1])
                for arm in record["arms"].values():
                    self.assertEqual(
                        sorted(arm["boundaries"]),
                        [
                            "logits",
                            "mlp_output",
                            "silu_accumulated",
                            "silu_local",
                            "swiglu_product",
                        ],
                    )
                    self.assertEqual(
                        arm["layer_boundaries_ref"]["encoding"],
                        "zlib-packed-silu-layer-metrics-v2",
                    )
                    self.assertIn("kl_max", arm)
                    self.assertIn("last_token_kl", arm)
                    self.assertIn("peak_rss_bytes", arm)
                self.assertIn("record_sha256", record)

            summary = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["sample_count"], 2)
            self.assertEqual(
                sorted(summary["arms"]),
                ["32768", "512", "8192"],
            )
            for arm in summary["arms"].values():
                self.assertIn("absolute_nll_change", arm)
                self.assertIn("relative_nll_change_percent", arm)
                self.assertIn("absolute_perplexity_change", arm)
                self.assertIn("relative_ppl_change_percent", arm)
                self.assertEqual(
                    sorted(arm["layer_boundaries"]),
                    ["0", "1"],
                )
                self.assertIn("max_kl_divergence", arm)
                self.assertIn("mean_last_token_kl_divergence", arm)
                self.assertIn("peak_rss_bytes", arm)
            self.assertTrue((output / "report.zh-TW.md").is_file())
            self.assertTrue((output / "comparison.csv").is_file())
            self.assertTrue(
                (output / "charts" / "model_quality.svg").is_file()
            )
            self.assertTrue((output / "artifacts.json").is_file())
            for name in (
                "baseline.jsonl",
                "budget512.jsonl",
                "budget8192.jsonl",
                "budget32768.jsonl",
            ):
                self.assertTrue((output / name).is_file())

            before = (output / "samples.jsonl").read_bytes()
            second = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIn("[Resume] 2/2 samples already complete", second.stdout)
            self.assertEqual(
                (output / "samples.jsonl").read_bytes(),
                before,
            )
            resumed_summary = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resumed_summary["execution"],
                summary["execution"],
            )

    def test_formal_command_requires_eight_workers_and_exact_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, reference = self._command(root)
            reference_run = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                reference_run.returncode,
                0,
                reference_run.stderr,
            )
            accepted_manifest = root / "accepted-reference.json"
            accepted_manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "accepted-research-reference-v1",
                        "reference_id": "fixture-v1",
                        "root": root.as_posix(),
                        "corpora": {
                            "wikitext2": {
                                "relative_path": "results",
                                "sample_count": 2,
                                "research_sha256": research_result_digest(
                                    reference
                                ),
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            candidate = root / "candidate"
            formal = list(command)
            formal[formal.index(str(reference))] = str(candidate)
            formal.extend(
                [
                    "--formal",
                    "--workers",
                    "8",
                    "--accepted-reference",
                    str(accepted_manifest),
                ]
            )

            completed = subprocess.run(
                formal,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            invariance = json.loads(
                (candidate / "invariance_report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(invariance["passed"])
            metadata = json.loads(
                (candidate / "run_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                metadata["formal_run_identity"]["workers"],
                8,
            )
            self.assertIn("formal_run_sha256", metadata)

            wrong_workers = list(formal)
            wrong_workers[wrong_workers.index("8")] = "4"
            rejected = subprocess.run(
                wrong_workers,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(
                "formal evaluation requires --workers 8",
                rejected.stderr,
            )
            witness_compatible = list(formal)
            witness_compatible.extend(
                ["--activation-path", "witness-compatible"]
            )
            rejected_path = subprocess.run(
                witness_compatible,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected_path.returncode, 0)
            self.assertIn(
                "formal evaluation requires --activation-path model",
                rejected_path.stderr,
            )

    def test_corrupt_resume_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, output = self._command(root)
            first = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)

            lines = (output / "samples.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            changed = json.loads(lines[0])
            changed["sample_id"] = "tampered"
            lines[0] = json.dumps(changed)
            (output / "samples.jsonl").write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )

            resumed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn("record_sha256 mismatch", resumed.stderr)

    def test_reordered_resume_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, output = self._command(root)
            first = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)

            records_path = output / "samples.jsonl"
            lines = records_path.read_text(encoding="utf-8").splitlines()
            records_path.write_text(
                "\n".join(reversed(lines)) + "\n",
                encoding="utf-8",
            )

            resumed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn("contiguous manifest prefix", resumed.stderr)

    def test_incomplete_budget_matrix_is_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, _ = self._command(root)
            self.assertEqual(command[-2], "--config")
            incomplete = command[:-2]

            result = subprocess.run(
                incomplete,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "must contain exactly budgets 512, 8192, and 32768",
                result.stderr,
            )

    def test_corrupt_layer_metric_blob_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, output = self._command(root)
            first = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            blob = output / "layer_metrics_budget512.bin"
            contents = bytearray(blob.read_bytes())
            contents[0] ^= 0x01
            blob.write_bytes(contents)

            resumed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn("layer metric payload hash mismatch", resumed.stderr)

    def test_out_of_domain_model_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command, _ = self._command(
                root,
                force_out_of_domain=True,
            )

            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("outside LUT domain", result.stderr)


if __name__ == "__main__":
    unittest.main()
