from __future__ import annotations

import importlib.util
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
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAPTURE_COMMAND = (
    PROJECT_ROOT
    / "python_pipeline"
    / "formal"
    / "collect_llama_silu_inputs.py"
)


def load_capture_module():
    spec = importlib.util.spec_from_file_location(
        "collect_llama_silu_inputs",
        CAPTURE_COMMAND,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class LlamaSiluCaptureCommandTests(unittest.TestCase):
    def _write_fixture(self, root: Path, layers=2):
        torch.manual_seed(7)
        config = LlamaConfig(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = LlamaForCausalLM(config).eval()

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
        dataset_path = root / "wiki.test.raw"
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(tokenizer_path)
        dataset_path.write_text(
            "\nalpha beta\n   \ngamma alpha beta\n",
            encoding="utf-8",
        )
        return model, tokenizer, model_path, tokenizer_path, dataset_path

    def _scan(self, root: Path, layers=2):
        _, _, model_path, tokenizer_path, dataset_path = self._write_fixture(
            root,
            layers=layers,
        )
        scan_path = root / "scan.json"
        result = subprocess.run(
            [
                sys.executable,
                str(CAPTURE_COMMAND),
                "scan",
                "--model",
                str(model_path),
                "--tokenizer",
                str(tokenizer_path),
                "--dataset-file",
                str(dataset_path),
                "--max-length",
                "16",
                "--device",
                "cpu",
                "--seed",
                "7",
                "--output",
                str(scan_path),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return scan_path, json.loads(scan_path.read_text(encoding="utf-8"))

    def test_scan_records_gate_projection_output_before_silu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer, _, _, _ = self._write_fixture(root, layers=1)
            encoded = tokenizer("alpha beta", return_tensors="pt")
            captured = {}

            def remember_gate_projection(_module, _inputs, output):
                captured["values"] = output.detach().cpu().float()

            handle = (
                model.model.layers[0]
                .mlp.gate_proj.register_forward_hook(
                    remember_gate_projection
                )
            )
            try:
                with torch.no_grad():
                    model(**encoded)
            finally:
                handle.remove()

            scan_path = root / "scan.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(CAPTURE_COMMAND),
                    "scan",
                    "--model",
                    str(root / "model"),
                    "--tokenizer",
                    str(root / "tokenizer"),
                    "--dataset-file",
                    str(root / "wiki.test.raw"),
                    "--max-samples",
                    "1",
                    "--device",
                    "cpu",
                    "--output",
                    str(scan_path),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            scan = json.loads(scan_path.read_text(encoding="utf-8"))
            observation = scan["sample_layer_records"][0]
            expected = captured["values"]
            self.assertAlmostEqual(
                observation["min"],
                float(expected.min().item()),
            )
            self.assertAlmostEqual(
                observation["max"],
                float(expected.max().item()),
            )
            self.assertEqual(
                observation["hook_location"],
                "model.layers[0].mlp.gate_proj output (pre-SiLU)",
            )

    def test_scan_visits_every_layer_and_records_aggregation_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            _, scan = self._scan(Path(directory), layers=2)

            records = scan["sample_layer_records"]
            self.assertEqual(len(records), 4)
            self.assertEqual(
                [(r["filtered_sample_index"], r["layer_index"]) for r in records],
                [(0, 0), (0, 1), (1, 0), (1, 1)],
            )
            self.assertEqual(
                scan["global_extrema"]["minimum"],
                min(record["min"] for record in records),
            )
            self.assertEqual(
                scan["global_extrema"]["maximum"],
                max(record["max"] for record in records),
            )
            for record in records:
                self.assertAlmostEqual(
                    record["range"],
                    record["max"] - record["min"],
                )
                self.assertEqual(record["saved_dtype"], "float32")
                self.assertEqual(record["tensor_shape"][-1], 16)

            widest = max(records, key=lambda record: record["range"])
            self.assertEqual(
                scan["selection"]["filtered_sample_index"],
                widest["filtered_sample_index"],
            )
            self.assertEqual(
                scan["selection"]["layer_index"],
                widest["layer_index"],
            )
            self.assertEqual(scan["dataset"]["usable_sample_count"], 2)
            self.assertEqual(scan["dataset"]["scanned_sample_count"], 2)
            self.assertEqual(
                [sample["source_line_index"] for sample in scan["samples"]],
                [1, 3],
            )
            self.assertIn("token_ids", scan["samples"][0])
            self.assertIn("attention_mask", scan["samples"][0])
            self.assertIn("config_sha256", scan["model"])
            self.assertIn("python", scan["environment"])

    def test_widest_range_tie_breaks_by_sample_then_layer(self):
        module = load_capture_module()
        records = [
            {
                "filtered_sample_index": 1,
                "layer_index": 0,
                "range": 2.0,
            },
            {
                "filtered_sample_index": 0,
                "layer_index": 1,
                "range": 2.0,
            },
            {
                "filtered_sample_index": 0,
                "layer_index": 0,
                "range": 2.0,
            },
        ]

        selected = module.select_widest_record(records)

        self.assertEqual(
            (selected["filtered_sample_index"], selected["layer_index"]),
            (0, 0),
        )

    def test_tokenizer_revision_falls_back_to_same_model_revision(self):
        module = load_capture_module()
        model = SimpleNamespace(
            config=SimpleNamespace(
                _commit_hash="model-commit",
                to_dict=lambda: {"model_type": "llama"},
            )
        )
        tokenizer = SimpleNamespace(init_kwargs={})

        metadata = module._model_metadata(
            "model-id",
            "model-id",
            model,
            tokenizer,
        )

        self.assertEqual(
            metadata["tokenizer_resolved_revision"],
            "model-commit",
        )
        self.assertEqual(
            metadata["tokenizer_revision_source"],
            "model revision fallback (same repository)",
        )

    def test_extract_replays_selection_and_preserves_float32_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scan_path, scan = self._scan(root, layers=2)
            output_path = root / "input.npy"
            metadata_path = root / "input.metadata.json"

            result = subprocess.run(
                [
                    sys.executable,
                    str(CAPTURE_COMMAND),
                    "extract",
                    "--scan",
                    str(scan_path),
                    "--output",
                    str(output_path),
                    "--metadata-output",
                    str(metadata_path),
                    "--device",
                    "cpu",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            values = np.load(output_path)
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
            selection = scan["selection"]
            self.assertEqual(values.dtype, np.float32)
            self.assertEqual(values.ndim, 1)
            self.assertEqual(
                values.size,
                int(np.prod(metadata["original_tensor_shape"])),
            )
            self.assertEqual(
                metadata["selected_layer_index"],
                selection["layer_index"],
            )
            self.assertAlmostEqual(
                float(values.min()),
                selection["min"],
            )
            self.assertAlmostEqual(
                float(values.max()),
                selection["max"],
            )
            self.assertTrue(metadata["extrema_validation"]["passed"])
            self.assertIn("input_sha256", metadata)
            self.assertIn("scan_sha256", metadata)


if __name__ == "__main__":
    unittest.main()
