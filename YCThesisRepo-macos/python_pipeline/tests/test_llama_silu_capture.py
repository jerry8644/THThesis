from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAPTURE_COMMAND = PROJECT_ROOT / "python_pipeline" / "formal" / "collect_llama_silu_inputs.py"


class LlamaSiluCaptureCommandTests(unittest.TestCase):
    def test_scan_records_gate_projection_output_before_silu(self):
        torch.manual_seed(7)
        config = LlamaConfig(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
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

        captured: dict[str, torch.Tensor] = {}

        def remember_gate_projection(_module, _inputs, output):
            captured["values"] = output.detach().cpu().float()

        handle = model.model.layers[0].mlp.gate_proj.register_forward_hook(
            remember_gate_projection
        )
        try:
            encoded = tokenizer("alpha beta", return_tensors="pt")
            with torch.no_grad():
                model(**encoded)
        finally:
            handle.remove()

        expected_min = float(captured["values"].min().item())
        expected_max = float(captured["values"].max().item())

        with tempfile.TemporaryDirectory() as directory:
            temporary_root = Path(directory)
            model_path = temporary_root / "model"
            tokenizer_path = temporary_root / "tokenizer"
            dataset_path = temporary_root / "dataset.txt"
            scan_path = temporary_root / "scan.json"
            model.save_pretrained(model_path)
            tokenizer.save_pretrained(tokenizer_path)
            dataset_path.write_text("alpha beta\n", encoding="utf-8")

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
                    "--max-samples",
                    "1",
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
            scan = json.loads(scan_path.read_text(encoding="utf-8"))
            observation = scan["sample_layer_records"][0]
            self.assertAlmostEqual(observation["min"], expected_min)
            self.assertAlmostEqual(observation["max"], expected_max)


if __name__ == "__main__":
    unittest.main()
