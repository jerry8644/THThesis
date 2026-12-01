"""Check the reused PPL scorer against a conventional shifted loss."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from run import evaluation


class EvaluationTests(unittest.TestCase):
    def test_window_coverage_including_short_tail(self):
        for length in (2, 1024, 1025, 1536, 1537, 286221):
            spans = list(evaluation.windows(length))
            scored = [p for w in spans for p in range(w.first_target, w.end)]
            self.assertEqual(scored, list(range(1, length)))
            self.assertTrue(all(w.end-w.begin <= 1024 for w in spans))

    def test_scorer_equals_independent_shifted_cross_entropy(self):
        torch.manual_seed(19)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=23, n_positions=16,
            n_embd=12, n_layer=2, n_head=2, attn_pdrop=0, resid_pdrop=0,
            embd_pdrop=0, bos_token_id=0, eos_token_id=0)).double().eval()
        ids = [1, 7, 4, 9, 2, 11, 8, 3, 5, 6, 0, 12, 13, 2, 10, 9, 4]
        spans = list(evaluation.windows(len(ids), context=8, stride=4))
        with tempfile.TemporaryDirectory() as tmp:
            result, top = evaluation.evaluate(model, ids, spans, [], None,
                Path(tmp), 'test', 'cpu')
        losses, expected_top = [], []
        with torch.inference_mode():
            for w in spans:
                inputs = torch.tensor([ids[w.begin:w.end]])
                logits = model(input_ids=inputs, use_cache=False).logits[0, :-1].double()
                targets = inputs[0, 1:]
                per_token = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
                offset = w.first_target-w.begin-1
                losses.extend(per_token[offset:].tolist())
                expected_top.extend(logits[offset:].argmax(-1).tolist())
        self.assertEqual(result['count'], len(ids)-1)
        self.assertAlmostEqual(result['nll_sum'], sum(losses), places=10)
        np.testing.assert_array_equal(top, expected_top)


if __name__ == '__main__':
    unittest.main()
