import math
import os
import unittest
import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from core import BoundedGELU, bounded_add, numpy_bounded_add, directions, windows, conditions, assigned_conditions, condition_id, relative_ppl


class ExperimentTests(unittest.TestCase):
    def test_condition_partitions_cover_every_nonzero_condition_once(self):
        epsilons = [1e-6,1e-5,1e-4,1e-3,1e-2]
        expected = list(conditions(epsilons))[1:]
        for count in (1,2,3):
            partitions = [assigned_conditions(epsilons, index, count) for index in range(count)]
            self.assertTrue(all(part[0] == (0., 'none', None) for part in partitions))
            actual = [condition for part in partitions for condition in part[1:]]
            self.assertEqual(len(actual), len(set(actual)))
            self.assertEqual(set(actual), set(expected))

    def test_native_bitwise_and_exact_audits_match_numpy(self):
        rng = np.random.default_rng(901)
        values = rng.integers(0, 2**32, 20000, dtype=np.uint32).view(np.float32)
        values = values[np.isfinite(values)]
        values = np.concatenate([values, np.array([-1e-30, 1e-30, -1e-40, 1e-40, -0., 0.], np.float32)])
        signs = rng.integers(0, 2, values.shape, dtype=np.int8)*2-1
        previous = os.environ.get('GPT2_BOUNDED_THREADS')
        try:
            for workers in (1, 2, 4, 8):
                os.environ['GPT2_BOUNDED_THREADS'] = str(workers)
                for epsilon in (0., 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 2**-10):
                    for direction in (1, -1, signs):
                        expected, expected_audit = numpy_bounded_add(values, epsilon, direction)
                        actual, actual_audit = bounded_add(values, epsilon, direction)
                        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                        self.assertEqual(actual_audit, expected_audit)
        finally:
            if previous is None:
                os.environ.pop('GPT2_BOUNDED_THREADS', None)
            else:
                os.environ['GPT2_BOUNDED_THREADS'] = previous

    def test_every_target_once_including_tails(self):
        for length in [2, 511, 512, 513, 1023, 1024, 1025, 1536, 1537, 4001]:
            seen = []
            for w in windows(length):
                self.assertLessEqual(w.end-w.begin, 1024)
                self.assertGreater(w.first_target, w.begin)
                seen.extend(range(w.first_target, w.end))
            self.assertEqual(seen, list(range(1, length)))

    def test_bound_against_independent_exact_integer_ratio_check(self):
        values = np.array([-100, -1, -.17, -1e-8, 0, 1e-8, .17, 1, 100,
                           np.finfo(np.float32).tiny, np.finfo(np.float32).max], dtype=np.float32)
        from fractions import Fraction
        for epsilon in [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
            for sign in [-1, 1]:
                observed, stat = bounded_add(values, epsilon, sign)
                for before, after in zip(values, observed):
                    delta = Fraction(float(after))-Fraction(float(before))
                    self.assertLessEqual(abs(delta), Fraction(epsilon))
                    self.assertGreaterEqual(delta * sign, 0)
                if epsilon == 0:
                    np.testing.assert_array_equal(observed, values)
                    self.assertEqual(stat['zero_elements'], len(values))

    def test_overshoot_is_repaired_and_small_error_can_be_zero(self):
        y = np.array([1., 100.], dtype=np.float32)
        output, audit = bounded_add(y, 1e-6, -1)
        self.assertGreater(audit['repaired_elements'], 0)
        self.assertEqual(output[1], y[1])

    def test_float64_subtraction_cannot_hide_boundary_overshoot(self):
        from fractions import Fraction
        for sign in [-1, 1]:
            y = np.array([-sign*1e-30, -sign*1e-40, sign*1e-30], dtype=np.float32)
            epsilon = 2**-10
            out, audit = bounded_add(y, epsilon, sign)
            errors = [abs(Fraction(float(a))-Fraction(float(b))) for a,b in zip(out,y)]
            self.assertTrue(all(error <= Fraction(epsilon) for error in errors))
            self.assertGreaterEqual(audit['repaired_elements'], 2)
            exact_max = Fraction(audit['max_actual_error'])+Fraction(audit['max_actual_error_residual'])
            self.assertEqual(exact_max, max(errors))

    def test_random_pairing_and_independent_coordinates(self):
        a = directions(3, 4, 5, (1, 1024, 64))
        np.testing.assert_array_equal(a, directions(3, 4, 5, a.shape))
        for coordinates in [(2,4,5), (3,3,5), (3,4,4)]:
            self.assertFalse(np.array_equal(a, directions(*coordinates, a.shape)))
        self.assertLess(abs(float(a.mean())), .02)
        for epsilon in [1e-6, 1e-2]:
            out, _ = bounded_add(np.zeros(a.shape, dtype=np.float32), epsilon, a)
            np.testing.assert_array_equal(np.sign(out), a)

    def test_61_conditions_and_signed_metric(self):
        self.assertEqual(len(list(conditions([1e-6,1e-5,1e-4,1e-3,1e-2]))), 61)
        self.assertEqual(relative_ppl(10,10,4), 0)
        self.assertLess(relative_ppl(9,10,4), 0)
        self.assertAlmostEqual(relative_ppl(11,10,4), (math.exp(.25)-1)*100)
        self.assertNotEqual(condition_id(1e-6, 'positive', None),
                            condition_id(1.000000001e-6, 'positive', None))

    def test_actual_model_path_zero_and_propagation(self):
        torch.manual_seed(41)
        config = GPT2Config(n_layer=12, n_head=2, n_embd=16, n_positions=32, vocab_size=31,
                            activation_function='gelu_new', attn_implementation='eager',
                            bos_token_id=0, eos_token_id=0)
        model = GPT2LMHeadModel(config).eval()
        x = torch.tensor([[1,2,3,4,5,6]])
        base_inputs, changed_inputs = {}, {}
        def hook(target, index):
            def record(module, args):
                target[index] = args[0].clone()
            return record
        handles = [b.mlp.act.register_forward_pre_hook(hook(base_inputs,i)) for i,b in enumerate(model.transformer.h)]
        with torch.inference_mode():
            base = model(x, use_cache=False).logits
        for h in handles:
            h.remove()
        wraps = []
        for i,b in enumerate(model.transformer.h):
            b.mlp.act = BoundedGELU(b.mlp.act,i)
            wraps.append(b.mlp.act)
        with torch.inference_mode():
            zero = model(x, use_cache=False).logits
        self.assertTrue(torch.equal(base,zero))
        for wrapper in wraps:
            wrapper.configure(.01, 'positive', None)
        handles = [b.mlp.act.register_forward_pre_hook(hook(changed_inputs,i)) for i,b in enumerate(model.transformer.h)]
        with torch.inference_mode():
            perturbed = model(x, use_cache=False).logits
        self.assertTrue(torch.equal(base_inputs[0],changed_inputs[0]))
        for i in range(1,12):
            self.assertFalse(torch.equal(base_inputs[i],changed_inputs[i]))
        self.assertFalse(torch.equal(base,perturbed))
        for w in wraps:
            self.assertEqual(w.stats['calls'],1)
            self.assertLessEqual(w.stats['max_actual_error'],.01)
        for h in handles:
            h.remove()


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
