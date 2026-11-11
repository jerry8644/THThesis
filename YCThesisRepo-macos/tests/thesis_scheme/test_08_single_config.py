"""F01: every pipeline stage must resolve the same manual settings file."""
import copy
import json
import tempfile
from pathlib import Path
from support import SchemeTestCase


class TestSingleConfig(SchemeTestCase):
    def test_F01_01_single_manual_config_source(self):
        """各流程讀同一檔案；新執行套用新設定，舊執行拒絕設定變動，缺項不補預設值。"""
        resolve = self.sut('resolve_stage_settings')
        # Adapter must dispatch to the real stage entry points' configuration path.
        # A test-only JSON reader is not a valid implementation of this requirement.
        stages = ('collect_ranges', 'build_tables', 'evaluate_ppl', 'infer',
                  'make_witness', 'prove', 'verify')
        # These values are tiny test examples, not selected thesis experiment values.
        manual = {
            'numeric': {'input_scale': 65536, 'output_scale': 4294967296,
                        'initial_rounding': 'half_even', 'final_rounding': 'floor'},
            'acceptance': {'gelu_epsilon': 0.01, 'exp_epsilon': 0.02,
                           'ppl_relative_percent_limit': 0.1},
            'search': {'initial_width': 1, 'min_width': 0.125,
                       'max_width': 4, 'max_evaluations': 10},
            'evaluation': {'max_length': 64},
            'witness': {'sample_ids': [1, 3]},
            'proof': {'capacity': 8, 'max_batch_rows': 2},
        }
        config = {'manual': manual,
                  'tables': {'gelu': 'tables/gelu.json', 'exp': 'tables/exp.json'}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'thesis_config.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            first = resolve(path, stage=stages[0])
            old_id = first['settings_id']
            self.assertTrue(old_id)
            for stage in stages:
                with self.subTest(stage=stage, state='original'):
                    actual = resolve(path, stage=stage, expected_settings_id=old_id)
                    self.assertEqual(actual['manual'], manual)
                    self.assertEqual(actual['tables'], config['tables'])
                    self.assertEqual(actual['settings_id'], old_id)
                    self.assertEqual(Path(actual['config_path']).resolve(), path.resolve())

            changed = copy.deepcopy(config)
            changed['manual']['acceptance']['gelu_epsilon'] = 0.03
            path.write_text(json.dumps(changed), encoding='utf-8')
            next_run = resolve(path, stage=stages[0])
            self.assertNotEqual(next_run['settings_id'], old_id)
            for stage in stages:
                with self.subTest(stage=stage, state='changed'):
                    with self.assertRaises(ValueError):
                        resolve(path, stage=stage, expected_settings_id=old_id)
                    actual = resolve(path, stage=stage,
                                     expected_settings_id=next_run['settings_id'])
                    self.assertEqual(actual['manual'], changed['manual'])

            incomplete = copy.deepcopy(config)
            del incomplete['manual']['numeric']['input_scale']
            path.write_text(json.dumps(incomplete), encoding='utf-8')
            for stage in stages:
                with self.subTest(stage=stage, state='missing_field'):
                    with self.assertRaises(ValueError):
                        resolve(path, stage=stage)
            for stage in stages:
                with self.subTest(stage=stage, state='missing_file'):
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        resolve(Path(directory) / 'missing.json', stage=stage)
