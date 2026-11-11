"""Review-driven acceptance contracts; none implements a production algorithm.

F31 uses real proof generation/verification when bound. F32 uses actual circuits.
Other tests use tiny deterministic inputs. A passing tiny case never certifies a
full model run. Every missing production binding remains an explicit skip.
"""
import hashlib
import json
import math
import tempfile
from pathlib import Path
from support import SchemeTestCase

S = 1 << 16
Q = 1 << 32


class TestReviewedAcceptance(SchemeTestCase):
    def test_F01_03_stage_required_settings(self):
        """前期範圍收集不因未決定的 ε、容量而卡住；進入需要它們的階段才拒絕缺項。"""
        validate = self.sut('validate_stage_requirements')
        settings = {
            'input_scale': S, 'model': 'local-model', 'dataset': 'local-data',
            'max_length': 64, 'gelu_epsilon': None, 'exp_epsilon': None,
            'min_width': None, 'max_width': None, 'sample_ids': None,
            'capacity_rule': None, 'repair_failure_policy': None,
        }
        self.assertTrue(validate(settings, stage='collect_ranges'))
        with self.assertRaises(ValueError):
            validate(settings, stage='select_tables')
        with self.assertRaises(ValueError):
            validate(settings, stage='prove')
        for key in ('input_scale', 'model', 'dataset', 'max_length'):
            with self.subTest(missing=key):
                with self.assertRaises(ValueError):
                    validate({k:v for k,v in settings.items() if k != key},
                             stage='collect_ranges')

    def test_F20_03_original_function_endpoints(self):
        """H+R 端點故意不同，表格仍保存原函數端點並共用相同取整值。"""
        build = self.sut('build_table_row')
        # Synthetic original function x²; polynomial 7 is deliberately different.
        left = build(function=lambda x: x*x, a=0, b=1,
                     coefficients=(7, 0, 0, 0))
        right = build(function=lambda x: x*x, a=1, b=2,
                      coefficients=(9, 0, 0, 0))
        self.assertEqual(list(left), [7*Q, 0, 0, 0, 0, Q])
        self.assertEqual(list(right), [9*Q, 0, 0, 0, Q, 4*Q])
        self.assertEqual(left[5], right[4])

    def test_F23_02_measure_quantized_integer_grid(self):
        """逐一核對整數輸入誤差與端點支線；另用 f(x)=x 及兩種 input_scale 驗證先還原輸入倍率，拒絕 f(X) 或寫死倍率；報告不得冒稱涵蓋原始小數。"""
        measure = self.sut('measure_quantized_error')
        report = measure(function=lambda x: 0, bounds=[0, 4],
                         rows=[[1, 0, 0, 0, 0, 2]],
                         input_scale=S, output_scale=Q,
                         domain='integer_grid')
        self.assertEqual(report['inputs'], [0, 1, 2, 3, 4])
        self.assertEqual(report['integer_outputs'], [0, 1, 1, 1, 2])
        self.assertEqual(report['absolute_errors'], [0, 1/Q, 1/Q, 1/Q, 2/Q])
        self.assertEqual(report['max_absolute_error'], 2/Q)
        self.assertEqual(report['max_error_input'], 4)
        self.assertEqual(report['endpoint_count'], 2)
        self.assertEqual(report['interior_count'], 3)
        self.assertEqual(report['domain'], 'integer_grid')
        self.assertFalse(report['includes_initial_input_rounding'])
        # Nonconstant f(x)=x exposes f(X) vs f(X/input_scale). Two scales also
        # reject an implementation that silently hard-codes the usual scale.
        for scale in (S, 2*S):
            with self.subTest(input_scale=scale):
                scaled = measure(function=lambda x: x, bounds=[0, 4],
                                 rows=[[0, 0, 0, 0, 0, 0]],
                                 input_scale=scale, output_scale=Q,
                                 domain='integer_grid')
                self.assertEqual(scaled['inputs'], [0, 1, 2, 3, 4])
                self.assertEqual(scaled['integer_outputs'], [0, 0, 0, 0, 0])
                self.assertEqual(scaled['absolute_errors'],
                                 [0, 1/scale, 2/scale, 3/scale, 4/scale])
                self.assertEqual(scaled['max_absolute_error'], 4/scale)
                self.assertEqual(scaled['max_error_input'], 4)

    def test_F31_02_same_path_changed_table_rejected(self):
        """真實小型證明：檔名相同但表格內容變動時，驗證必須拒絕。"""
        prepare = self.sut('prepare_bound_proof')
        verify = self.sut('verify_bound_proof')
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / 'table.json'
            table.write_text(json.dumps([[Q, 0, 0, 0, Q, Q]]))
            settings = {'bounds': [0, S], 'input_scale': S, 'output_scale': Q}
            artifact = prepare(table_path=table, settings=settings, public_input=1)
            args = dict(proof=artifact['proof'], public=artifact['public'],
                        verifying_key=artifact['verifying_key'], table_path=table,
                        settings=settings)
            self.assertTrue(verify(**args))
            # Constant 2 rather than 1; no path/filename change.
            table.write_text(json.dumps([[2*Q, 0, 0, 0, 2*Q, 2*Q]]))
            self.assertFalse(verify(**args))

    def test_F31_03_old_verifying_key_rejected(self):
        """真實小型證明：兩份合法設定各自可驗證，新設定配舊驗證金鑰必須拒絕。"""
        prepare = self.sut('prepare_bound_proof')
        verify = self.sut('verify_bound_proof')
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / 'table.json'
            table.write_text(json.dumps([[Q, 0, 0, 0, Q, Q]]))
            old = {'bounds': [0, S], 'input_scale': S, 'output_scale': Q}
            new = {**old, 'bounds': [0, 2*S]}
            a = prepare(table_path=table, settings=old, public_input=1)
            b = prepare(table_path=table, settings=new, public_input=1)
            for artifact, settings in ((a, old), (b, new)):
                self.assertTrue(verify(proof=artifact['proof'], public=artifact['public'],
                                       verifying_key=artifact['verifying_key'],
                                       table_path=table, settings=settings))
            self.assertFalse(verify(proof=b['proof'], public=b['public'],
                                    verifying_key=a['verifying_key'],
                                    table_path=table, settings=new))

    def test_F32_02_gelu_circuit_cases(self):
        """GELU 真正電路：端點與內部合法，錯格、係數、負餘數及超界等逐項拒絕。"""
        check = self.sut('check_circuit_constraints')
        for fixture in ('gelu_interior', 'gelu_left_endpoint', 'gelu_shared_endpoint',
                        'gelu_right_endpoint'):
            with self.subTest(fixture=fixture):
                self.assertTrue(check(fixture=fixture, mutation=None))
        for mutation in ('output', 'interval', 'coefficient', 'remainder_negative',
                         'remainder_equal_divisor', 'integer_range', 'out_of_range'):
            with self.subTest(mutation=mutation):
                self.assertFalse(check(fixture='gelu_interior', mutation=mutation))
        self.assertFalse(check(fixture='gelu_shared_endpoint', mutation='endpoint_value'))

    def test_F32_03_softmax_circuit_cases(self):
        """softmax 真正電路：完整列合法，遮罩、最大值、exp、分母與除法違規逐項拒絕。"""
        check = self.sut('check_circuit_constraints')
        self.assertTrue(check(fixture='softmax_complete_row', mutation=None))
        for mutation in ('mask', 'maximum', 'centered_score', 'negative_exp',
                         'denominator', 'zero_denominator', 'output',
                         'remainder_negative', 'remainder_equal_divisor',
                         'all_masked', 'integer_range'):
            with self.subTest(mutation=mutation):
                self.assertFalse(check(fixture='softmax_complete_row', mutation=mutation))

    def test_F34_02_softmax_witness_complete_row(self):
        """softmax 完整列與推論一致；漏中間值、改遮罩或商餘數都必須拒絕。"""
        validate = self.sut('validate_softmax_witness_record')
        denominator = 3*Q//2
        outputs = [2863311530, 0, 1431655765]
        record = {
            'scores': [0, 999*S, -S], 'mask': [False, True, False],
            'maximum': 0, 'centered_scores': [0, 0, -S],
            'exp_bounds': [-S, 0], 'exp_table': [[Q//2, Q//2, 0, 0, Q//2, Q]],
            'lookup_rows': [0, None, 0], 'exp_values': [Q, 0, Q//2],
            'denominator': denominator, 'numerators': [Q*Q, 0, Q*Q//2],
            'outputs': outputs, 'remainders': [Q, 0, Q//2],
        }
        # Masked positions use zero placeholders and no lookup row.
        self.assertTrue(validate(record, inference_output=outputs))
        for key in record:
            with self.subTest(missing=key):
                with self.assertRaises(ValueError):
                    validate({k:v for k,v in record.items() if k != key},
                             inference_output=outputs)
        changes = {
            'mask': [False, False, False], 'maximum': 1,
            'centered_scores': [0, 0, -S+1], 'lookup_rows': [1, None, 0],
            'exp_values': [Q+1, 0, Q//2], 'denominator': denominator+1,
            'numerators': [Q*Q+1, 0, Q*Q//2],
            'outputs': [outputs[0]+1, 0, outputs[2]],
            'remainders': [Q+1, 0, Q//2],
        }
        for key, value in changes.items():
            with self.subTest(changed=key):
                with self.assertRaises(ValueError):
                    validate({**record, key: value}, inference_output=outputs)
        with self.assertRaises(ValueError):
            validate(record, inference_output=[outputs[0]+1, 0, outputs[2]])

    def test_F37_02_evaluate_records_and_coverage(self):
        """實際遍歷小資料集，逐筆核對 sample_id、loss_sum、scored_tokens，再核對加總及 PPL；拒絕逐筆缺欄位、數值錯置、漏樣本、重複或非法 loss。"""
        evaluate = self.sut('evaluate_dataset_records')
        records = [{'id': 'a', 'tokens': 2}, {'id': 'b', 'tokens': 1}]
        seen = []
        def score(record):
            seen.append(record['id'])
            return {'sample_id': record['id'], 'scored_tokens': record['tokens'],
                    'loss_sum': 2*math.log(2) if record['id']=='a' else math.log(8)}
        report = evaluate(iter(records), expected_ids=['a', 'b'],
                          score=score, settings_id='s1')
        self.assertEqual(seen, ['a', 'b'])
        self.assertEqual([r['sample_id'] for r in report['records']], ['a', 'b'])
        expected_records = [
            {'sample_id': 'a', 'scored_tokens': 2, 'loss_sum': 2*math.log(2)},
            {'sample_id': 'b', 'scored_tokens': 1, 'loss_sum': math.log(8)},
        ]
        for actual, expected in zip(report['records'], expected_records):
            with self.subTest(sample_id=expected['sample_id']):
                self.assertIn('scored_tokens', actual)
                self.assertIn('loss_sum', actual)
                self.assertEqual(actual['scored_tokens'], expected['scored_tokens'])
                self.assertAlmostEqual(actual['loss_sum'], expected['loss_sum'], places=12)
        self.assertEqual(report['scored_tokens'], 3)
        self.assertAlmostEqual(report['loss_sum'], 5*math.log(2), places=12)
        self.assertAlmostEqual(report['ppl'], 2**(5/3), places=12)
        self.assertEqual(report['settings_id'], 's1')
        self.assertTrue(report['coverage_complete'])
        invalid_sets = [[records[0]], [records[0], {'id':'a', 'tokens':1}],
                        [records[0], {'id':'c', 'tokens':1}]]
        for values in invalid_sets:
            with self.subTest(ids=[v['id'] for v in values]):
                with self.assertRaises(ValueError):
                    evaluate(iter(values), expected_ids=['a', 'b'],
                             score=score, settings_id='s1')
        with self.assertRaises(ValueError):
            evaluate(iter(records), expected_ids=['a', 'b'], settings_id='s1',
                     score=lambda r: {'sample_id':r['id'], 'scored_tokens':r['tokens'],
                                      'loss_sum':float('nan')})

    def test_F48_02_evidence_files_and_run_binding(self):
        """完成判定必須讀取同次執行的證據；缺檔、變造或使用另一版設定都拒絕。"""
        validate = self.sut('validate_completion_evidence')
        keys = ('settings_consistent', 'proof_binding', 'quantized_epsilon', 'exp_ppl', 'gelu_ppl',
                'final_ppl', 'full_inference', 'capacity', 'circuit_constraints',
                'witness_matches_inference', 'batch_coverage', 'proofs')
        with tempfile.TemporaryDirectory() as directory:
            refs = {}
            def write_report(key, **changes):
                path = Path(directory) / (key + '.json')
                payload = {'kind':key, 'passed':True, 'run_id':'run1', 'settings_id':'s1'}
                if key == 'circuit_constraints':
                    payload['checks'] = {'gelu':True, 'softmax':True}
                if key == 'quantized_epsilon':
                    payload.update(coverage='full_input_domain',
                                   includes_initial_input_rounding=True,
                                   includes_endpoints=True)
                payload.update(changes)
                path.write_text(json.dumps(payload), encoding='utf-8')
                return {'path':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            for key in keys:
                refs[key] = write_report(key)
            def accepted(references):
                return validate(references, expected_run_id='run1', expected_settings_id='s1')
            self.assertTrue(accepted(refs))
            for key in keys:
                with self.subTest(missing=key):
                    self.assertFalse(accepted({k:v for k,v in refs.items() if k != key}))
            # Proofs still pass; these other required reports must block completion.
            for key in ('proof_binding', 'circuit_constraints', 'witness_matches_inference', 'batch_coverage'):
                bad = dict(refs); bad[key] = write_report(key, passed=False)
                self.assertFalse(accepted(bad))
                refs[key] = write_report(key)
            for checks in ({'gelu':True}, {'gelu':True, 'softmax':False}):
                bad = dict(refs)
                bad['circuit_constraints'] = write_report('circuit_constraints', checks=checks)
                self.assertFalse(accepted(bad))
            refs['circuit_constraints'] = write_report('circuit_constraints')
            for changes in ({'coverage':'sampled'}, {'includes_initial_input_rounding':False},
                            {'includes_endpoints':False}):
                bad = dict(refs)
                bad['quantized_epsilon'] = write_report('quantized_epsilon', **changes)
                self.assertFalse(accepted(bad))
            refs['quantized_epsilon'] = write_report('quantized_epsilon')
            bad = dict(refs)
            bad['proofs'] = {'path':str(Path(directory)/'missing.json'), 'sha256':'0'*64}
            self.assertFalse(accepted(bad))
            # A correct digest cannot make a report from another run/settings valid.
            for changes in ({'run_id':'run2'}, {'settings_id':'s2'}, {'kind':'capacity'}):
                bad = dict(refs); bad['proofs'] = write_report('proofs', **changes)
                self.assertFalse(accepted(bad))
            refs['proofs'] = write_report('proofs')
            Path(refs['proofs']['path']).write_text('{}')
            self.assertFalse(accepted(refs))
