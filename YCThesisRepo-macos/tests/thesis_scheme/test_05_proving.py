"""Thesis Scheme requirements. Pending bindings are SKIP, never a passing implementation."""
import hashlib
import json
import math
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from support import SchemeTestCase
S = 1 << 16
Q = 1 << 32

class TestScheme05(SchemeTestCase):
    def test_F03_03_validate_proving_bundle(self):
        """載入並核對證明資料。所有來源一致接受；任一份資料來源版本不符就拒絕。"""
        f=self.sut('validate_proving_bundle')
        bundle={key:'s1' for key in ['circuit','tables','public','witness','manifest']}
        self.assertTrue(f(bundle,expected_settings='s1'))
        for key in bundle:
            with self.assertRaises(ValueError):
                f({**bundle,key:'s2'},expected_settings='s1')

    def test_F38_01_batch_rows(self):
        """按容量安排證明批次。列成本 3、2、3，容量 5 可分成 [3,2] 與 [3]；成本 6 的單列拒絕。"""
        f=self.sut('batch_rows')
        rows=[{'id':'a','cost':3},{'id':'b','cost':2},{'id':'c','cost':3}]
        batches=f(rows,capacity=5)
        self.assertEqual([[v['id'] for v in batch] for batch in batches],[['a','b'],['c']])
        with self.assertRaises(ValueError):
            f([{'id':'x','cost':6}],capacity=5)

    def test_F39_01_validate_batch_coverage(self):
        """記錄批次來源位置。跨兩檔的正確位置對照接受；漏列或重複列拒絕。"""
        f=self.sut('validate_batch_coverage')
        expected=[('a.json',0),('a.json',1),('b.json',0)]
        self.assertTrue(f(expected,[[expected[0],expected[2]],[expected[1]]]))
        self.assertFalse(f(expected,[[expected[0]],[expected[1]]]))
        self.assertFalse(f(expected,[expected,[expected[0]]]))

    def test_F40_01_get_proof_parameters(self):
        """載入或產生相符參數。有相符參數時不產生；缺少時只產生並保存一次。"""
        f=self.sut('get_proof_parameters')
        for existing in [None,{'capacity':8,'data':'existing'}]:
            calls=[]
            def generate(capacity):
                calls.append(('generate',capacity)); return {'capacity':capacity,'data':'new'}
            def save(value):
                calls.append(('save',value['capacity']))
            r=f(capacity=8,existing=existing,generate=generate,save=save)
            self.assertEqual(r['capacity'],8)
            self.assertEqual(calls,[] if existing else [('generate',8),('save',8)])
        with self.assertRaises(ValueError):
            f(capacity=8,existing={'capacity':4},generate=lambda _:None,save=lambda _:None)

    def test_F41_01_validate_proof_keys(self):
        """建立相符證明與驗證金鑰。正確金鑰組接受；電路、參數或設定任一不符拒絕。"""
        f=self.sut('validate_proof_keys')
        expected={'circuit':'c1','parameters':'p1','settings':'s1'}
        self.assertTrue(f(proving_key=expected,verifying_key=expected,expected=expected))
        for key in expected:
            self.assertFalse(f(proving_key={**expected,key:'wrong'},verifying_key=expected,expected=expected))
            self.assertFalse(f(proving_key=expected,verifying_key={**expected,key:'wrong'},expected=expected))

    def test_F42_01_prove_and_self_check(self):
        """逐批產生 proof 並立即自查。第二批自查失敗時，不得產生第三批，產生與驗證順序必須交錯。"""
        f=self.sut('prove_and_self_check')
        events=[]
        def prove(batch):
            events.append(('prove',batch)); return f'proof-{batch}'
        def verify(proof,batch):
            events.append(('verify',batch)); return batch!=2
        with self.assertRaises(ValueError):
            f([1,2,3],prove=prove,verify=verify)
        self.assertEqual(events,[('prove',1),('verify',1),('prove',2),('verify',2)])

    def test_F43_01_save_proof_artifacts(self):
        """保存證明產物與成本。二進位產物寫入後逐位相同，報告含來源、耗時與正確位元組數。"""
        f=self.sut('save_proof_artifacts')
        with tempfile.TemporaryDirectory() as d:
            r=f(Path(d),proof=b'abc',parameters=b'pp',verifying_key=b'vk',public=[1,2],settings='s1',sources=[['a.json',0]],elapsed_seconds=1.25)
            self.assertEqual(Path(r['proof_path']).read_bytes(),b'abc')
            self.assertEqual(Path(r['parameters_path']).read_bytes(),b'pp')
            self.assertEqual(Path(r['verifying_key_path']).read_bytes(),b'vk')
            self.assertEqual(json.loads(Path(r['public_path']).read_text()),[1,2])
            self.assertEqual((r['proof_bytes'],r['elapsed_seconds'],r['settings'],r['sources']),(3,1.25,'s1',[['a.json',0]]))

