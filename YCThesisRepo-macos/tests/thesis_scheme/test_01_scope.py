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

class TestScheme01(SchemeTestCase):
    def test_F04_01_discover_nonlinear(self):
        """列出非線性運算。小模型含兩層與一般線性運算，應只列出四個目標且順序正確。"""
        f = self.sut('discover_nonlinear')
        ops = ['layer0.attn.softmax', 'layer0.mlp.gelu', 'layer0.linear', 'layer1.attn.softmax', 'layer1.mlp.gelu']
        self.assertEqual(f(ops), [ops[0], ops[1], ops[3], ops[4]])

    def test_F05_01_baseline_record(self):
        """固定原始比較基準。相同資料得到可核對的基準；漏掉資料版本時拒絕建立。"""
        f = self.sut('baseline_record')
        settings = dict(model='gpt2-revision-a', dataset='yc-data-revision-a', preprocessing='yc-preprocess-a', evaluator='yc-eval-a')
        r = f(settings, ppl=100.0)
        self.assertEqual(r['settings'], settings)
        self.assertEqual(r['ppl'], 100.0)
        with self.assertRaises(ValueError):
            f({k:v for k,v in settings.items() if k != 'dataset'}, ppl=100.0)

    def test_F06_01_collect_ranges(self):
        """一次收集全部層範圍。來源只允許讀一次；兩層極值都必須納入。"""
        f = self.sut('collect_ranges')
        calls = []
        def source():
            calls.append(1)
            if len(calls) > 1:
                raise AssertionError('source traversed twice')
            yield {'layer':0, 'values':[-3, 2]}
            yield {'layer':1, 'values':[-1, 7]}
        r = f(source)
        self.assertEqual(calls, [1])
        self.assertEqual(r['layers'], {0:(-3,2), 1:(-1,7)})
        self.assertEqual(r['global'], (-3,7))

    def test_F07_01_exp_input_range(self):
        """量測 exp 的有效範圍。含很大遮罩值的兩列，減最大值後範圍應為 [-3,0]。"""
        f = self.sut('exp_input_range')
        self.assertEqual(f([[1,4,999],[7,7,-999]], [[False,False,True],[False,False,True]]), (-3,0))

    def test_F08_01_validate_domain(self):
        """分開量測範圍與證明範圍。量測值在範圍內接受；超出一個整數刻度就拒絕。"""
        f = self.sut('validate_domain')
        self.assertTrue(f(observed=(-3*S,2*S), domain=(-4*S,3*S)))
        with self.assertRaises(ValueError):
            f(observed=(-4*S-1,2*S), domain=(-4*S,3*S))

    def test_F03_01_settings_fingerprint(self):
        """保存可重現設定。設定順序不影響指紋；表格內容改一個係數必須改變指紋。"""
        f = self.sut('settings_fingerprint')
        a = {'model':'m1','data':'d1','table':[1,2,3,4]}
        b = {'table':[1,2,3,4],'data':'d1','model':'m1'}
        self.assertEqual(f(a), f(b))
        self.assertNotEqual(f(a), f({**a,'table':[1,2,3,5]}))

