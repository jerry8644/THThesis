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

class TestScheme07(SchemeTestCase):
    def test_F47_01_compare_measured_costs(self):
        """比較實測表格與證明成本。較少列但證明更慢的候選，必須分別標示列數改善與速度未改善。"""
        f=self.sut('compare_measured_costs')
        a={'rows':10,'prove_seconds':1,'verify_seconds':0.1,'proof_bytes':100}
        b={'rows':8,'prove_seconds':2,'verify_seconds':0.1,'proof_bytes':110}
        r=f(a,b)
        self.assertTrue(r['fewer_rows'])
        self.assertFalse(r['faster_proving'])
        self.assertFalse(r['smaller_proof'])

    def test_F01_02_validate_research_settings(self):
        """明確保存待實驗設定。完整設定接受；缺少 ε、搜尋界限、樣本或容量規則時拒絕開始。"""
        f=self.sut('validate_research_settings')
        settings={'gelu_epsilon':0.01,'exp_epsilon':0.01,'min_width':0.125,'max_width':4,'sample_ids':[1],'capacity_rule':'measured-rule-1','repair_failure_policy':'reject_candidate'}
        self.assertTrue(f(settings))
        for key in settings:
            with self.assertRaises(ValueError):
                f({k:v for k,v in settings.items() if k!=key})

    def test_F19_03_handle_repair_failure(self):
        """明確處理修正失敗。未指定處理方式時報錯；明確指定拒用時回傳拒用並保留原門檻。"""
        f=self.sut('handle_repair_failure')
        thresholds={'epsilon':0.01,'ppl_percent':0.1}
        with self.assertRaises(ValueError):
            f(policy=None,thresholds=thresholds)
        r=f(policy='reject_candidate',thresholds=thresholds)
        self.assertFalse(r['accepted'])
        self.assertEqual(r['thresholds'],thresholds)

    def test_F26_03_bounded_interval_search(self):
        """搜尋有明確停止條件。所有候選不合格時最多評估到最小格寬；全部合格時停在最大格寬。"""
        f=self.sut('bounded_interval_search')
        for passes,expected in [(False,[1,0.5,0.25]),(True,[1,2,4])]:
            seen=[]
            def evaluate(w):
                seen.append(w); return passes
            r=f(evaluate,min_width=0.25,max_width=4,max_evaluations=5)
            self.assertEqual(seen,expected)
            self.assertEqual(r['tested_widths'],expected)
            self.assertEqual(r['accepted'],passes)

    def test_F48_01_final_acceptance(self):
        """彙整完整驗收結果。每項驗收全通過才成功；任何失敗、缺漏或待執行都不能標完成。"""
        f=self.sut('final_acceptance')
        gates={k:True for k in ['settings_consistent','proof_binding','quantized_epsilon','exp_ppl','gelu_ppl','final_ppl','full_inference','capacity','circuit_constraints','witness_matches_inference','batch_coverage','proofs']}
        self.assertTrue(f(gates))
        for key in gates:
            self.assertFalse(f({**gates,key:False}))
            self.assertFalse(f({**gates,key:None}))
            self.assertFalse(f({k:v for k,v in gates.items() if k!=key}))

