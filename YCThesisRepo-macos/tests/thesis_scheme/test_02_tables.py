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

class TestScheme02(SchemeTestCase):
    def test_F21_01_search_gelu_tails(self):
        """搜尋 GELU 左右尾區。給固定誤差資料，確認左右兩側由外向內搜尋且只採用符合 ε 的範圍。"""
        f = self.sut('search_gelu_tails')
        seen=[]
        def error(a,b):
            seen.append((a,b))
            return 0.01 if b-a <= 2 else 0.2
        r=f(-4,4,epsilon=0.1,error=error)
        self.assertEqual(r, {'left':(-4,-2),'hot':(-2,2),'right':(2,4)})
        self.assertEqual([p for p in seen if p[0]==-4][:3], [(-4,-3),(-4,-2),(-4,-1)])
        self.assertEqual([p for p in seen if p[1]==4][:3], [(3,4),(2,4),(1,4)])

    def test_F21_02_search_exp_tail(self):
        """搜尋 exp 左尾區。左尾最大合格寬度為 2 時，熱區應為 [-2,0]，不得建立右尾。"""
        f = self.sut('search_exp_tail')
        r=f(-4,epsilon=0.1,error=lambda a,b: 0.01 if b-a<=2 else 0.2)
        self.assertEqual(r, {'left':(-4,-2),'hot':(-2,0)})

    def test_F16_01_hermite_coefficients(self):
        """建立 Hermite 三次式。用 f(x)=x³、區間 [2,4]，t 座標的四係數應為 [8,24,24,8]。"""
        f=self.sut('hermite_coefficients')
        self.assertEqual(tuple(f(a=2,b=4,fa=8,fb=64,dfa=12,dfb=48)), (8,24,24,8))

    def test_F17_01_remez_residual(self):
        """以 Remez 修正殘差。已知殘差 t⁴ 的最佳三次近似為 [-1/128,1/4,-5/4,2]；檢查係數與交錯誤差。"""
        f=self.sut('remez_residual')
        c=f(function=lambda t: 3+t**4, hermite=(3,0,0,0), degree=3)
        for actual,expected in zip(c,(-1/128,1/4,-5/4,2)):
            self.assertAlmostEqual(actual,expected,places=8)
        self.assertEqual(len(c),4)
        for k in range(5):
            t=(1+math.cos(k*math.pi/4))/2
            error=t**4-sum(v*t**i for i,v in enumerate(c))
            self.assertAlmostEqual(error,(-1)**k/128,places=8)

    def test_F18_01_merge_cubics(self):
        """合併四個最終係數。兩組三次係數相加後只留下四項。"""
        f=self.sut('merge_cubics')
        self.assertEqual(tuple(f((1,2,3,4),(-1,5,-3,2))), (0,7,0,6))

    def test_F19_01_cubic_minimum(self):
        """檢查 exp 整格非負。端點皆為正、中央為負的多項式，必須找出 -0.15 的最小值。"""
        f=self.sut('cubic_minimum')
        self.assertAlmostEqual(f((0.1,-1,1,0),lo=0,hi=1),-0.15,places=12)

    def test_F19_02_repair_exp_candidate(self):
        """修正常數項並重新驗收。修正後仍需呼叫誤差與 PPL 驗收；PPL 不合格時標示拒用。"""
        f=self.sut('repair_exp_candidate')
        calls=[]
        def error_check(c):
            calls.append('error'); return True
        def ppl_check(c):
            calls.append('ppl'); return False
        r=f((0.1,-1,1,0),error_check=error_check,ppl_check=ppl_check)
        self.assertGreaterEqual(r['coefficients'][0],0.25)
        self.assertEqual(tuple(r['coefficients'][1:]),(-1,1,0))
        self.assertCountEqual(calls,['error','ppl'])
        self.assertFalse(r['accepted'])

    def test_F22_01_partition_hot_region(self):
        """以 2 的次方分格。[0,7] 使用主要格寬 4，必須分成 4、2、1，不能移動邊界。"""
        f=self.sut('partition_hot_region')
        self.assertEqual(f(0,7,main_width=4), [(0,4),(4,6),(6,7)])

    def test_F26_01_search_interval(self):
        """搜尋合格熱區格寬。分別檢查 1→0.5→0.25 與 1→2→4 的搜尋順序及最後選擇。"""
        f=self.sut('search_interval')
        for passes,expected_calls,expected in [({0.25},[1,0.5,0.25],0.25),({1,2},[1,2,4],2)]:
            calls=[]
            def evaluate(width):
                calls.append(width); return width in passes
            self.assertEqual(f(evaluate,min_width=0.125,max_width=8),expected)
            self.assertEqual(calls,expected_calls)

    def test_F26_02_evaluate_candidate(self):
        """每個候選重新建表並取整。兩個格寬必須各建表一次；評估收到的必須是該次取整後表格。"""
        f=self.sut('evaluate_candidate')
        events=[]
        def build(w):
            events.append(('build',w)); return {'width':w,'quantized':False}
        def quantize(t):
            events.append(('quantize',t['width'])); return {**t,'quantized':True}
        def evaluate(t):
            self.assertTrue(t['quantized']); events.append(('evaluate',t['width'])); return 100
        for w in [1,0.5]:
            self.assertEqual(f(w,build=build,quantize=quantize,evaluate=evaluate),100)
        self.assertEqual(events,[(op,w) for w in [1,0.5] for op in ['build','quantize','evaluate']])

    def test_F25_01_ppl_passes(self):
        """嚴格判定 PPL 門檻。100 對 100.09 與 99.91 通過；100.1、99.9、100.2、99.8 都不通過。"""
        f=self.sut('ppl_passes')
        for value in ['100.09','99.91']:
            self.assertTrue(f(Decimal(value),Decimal('100')))
        for value in ['100.1','99.9','100.2','99.8']:
            self.assertFalse(f(Decimal(value),Decimal('100')))
        for value in [float('nan'),float('inf'),0,-1]:
            with self.assertRaises(ValueError):
                f(value,100)

    def test_F25_02_staged_acceptance(self):
        """按計算順序調整共用表。兩步各改變 0.09% 雖各自合格，累積超過 0.1% 仍必須拒絕。"""
        f=self.sut('staged_acceptance')
        r=f(baseline=Decimal('100'),exp_ppl=Decimal('100.09'),gelu_ppl=Decimal('100.180081'),layers=2)
        self.assertEqual(r['order'],['exp','gelu'])
        self.assertEqual(r['tables_by_layer'],[{'exp':'exp','gelu':'gelu'}]*2)
        self.assertEqual(r['step_passes'],[True,True])
        self.assertFalse(r['final_pass'])

    def test_F23_01_accept_quantized_error(self):
        """驗收含取整影響的 ε。內部誤差合格、端點誤差超標時必須拒絕。"""
        f=self.sut('accept_quantized_error')
        self.assertFalse(f(interior_errors=[0.01,0.02],endpoint_errors=[0,0.2],epsilon=0.1))
        self.assertTrue(f(interior_errors=[0.01],endpoint_errors=[0.02],epsilon=0.1))

    def test_F20_01_serialize_tables(self):
        """保存兩張六欄表。兩張表各一列六個值，邊界只出現在共同設定；存回讀取後整數完全相同。"""
        f=self.sut('serialize_tables')
        rows={'gelu':[[1,2,3,4,5,6]],'exp':[[7,8,9,10,11,12]]}
        settings={'gelu_bounds':[-S,S],'exp_bounds':[-S,0]}
        with tempfile.TemporaryDirectory() as d:
            paths=f(Path(d),tables=rows,settings=settings)
            for name in rows:
                self.assertEqual(json.loads(Path(paths[name]).read_text()),rows[name])
            self.assertEqual(json.loads(Path(paths['settings']).read_text()),settings)

    def test_F20_02_validate_shared_endpoints(self):
        """共享相同端點值。共享端點一致時接受；只改一側的端點值一個刻度就拒絕。"""
        f=self.sut('validate_shared_endpoints')
        rows=[[0,0,0,0,10,20],[0,0,0,0,20,30]]
        self.assertTrue(f(rows))
        rows[1][4]=21
        with self.assertRaises(ValueError):
            f(rows)

    def test_F27_01_select_table_candidate(self):
        """在合格候選中減少列數。列數最少但未通過的表不能入選。"""
        f=self.sut('select_table_candidate')
        candidates=[{'id':'a','rows':10,'epsilon_pass':True,'ppl_pass':True},{'id':'b','rows':5,'epsilon_pass':False,'ppl_pass':True},{'id':'c','rows':8,'epsilon_pass':True,'ppl_pass':True}]
        self.assertEqual(f(candidates)['id'],'c')
        with self.assertRaises(ValueError):
            f([candidates[1]])

