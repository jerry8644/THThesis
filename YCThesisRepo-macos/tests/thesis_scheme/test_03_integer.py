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

class TestScheme03(SchemeTestCase):
    def test_F02_01_validate_numeric_rules(self):
        """固定整數倍率與取整規則。正確設定接受，改任一倍率或最後取整方式都拒絕。"""
        f=self.sut('validate_numeric_rules')
        rules={'input_scale':S,'score_scale':S,'coefficient_scale':Q,'endpoint_value_scale':Q,'output_scale':Q,'initial_rounding':'half_even','final_rounding':'floor'}
        self.assertTrue(f(rules))
        for key,value in [('input_scale',S*2),('score_scale',Q),('coefficient_scale',S),('endpoint_value_scale',S),('output_scale',S),('initial_rounding','half_up'),('final_rounding','truncate')]:
            with self.assertRaises(ValueError):
                f({**rules,key:value})

    def test_F09_01_quantize_half_even(self):
        """正確執行初次取整。測試正負 0.5、1.5、2.5 個刻度以及實際 2^16、2^32 倍率。"""
        f=self.sut('quantize_half_even')
        for scale in [S,Q]:
            for raw,expected in [('0.5',0),('1.5',2),('2.5',2),('-0.5',0),('-1.5',-2),('-2.5',-2)]:
                self.assertEqual(f(Decimal(raw)/Decimal(scale),scale),expected)

    def test_F10_01_evaluate_integer_cubic(self):
        """只在三次式最後除法取整。正負及大整數係數以獨立 Fraction 精確計算核對，包含負分子餘數。"""
        f=self.sut('evaluate_integer_cubic')
        for a,b,x,c in [(0,4,1,(-1,1,0,0)),(-2*S,2*S,-S,(Q,-Q,2*Q,-3*Q)),(0,8,3,(2**90,-2**89,7,-11))]:
            t=Fraction(x-a,b-a)
            expected=math.floor(sum(Fraction(v)*t**i for i,v in enumerate(c)))
            self.assertEqual(f(x,a,b,c),expected)
        self.assertEqual(f(1,0,4,(-1,1,0,0)),-1)

    def test_F11_01_lookup_output(self):
        """端點直接回傳保存值。故意讓多項式與端點值不同；左右及共享端點仍必須回傳 10、20、30。"""
        f=self.sut('lookup_output')
        rows=[[999,0,0,0,10,20],[888,0,0,0,20,30]]
        for x,expected in [(0,10),(S,20),(2*S,30)]:
            self.assertEqual(f(x,bounds=[0,S,2*S],rows=rows),expected)
        self.assertEqual(f(S//2,bounds=[0,S,2*S],rows=rows),999)

    def test_F11_02_lookup_output(self):
        """拒絕超界輸入。超出左、右端點一個整數刻度都必須拒絕。"""
        f=self.sut('lookup_output')
        for x in [-1,S+1]:
            with self.assertRaises(ValueError):
                f(x,bounds=[0,S],rows=[[0,0,0,0,0,0]])

    def test_F28_01_validate_lookup_claim(self):
        """驗證區間與查表係數。正確列接受；選錯列或改一個係數都拒絕。"""
        f=self.sut('validate_lookup_claim')
        rows=[[1,2,3,4,0,0],[5,6,7,8,0,0]]
        args=dict(x=S//2,bounds=[0,S,2*S],rows=rows)
        self.assertTrue(f(**args,row=0,coefficients=[1,2,3,4]))
        self.assertFalse(f(**args,row=1,coefficients=[5,6,7,8]))
        self.assertFalse(f(**args,row=0,coefficients=[1,2,3,5]))

    def test_F29_01_validate_division(self):
        """驗證商與餘數。-9 除 8 應為商 -2、餘 7；只滿足等式但餘數為負或等於除數仍拒絕。"""
        f=self.sut('validate_division')
        self.assertTrue(f(n=-9,d=8,q=-2,r=7))
        for args in [dict(n=-9,d=8,q=-1,r=-1),dict(n=8,d=8,q=0,r=8),dict(n=1,d=0,q=0,r=1),dict(n=8,d=8,q=1,r=1)]:
            self.assertFalse(f(**args))

    def test_F12_01_center_integer_scores(self):
        """先取整分數再減最大值。0.49 與 1.51 個刻度必須先變為 0 與 2，再得到 [-2,0]。"""
        f=self.sut('center_integer_scores')
        values=[Decimal('0.49')/S,Decimal('1.51')/S]
        self.assertEqual(f(values,mask=[False,False]),[-2,0])

    def test_F13_01_softmax_integer_row(self):
        """正確處理 softmax 遮罩。遮住最大分數後，該位置必須為零；全遮罩時拒絕。"""
        f=self.sut('softmax_integer_row')
        calls=[]
        def exp_lookup(x):
            calls.append(x); return Q
        r=f([0,999*S,0],mask=[False,True,False],exp_lookup=exp_lookup)
        self.assertEqual(r,[Q//2,0,Q//2])
        self.assertEqual(calls,[0,0])
        with self.assertRaises(ValueError):
            f([0,1],mask=[True,True],exp_lookup=exp_lookup)

    def test_F14_01_validate_softmax_denominator(self):
        """驗證 exp 與 softmax 分母。合法加總接受；負 exp、零分母與錯誤加總都拒絕。"""
        f=self.sut('validate_softmax_denominator')
        self.assertTrue(f([2,3,0],mask=[False,False,True],denominator=5))
        for values,denominator in [([-1,3,0],2),([0,0,0],0),([2,3,0],6),([2,3,1],5)]:
            self.assertFalse(f(values,mask=[False,False,True],denominator=denominator))

    def test_F15_01_normalize_exp_values(self):
        """softmax 除法向下取整。三個相同 exp 值輸出皆為 1431655765，總和為 2^32−1。"""
        f=self.sut('normalize_exp_values')
        r=f([Q,Q,Q])
        self.assertEqual(r,[1431655765]*3)
        self.assertEqual(sum(r),Q-1)

    def test_F30_01_validate_capacity(self):
        """推導整數範圍與容量。所需位元超容量或有限體安全範圍時拒絕；足夠容量才接受。"""
        f=self.sut('validate_capacity')
        derive=self.sut('derive_numeric_bounds')
        # An absolute-sum bound may be conservative, but cannot miss reachable values.
        bounds=derive(coefficients=(Q,-2*Q,3*Q,-4*Q), width=8, exp_upper=Q, row_length=3)
        for d in range(9):
            numerator=Q*8**3-2*Q*d*8**2+3*Q*d*d*8-4*Q*d**3
            self.assertGreaterEqual(bounds['numerator_abs'],abs(numerator))
        self.assertGreaterEqual(bounds['softmax_denominator'],3*Q)
        self.assertGreaterEqual(bounds['softmax_numerator'],Q*Q)
        self.assertTrue(f(max_abs_intermediate=127,signed_bits=8,field_modulus=1009,row_cells=8,capacity_cells=8))
        for changes in [{'max_abs_intermediate':128},{'field_modulus':251},{'row_cells':9}]:
            args=dict(max_abs_intermediate=127,signed_bits=8,field_modulus=1009,row_cells=8,capacity_cells=8)
            args.update(changes)
            with self.assertRaises(ValueError):
                f(**args)

    def test_F31_01_validate_binding(self):
        """把固定設定綁定驗證。只改表、區間、倍率、規則或電路識別值都必須拒絕。"""
        f=self.sut('validate_binding')
        expected={'circuit':'c1','gelu_table':'g1','exp_table':'e1','bounds':'b1','scales':'s1','rounding':'r1'}
        self.assertTrue(f(expected,dict(expected)))
        for key in expected:
            self.assertFalse(f(expected,{**expected,key:'changed'}))

    def test_F32_01_check_circuit_constraints(self):
        """測試實際電路約束。測試必須接真正電路檢查器；合法案例通過，九種違規逐一失敗。"""
        f=self.sut('check_circuit_constraints')
        # Adapter builds a tiny valid circuit witness; each mutation must change only that claim.
        # This must invoke the actual constraint checker, never a Python-only acceptance stub.
        self.assertTrue(f(fixture='minimal_gelu_softmax',mutation=None))
        for mutation in ['output','interval','coefficient','remainder_negative','remainder_equal_divisor','mask','maximum','denominator','integer_range']:
            with self.subTest(mutation=mutation):
                self.assertFalse(f(fixture='minimal_gelu_softmax',mutation=mutation))

