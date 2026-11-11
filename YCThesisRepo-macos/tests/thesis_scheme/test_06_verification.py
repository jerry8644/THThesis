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

class TestScheme06(SchemeTestCase):
    def test_F44_01_load_verification_bundle(self):
        """獨立載入驗證資料。只有驗證端需要的檔案也能載入，讀取紀錄不得包含 witness。"""
        f=self.sut('load_verification_bundle')
        files={name:name.encode() for name in ['proof','parameters','verifying_key','public','settings','manifest']}
        seen=[]
        def read(name):
            seen.append(name); return files[name]
        r=f(read=read)
        self.assertEqual(set(seen),set(files))
        self.assertEqual(r['proof'],b'proof')
        self.assertNotIn('witness',seen)

    def test_F39_02_validate_verification_manifest(self):
        """驗證前檢查完整批次。完整對照接受，錯設定、重複、遺漏或拆開一列都拒絕。"""
        f=self.sut('validate_verification_manifest')
        good={'settings':'s1','records':['a','b'],'complete_rows':True}
        self.assertTrue(f(good,expected_settings='s1',expected_records=['a','b']))
        for changes in [{'settings':'s2'},{'records':['a','a','b']},{'records':['a']},{'complete_rows':False}]:
            self.assertFalse(f({**good,**changes},expected_settings='s1',expected_records=['a','b']))

    def test_F45_01_verify_all_batches(self):
        """逐批獨立驗證 proof。一批被改動時只驗證到該批並失敗；全部合法時才回傳成功。"""
        f=self.sut('verify_all_batches')
        seen=[]
        def verify(batch):
            seen.append(batch); return batch!='tampered'
        self.assertFalse(f(['ok','tampered','later'],verify=verify))
        self.assertEqual(seen,['ok','tampered'])
        self.assertTrue(f(['ok','ok2'],verify=lambda _:True))
        self.assertFalse(f([],verify=lambda _:True))

    def test_F46_01_write_verification_report(self):
        """保存驗證結果。一成一敗的報告保留兩筆，整體結果必須為失敗。"""
        f=self.sut('write_verification_report')
        rows=[{'batch':'a','passed':True,'seconds':0.1,'proof_bytes':3},{'batch':'b','passed':False,'seconds':0.2,'proof_bytes':4}]
        with tempfile.TemporaryDirectory() as d:
            p=f(Path(d)/'report.json',rows)
            r=json.loads(Path(p).read_text())
            self.assertEqual(r['batches'],rows)
            self.assertFalse(r['all_passed'])

