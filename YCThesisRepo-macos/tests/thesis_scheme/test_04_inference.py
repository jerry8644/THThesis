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

class TestScheme04(SchemeTestCase):
    def test_F03_02_validate_runtime_sources(self):
        """推論前核對來源版本。正確五項來源接受，逐項換版本都拒絕。"""
        f=self.sut('validate_runtime_sources')
        expected={'model':'m','data':'d','gelu':'g','exp':'e','numeric':'n'}
        self.assertTrue(f(expected,dict(expected)))
        for key in expected:
            with self.assertRaises(ValueError):
                f(expected,{**expected,key:'wrong'})

    def test_F24_01_run_operation_sequence(self):
        """依原順序執行整數推論。小型兩層流程應保留 softmax→GELU 交錯及一般運算，替換輸出先轉回原格式。"""
        f=self.sut('run_operation_sequence')
        calls=[]
        def op(name):
            def run(x):
                calls.append(name); return x
            return run
        def convert(x):
            calls.append('convert'); return float(x)
        ops=[('softmax',op('old_softmax')),('gelu',op('old_gelu')),('linear',op('linear')),('softmax',op('old_softmax')),('gelu',op('old_gelu'))]
        r=f(ops,1.0,replacements={'softmax':op('new_softmax'),'gelu':op('new_gelu')},convert=convert)
        self.assertEqual(calls,['new_softmax','convert','new_gelu','convert','linear','new_softmax','convert','new_gelu','convert'])
        self.assertIsInstance(r,float)

    def test_F33_01_select_witness_records(self):
        """預先固定 witness 樣本。固定樣本 1 應留下兩層兩種函數，排除樣本 2。"""
        f=self.sut('select_witness_records')
        records=[dict(sample=s,layer=l,function=fn) for s in [1,2] for l in [0,1] for fn in ['gelu','softmax']]
        r=f(records,selected_samples=[1],expected_layers=[0,1])
        self.assertEqual(r,[v for v in records if v['sample']==1])
        with self.assertRaises(ValueError):
            f(records[:3],selected_samples=[1],expected_layers=[0,1])

    def test_F34_01_validate_witness_record(self):
        """保存並核對 witness 中間值。合法記錄接受；輸出與推論不同或缺少餘數都拒絕。"""
        f=self.sut('validate_witness_record')
        r={'x':1,'y':-1,'a':0,'b':4,'d':1,'w':4,'coefficients':[-1,1,0,0],'numerator':-48,'divisor':64,'remainder':16,'row':0}
        self.assertTrue(f(r,inference_output=-1))
        with self.assertRaises(ValueError):
            f(r,inference_output=0)
        with self.assertRaises(ValueError):
            f({k:v for k,v in r.items() if k!='remainder'},inference_output=-1)

    def test_F35_01_process_records(self):
        """遇到非法值立即停止。第二筆拒絕時不得處理第三筆，錯誤必須向外傳出。"""
        f=self.sut('process_records')
        seen=[]
        def process(value):
            seen.append(value)
            if value==2:
                raise ValueError('invalid value')
            return value
        with self.assertRaises(ValueError):
            f([1,2,3],process=process)
        self.assertEqual(seen,[1,2])

    def test_F36_01_shard_witness_records(self):
        """依樣本、層、函數分檔；每組非空且來源一致，逐筆內容完整保留、無遺漏重複。"""
        f=self.sut('shard_witness_records')
        records=[
            {'id':'a','sample':1,'layer':0,'function':'softmax','values':[1,2,3]},
            {'id':'b','sample':1,'layer':0,'function':'gelu','values':[4]},
            {'id':'c','sample':2,'layer':1,'function':'softmax','values':[5,6]},
            {'id':'d','sample':2,'layer':0,'function':'softmax','values':[7,8]},
            {'id':'e','sample':1,'layer':1,'function':'softmax','values':[9,10]},
        ]
        # Keep an independent expected copy even if the function mutates its input.
        expected=json.loads(json.dumps(records))
        r=f(records)
        expected_keys=[(v['sample'],v['layer'],v['function']) for v in expected]
        self.assertEqual(len(r),len(expected_keys))
        actual_keys=[]
        for index,shard in enumerate(r):
            with self.subTest(shard=index):
                self.assertTrue(shard, 'A shard must not be empty')
                for record in shard:
                    for field in ('sample','layer','function'):
                        self.assertIn(field,record)
                keys={(v['sample'],v['layer'],v['function']) for v in shard}
                self.assertEqual(len(keys),1, 'A shard must not mix sources')
                actual_keys.append(next(iter(keys)))
        self.assertCountEqual(actual_keys,expected_keys)
        flat=[record for shard in r for record in shard]
        self.assertCountEqual([v.get('id') for v in flat],[v['id'] for v in expected])
        by_id={v['id']:v for v in flat}
        for record in expected:
            with self.subTest(record=record['id']):
                for field,value in record.items():
                    self.assertIn(field,by_id[record['id']])
                    self.assertEqual(by_id[record['id']][field],value)

    def test_F37_01_accept_full_evaluation(self):
        """以完整資料驗收整數推論。PPL 合格但只評估部分樣本仍拒絕；完整資料才接受。"""
        f=self.sut('accept_full_evaluation')
        args=dict(expected_samples=10,expected_scored_tokens=100,stage_passes=[True,True],final_pass=True)
        self.assertFalse(f(**args,evaluated_samples=2,scored_tokens=20))
        self.assertTrue(f(**args,evaluated_samples=10,scored_tokens=100))
        self.assertFalse(f(**{**args,'final_pass':False},evaluated_samples=10,scored_tokens=100))

    def test_F36_02_write_source_manifest(self):
        """來源清單讀回後逐檔核對路徑、樣本、層、函數、位置與內容指紋，無遺漏重複。設定版本須一致，檔案內容變動須能辨識。"""
        f=self.sut('write_source_manifest')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'witness.json'; p.write_text('[1,2,3]')
            q=Path(d)/'other_witness.json'; q.write_text('[4,5]')
            entries=[
                {'path':str(p),'sample':1,'layer':0,'function':'softmax','source_offset':0},
                {'path':str(q),'sample':2,'layer':3,'function':'gelu','source_offset':5},
            ]
            expected=[{**entry,'sha256':hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()}
                      for entry in entries]
            path=f(Path(d)/'manifest.json',entries=entries,settings_id='s1')
            r=json.loads(Path(path).read_text())
            self.assertEqual(r['settings_id'],'s1')
            self.assertEqual(len(r['files']),len(expected))
            for index,actual in enumerate(r['files']):
                for field in ('path','sample','layer','function','source_offset','sha256'):
                    self.assertIn(field,actual, f'Missing {field} in file {index}')
            self.assertCountEqual([item['path'] for item in r['files']],
                                  [item['path'] for item in expected])
            by_path={item['path']:item for item in r['files']}
            for entry in expected:
                with self.subTest(path=entry['path']):
                    actual=by_path[entry['path']]
                    for field,value in entry.items():
                        self.assertIn(field,actual)
                        self.assertEqual(actual[field],value)
            p.write_text('[1,2,4]')
            self.assertNotEqual(by_path[str(p)]['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())

