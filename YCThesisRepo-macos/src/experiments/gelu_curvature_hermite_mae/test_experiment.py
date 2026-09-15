"""Independent edge-case and saved-result checks. Run with unittest."""
import csv
import ctypes
import json
import random
import tempfile
import unittest
from pathlib import Path
import mpmath as mp
import numpy as np

import run
from collect import OUT, DATA, sha
from numerics import error, make_series
from summarize import read_csv, ranks, spearman


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mp.mp.dps=160
        run.initialize()

    def test_native_reference_random_and_small_inputs(self):
        rng=random.Random(9309)
        xs=[np.float32(rng.uniform(-64,64)) for _ in range(100)]
        xs += [np.float32(2**(-k)) for k in [20,30,50,100,149]]
        for x in xs:
            ref=error(float(x),160)
            self.assertLessEqual(abs(run.native_one(x)-ref)/ref,mp.mpf('1e-20'))

    def test_exact_boundaries_counts_and_position(self):
        small=np.nextafter(np.float32(0),np.float32(1))
        xs=np.array([-65,-64,np.nextafter(np.float32(-64),np.float32(0)),
                     -.25,-small,0,small,.25,np.nextafter(np.float32(64),np.float32(0)),64,65],dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'out.csv'
            self.assertEqual(run.LIB.evaluate(xs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),len(xs),str(path).encode()),0)
            rows=read_csv(path)
            counts=[0]*512;positions=[mp.mpf(0)]*512
            for xf in xs:
                x=mp.mpf(float(xf))
                if abs(x)>64:continue
                j=min(511,int(mp.floor(x*4))+256);counts[j]+=1
                t=(x-(-64+mp.mpf(j)/4))*4
                positions[j]+=t*t*(1-t)**2
            self.assertEqual(counts,[int(r['count']) for r in rows])
            for j,r in enumerate(rows):
                ref=positions[j]
                self.assertLessEqual(abs(mp.mpf(r['sum_position'])-ref),max(ref,mp.mpf('1e-1000'))*mp.mpf('1e-90'))
            metadata=json.loads(path.with_suffix('.csv.json').read_text())
            self.assertEqual((metadata['below'],metadata['above']),(1,1))
            bad=np.array([np.nan],dtype=np.float32)
            self.assertEqual(run.LIB.evaluate(bad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),1,str(path).encode()),5)

    def test_rank_without_float_underflow(self):
        xs=[mp.mpf('1e-900'),mp.mpf('2e-900'),mp.mpf('3e-900')]
        self.assertEqual(ranks(xs),[1,2,3])
        self.assertEqual(spearman(xs,list(reversed(xs))),-1)
        self.assertEqual(ranks([1,1,2]),[mp.mpf('1.5'),mp.mpf('1.5'),3])
        self.assertIsNone(spearman([1,1,1],[1,2,3]))
        self.assertIsNone(spearman([1,2],[1,2]))

    def test_sample_reconstruction(self):
        manifest=json.loads((OUT/'manifest.json').read_text())
        self.assertEqual(sha(DATA),manifest['dataset_sha256'])
        lines=DATA.read_text().splitlines()
        eligible=[i for i,t in enumerate(lines,1) if (s:=t.strip()) and not (s.startswith('=') and s.endswith('='))]
        self.assertEqual(random.Random(42).sample(eligible,100),manifest['draw_order_line_numbers'])
        self.assertEqual(len(manifest['samples']),100)
        self.assertEqual(len({p['line_number'] for p in manifest['samples']}),100)
        for p in manifest['samples']:
            self.assertEqual(lines[p['line_number']-1].strip(),p['text'])
            self.assertEqual(lines[p['article']['line_number']-1].strip(),p['article']['title'])
            self.assertEqual(len(p['token_ids']),p['effective_length'])

    def test_saved_tables_and_unions(self):
        curve=read_csv(OUT/'interval_curvature.csv')
        layers=read_csv(OUT/'interval_stats.csv');pooled=read_csv(OUT/'pooled_interval_stats.csv')
        self.assertEqual(len(layers),12*512);self.assertEqual(len(pooled),512)
        for r in layers+pooled:
            j=int(r['interval'])
            self.assertEqual(r['interval_mean_curvature'],curve[j]['interval_mean_curvature'])
            self.assertGreater(mp.mpf(r['interval_mean_curvature']),0)
            if int(r['count'])==0:
                self.assertEqual(r['mae'],'');self.assertEqual(r['max_abs_error'],'');self.assertEqual(r['mean_t2_one_minus_t2'],'')
            else:
                self.assertLessEqual(mp.mpf(r['mae']),mp.mpf(r['max_abs_error']))
                self.assertTrue(0<=mp.mpf(r['mean_t2_one_minus_t2'])<=mp.mpf(1)/16)
        manifest=json.loads((OUT/'manifest.json').read_text())
        paragraph_sets=[set() for _ in range(512)];article_sets=[set() for _ in range(512)]
        for p in manifest['samples']:
            base=OUT/'batches'/f"sample_{p['sample_id']:03d}"
            occupied=set()
            for layer in range(12):
                occupied.update(int(r['interval']) for r in read_csv(base/f'layer_{layer:02d}.csv') if int(r['count']))
            for j in occupied:
                paragraph_sets[j].add(p['sample_id']);article_sets[j].add(p['article']['id'])
        for j,p in enumerate(pooled):
            rs=[layers[layer*512+j] for layer in range(12)]
            n=sum(int(r['count']) for r in rs)
            self.assertEqual(n,int(p['count']))
            self.assertEqual(int(p['paragraph_count']),len(paragraph_sets[j]))
            self.assertEqual(int(p['article_count']),len(article_sets[j]))
            if n:
                mean=mp.fsum(mp.mpf(r['sum_abs_error']) for r in rs if r['sum_abs_error'])/n
                self.assertLessEqual(abs(mp.mpf(p['mae'])-mean),mean*mp.mpf('1e-95'))


if __name__=='__main__':unittest.main()
