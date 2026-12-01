"""Batch high precision evaluation, checkpointed at paragraph/layer boundaries."""
import argparse
import csv
import ctypes
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import mpmath as mp
from collect import OUT, ROOT, save, sha
from numerics import decimal, error, f, fp, H

LIB = None


def initialize():
    global LIB
    LIB = ctypes.CDLL(str(Path(__file__).with_name('evaluate.dylib')))
    LIB.initialize.argtypes = [ctypes.c_char_p]
    LIB.evaluate.argtypes = [ctypes.POINTER(ctypes.c_float),ctypes.c_size_t,ctypes.c_char_p]
    LIB.evaluate_one.argtypes = [ctypes.c_float,ctypes.c_char_p,ctypes.c_size_t]
    LIB.gmp_version_string.restype = ctypes.c_char_p
    assert LIB.initialize(str(OUT/'series.txt').encode()) == 0


def native_one(x):
    buf=ctypes.create_string_buffer(1024)
    assert LIB.evaluate_one(float(x),buf,1024)==0
    return mp.mpf(buf.value.decode())


def reference_checks():
    mp.mp.dps=170
    checks=[]
    for j in range(512):
        a=mp.mpf(-64)+j*H
        points=[a,a+H/2,a+H]
        row={'interval':j,'points':[]}
        for x in points:
            e80=error(x,80);e160=error(x,160);en=native_one(x)
            diff=abs(e80-e160)/e160 if e160 else abs(e80)
            native_diff=abs(en-e160)/e160 if e160 else abs(en)
            assert diff<=mp.mpf('1e-20') and native_diff<=mp.mpf('1e-20'),(j,x,diff,native_diff)
            row['points'].append({'x':str(x),'error_80':decimal(e80),'error_160':decimal(e160,165),
                                  'native_error':decimal(en,105),'relative_difference':decimal(diff),
                                  'native_relative_difference':decimal(native_diff),'passed':True})
        # Four endpoint constraints, using a stable negative-side residual on the positive side.
        with mp.workdps(160):
            left=a if a<0 else -a-H
            right=left+H
            def hermite(t):
                return (2*t**3-3*t*t+1)*f(left)+(t**3-2*t*t+t)*H*fp(left)+(-2*t**3+3*t*t)*f(right)+(t**3-t*t)*H*fp(right)
            residuals=[hermite(mp.mpf(0))-f(left),hermite(mp.mpf(1))-f(right),
                       mp.diff(hermite,mp.mpf(0))/H-fp(left),mp.diff(hermite,mp.mpf(1))/H-fp(right)]
            scales=[abs(f(left)),abs(f(right)),abs(fp(left)),abs(fp(right))]
            assert all(abs(r)<=max(s,mp.mpf('1e-1000'))*mp.mpf('1e-145') for r,s in zip(residuals,scales))
            row['four_endpoint_conditions_relative_residuals']=[decimal(abs(r)/max(s,mp.mpf('1e-1000'))) for r,s in zip(residuals,scales)]
        checks.append(row)
    save(OUT/'reference_checks.json',checks)


def process(sample_id):
    start=time.perf_counter()
    manifest=json.loads((OUT/'manifest.json').read_text())
    p=manifest['samples'][sample_id]
    dest=OUT/'batches'/f'sample_{sample_id:03d}'
    dest.mkdir(parents=True,exist_ok=True)
    done=dest/'done.json'
    if done.exists():
        previous=json.loads(done.read_text())
        assert previous['evaluator_sha256']==sha(Path(__file__).with_name('evaluate.dylib'))
        return previous
    raw=OUT/p['raw_path']
    collection=next(v for v in manifest['collection'] if v['sample_id']==sample_id)
    assert sha(raw)==collection['sha256']
    checks={}
    with np.load(raw) as arrays:
        assert len(arrays.files)==12
        for layer in range(12):
            a=np.ascontiguousarray(arrays[f'layer_{layer:02d}'].reshape(-1))
            assert a.dtype==np.float32 and np.isfinite(a).all()
            path=dest/f'layer_{layer:02d}.csv'
            if not path.exists() or not path.with_suffix('.csv.json').exists():
                code=LIB.evaluate(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),a.size,str(path).encode())
                assert code==0,code
            # Deterministic validation candidates retain original source coordinates.
            valid=(a>=-64)&(a<=64)
            indices=np.flatnonzero(valid)
            bins=np.minimum(np.floor(a[valid].astype(np.float64)*4).astype(int)+256,511)
            with open(path) as fobj:
                rows=list(csv.DictReader(fobj))
            assert np.array_equal(np.bincount(bins,minlength=512),[int(r['count']) for r in rows])
            metadata=json.loads(path.with_suffix('.csv.json').read_text())
            assert metadata['below']==int((a < -64).sum()) and metadata['above']==int((a > 64).sum())
            with mp.workdps(110):
                for grouped,direct in [('sum_abs_error','direct_sum_abs_error'),('sum_position','direct_sum_position')]:
                    total=mp.fsum(mp.mpf(r[grouped]) for r in rows)
                    assert abs(total-mp.mpf(metadata[direct]))<=max(abs(total),mp.mpf('1e-1000'))*mp.mpf('1e-90')
            order=np.argsort(bins,kind='stable')
            sorted_bins=bins[order]
            starts=np.r_[0,np.flatnonzero(np.diff(sorted_bins))+1]
            for s in starts:
                j=int(sorted_bins[s]);key=str(j)
                if key in checks:continue
                n=int(np.searchsorted(sorted_bins,j,side='right')-s)
                chosen=order[s+np.linspace(0,n-1,min(10,n),dtype=int)]
                checks[key]=[{'sample_id':sample_id,'layer':layer,'flat_index':int(indices[k]),
                              'token_position':int(indices[k]//3072),'channel':int(indices[k]%3072),
                              'float32_bits':int(a[indices[k]].view(np.uint32)),
                              'x_hex':float(a[indices[k]]).hex()} for k in chosen]
    record={'sample_id':sample_id,'seconds':time.perf_counter()-start,'inputs':collection['inputs'],
            'evaluator_sha256':sha(Path(__file__).with_name('evaluate.dylib')),
            'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'validation_candidates':checks}
    save(done,record)
    print(json.dumps({k:v for k,v in record.items() if k!='validation_candidates'}),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    (OUT/'batches').mkdir(exist_ok=True)
    if args.pilot:
        initialize()
        if not (OUT/'reference_checks.json').exists():reference_checks()
        r=process(0)
        manifest=json.loads((OUT/'manifest.json').read_text())
        total=sum(p['effective_length']*3072*12 for p in manifest['samples'])
        pilot={'first_sample':r['sample_id'],'first_sample_inputs':r['inputs'],'first_sample_seconds':r['seconds'],
               'first_sample_peak_rss_bytes':r['peak_rss_bytes'],'full_expected_inputs':total,
               'estimated_serial_seconds':r['seconds']*total/r['inputs'],
               'estimated_four_worker_seconds':r['seconds']*total/r['inputs']/4,
               'estimated_raw_bytes':total*4,'gmp_version':LIB.gmp_version_string().decode(),
               'note':'Estimate scales first selected paragraph cost; repeated float32 values are memoized without discarding occurrences.'}
        save(OUT/'pilot.json',pilot);print(json.dumps(pilot),flush=True)
    else:
        manifest=json.loads((OUT/'manifest.json').read_text());assert len(manifest['collection'])==100
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
            list(pool.map(process,range(100)))


if __name__=='__main__':
    main()
