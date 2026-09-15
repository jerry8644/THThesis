"""Recalculate all real-input errors for an isolated step-size variant."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    out=args.out.resolve();source=out/'source';sys.path.insert(0,str(source))
    from uniform_stage import ROOT, save, sha
    from numerics import H, make_series
    old=ROOT/'results/gelu_curvature_hermite_mae/2026-09-09'
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['stage1']=='complete'
    previous=json.loads((old/'manifest.json').read_text());assert previous['status']=='complete'
    assert str(H)==manifest['settings']['h']
    manifest.update({'stage2':'running','samples':previous['samples'],'collection':previous['collection'],
                     'input_source_manifest_sha256':sha(old/'manifest.json'),
                     'stage2_driver_sha256':sha(Path(__file__))})
    save(out/'manifest.json',manifest)
    for sample,collected in zip(previous['samples'],previous['collection']):
        assert sample['sample_id']==collected['sample_id']
        raw=old/sample['raw_path'];assert sha(raw)==collected['sha256']
        target=out/sample['raw_path'];target.parent.mkdir(exist_ok=True)
        if not target.exists():target.symlink_to(os.path.relpath(raw,target.parent))
    print('Verified all 100 raw-array fingerprints; preparing new h-dependent coefficients',flush=True)
    series=[]
    for j in range(int(64/H)):
        series.append(make_series(j))
        if j%64==0:print(f'New series {j}/{int(64/H)}',flush=True)
    save(out/'series.json',series)
    (out/'series.txt').write_text(''.join(str(len(s['coefficients']))+'\n'+'\n'.join(s['coefficients'])+'\n' for s in series))
    binary=source/'evaluate.dylib'
    if not binary.exists():
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC','-I/opt/homebrew/opt/gmp/include',
                        '-L/opt/homebrew/opt/gmp/lib','-lgmp',str(source/'evaluate.cpp'),'-o',str(binary)],check=True)
    for command in [[sys.executable,str(source/'run.py'),'--pilot'],
                    [sys.executable,str(source/'run.py'),'--workers',str(args.workers)],
                    [sys.executable,str(source/'uniform_compare.py')]]:
        subprocess.run(command,check=True,cwd=ROOT)


if __name__=='__main__':main()
