"""User-requested additional control: tail merging with Hermite only."""
import argparse,ctypes,hashlib,json
from pathlib import Path
import numpy as np
from numerics import S,save,make_cell,partition
from compare import metrics


def main(out):
    plan=out/'hermite_tails_extension_plan.json'
    assert not plan.exists(),'Use a new experiment or preserve the completed extension'
    save(plan,dict(reason='User requested tail-merged Hermite only after initial 9 configurations completed',
        initial_reports={kind:hashlib.sha256((out/f'{kind}_metrics.json').read_bytes()).hexdigest() for kind in ['gelu','exp']},
        intervals=[1,.5,.25],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        method='H_tails',changes='Only remove Remez from the existing tail-merged partition; same scales, endpoints and metrics'))
    lib=ctypes.CDLL(str((out/'integer_eval.dylib').resolve()));lib.evaluate.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];lib.evaluate.restype=ctypes.c_int
    results=[]
    for kind in ['gelu','exp']:
        settings=json.loads((out/f'{kind}_plan.json').read_text());a,b=[int(v*S) for v in settings['table_domain']];central=[int(v*S) for v in settings['central']]
        for h in [1.,.5,.25]:
            name=f'{kind}_H_tails_h{h:g}';nodes=sorted({a,b,*partition(*central,int(h*S))})
            cells=[make_cell(kind,l,r,False) for l,r in zip(nodes,nodes[1:])]
            report,ys=metrics(kind,cells,lib,settings['domain']);report.update(id=name,kind=kind,method='H_tails',interval=h)
            assert not (out/(name+'.json')).exists()
            save(out/(name+'.json'),dict(id=name,settings=settings,cells=cells,metrics=report,extension_plan=plan.name))
            np.save(out/(name+'_outputs.npy'),ys);results.append(report)
            print(json.dumps(report),flush=True)
    save(out/'hermite_tails_metrics.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
