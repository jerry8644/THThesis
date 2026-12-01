"""Additional HR tail-merged intervals 2/4 and matched uniform H controls."""
import argparse,ctypes,hashlib,json
from pathlib import Path
import numpy as np
from numerics import S,save,make_cell,partition
from compare import metrics


def main(out):
    plan=out/'wide_extension_plan.json';assert not plan.exists()
    save(plan,dict(reason='User requests HR tail-merged central intervals 2 and 4; matched H uniform controls added for comparison',
        intervals=[2,4],methods=['H_uniform','HR_tails'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        initial_metrics_hashes={kind:hashlib.sha256((out/f'{kind}_metrics.json').read_bytes()).hexdigest() for kind in ['gelu','exp']},
        unchanged='full domains, central boundaries, input/coefficient/output scales and error definition'))
    lib=ctypes.CDLL(str((out/'integer_eval.dylib').resolve()));lib.evaluate.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];lib.evaluate.restype=ctypes.c_int
    results=[]
    for kind in ['gelu','exp']:
        settings=json.loads((out/f'{kind}_plan.json').read_text())
        settings=dict(settings,intervals=[2,4],original_settings_plan=f'{kind}_plan.json',extension_plan=plan.name)
        a,b=[int(v*S) for v in settings['table_domain']];central=[int(v*S) for v in settings['central']]
        for h in [2.,4.]:
            for method in ['H_uniform','HR_tails']:
                name=f'{kind}_{method}_h{h:g}'
                nodes=partition(a,b,int(h*S)) if method=='H_uniform' else sorted({a,b,*partition(*central,int(h*S))})
                cells=[make_cell(kind,l,r,method=='HR_tails') for l,r in zip(nodes,nodes[1:])]
                report,ys=metrics(kind,cells,lib,settings['domain']);report.update(id=name,kind=kind,method=method,interval=h)
                assert not (out/(name+'.json')).exists()
                save(out/(name+'.json'),dict(id=name,settings=settings,cells=cells,metrics=report,extension_plan=plan.name))
                np.save(out/(name+'_outputs.npy'),ys);results.append(report);print(json.dumps(report),flush=True)
    save(out/'wide_metrics.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
