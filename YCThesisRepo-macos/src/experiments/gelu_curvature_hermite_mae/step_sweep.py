"""Create isolated, reproducible variants of the audited two-stage experiment.

Only raw model inputs are reused. Every h-dependent integral, series, native
error batch, bin count, and comparison is computed again in the new directory.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).resolve().parent


def replace(text, before, after):
    assert before in text, before
    return text.replace(before, after)


def prepare(h):
    n = int(128/float(h)); half=n//2; inv=int(1/float(h)); power={1:0,2:1,4:2,8:3}[inv]
    run_date = '2026-09-22' if h == '1' else '2026-09-10'
    out=ROOT/'results/gelu_uniform_hermite_mae'/f'{run_date}-h{h}'
    source=out/'source';source.mkdir(parents=True,exist_ok=True)
    spec=ROOT/'docs/research/2026-09-09-gelu-curvature-hermite-mae-spec.md'
    text=spec.read_text().replace('0.25',h).replace('512',str(n)).replace('511',str(n-1))
    text='# h = '+h+' 重跑設定\n\n原始文件保留不變；本份設定適用兩階段完整重跑。原始模型輸入經指紋及模型重現驗證後重用；所有依賴 h 的誤差、格界與統計重新計算。附圖另提供 [-5,5] 視圖，四階導數圖取樣間隔維持 0.01，該曲線不依賴 h。\n\n'+text
    (out/'spec.md').write_text(text)
    names=['uniform_stage.py','uniform_summary.py','numerics.py','run.py','collect.py','uniform_compare.py','evaluate.cpp']
    for name in names:
        s=(SOURCE/name).read_text()
        if name in ['uniform_stage.py','collect.py']:
            s=replace(s,'ROOT = Path(__file__).resolve().parents[3]',f'ROOT = Path({str(ROOT)!r})')
            oldout="OUT = ROOT / 'results/gelu_uniform_hermite_mae/2026-09-09-v2'" if name=='uniform_stage.py' else "OUT = ROOT / 'results/gelu_curvature_hermite_mae/2026-09-09'"
            s=replace(s,oldout,'OUT = Path(__file__).resolve().parent.parent')
        if name=='uniform_summary.py':
            s=s.replace('重用既有實際輸入誤差批次並重新彙整對照','重用原始輸入，依本次 h 重新計算全部誤差批次並彙整对照')
            s=s.replace('所有原始陣列重新檢查形狀','所有誤差批次依新 h 重算；原始陣列重新檢查形狀')
            s=s.replace('既有 MAE 明確映射為 empirical_mae，未當成 U','本次實際誤差為新算的 empirical_mae，未當成 U')
        if name=='numerics.py':
            s=replace(s,"H = mp.mpf('0.25')",f"H = mp.mpf('{h}')")
            s=s.replace('range(512)',f'range({n})').replace('j < 256',f'j < {half}')
        if name=='run.py':
            s=s.replace('range(512)',f'range({n})')
            s=replace(s,'np.floor(a[valid].astype(np.float64)*4).astype(int)+256,511',f'np.floor(a[valid].astype(np.float64)*{inv}).astype(int)+{half},{n-1}')
            s=replace(s,'minlength=512',f'minlength={n}')
        if name=='evaluate.cpp':
            s=replace(s,'j<256',f'j<{half}')
            s=replace(s,'std::min(255, int(std::floor(double(neg)*4))+256)',f'std::min({half-1}, int(std::floor(double(neg)*{inv}))+{half})')
            s=replace(s,'(j+.5)*.25',f'(j+.5)*{h}')
            s=replace(s,'mpf_mul_2exp(z.v,z.v,2)',f'mpf_mul_2exp(z.v,z.v,{power})')
            s=replace(s,'std::array<Big,512>',f'std::array<Big,{n}>')
            s=replace(s,'std::array<uint64_t,512>',f'std::array<uint64_t,{n}>')
            s=replace(s,'std::min(511,int(std::floor(double(x)*4))+256)',f'std::min({n-1},int(std::floor(double(x)*{inv}))+{half})')
            s=replace(s,'-64+j*.25',f'-64+j*{h}')
            s=replace(s,'for(int j=0;j<512;j++)gmp_fprintf',f'for(int j=0;j<{n};j++)gmp_fprintf')
        if name=='uniform_compare.py':
            start=s.index("    for name,digest in old['numerical_evaluation']['source_sha256'].items():")
            end=s.index("    for name,digest in old['model_files_sha256'].items():",start)
            s=s[:start]+"    binary=Path(__file__).with_name('evaluate.dylib')\n    audit['source_code_sha256']={name:sha(Path(__file__).with_name(name)) for name in ['numerics.py','run.py','evaluate.cpp']}\n    audit['native_binary_sha256']=sha(binary)\n"+s[end:]
            s=replace(s,"Same fixed model, data, sampling, exact raw arrays, h, erf target, unquantized Hermite evaluator; new input-independent U computed separately.","Same model, data, sampling and exact raw arrays; h changed, all series, error batches, bins and statistics recomputed independently.")
            s=replace(s,"'mapping':{'mae':'empirical_mae'}","'mapping':{'new_native_error_batches':'empirical_mae'}")
            s=s.replace("(OLD/'series.json')","(OUT/'series.json')").replace("(OLD/'series.txt')","(OUT/'series.txt')").replace("sha(OLD/name) for name in ['series.json','series.txt']","sha(OUT/name) for name in ['series.json','series.txt']")
            s=replace(s,'range(256)',"range(int(64/float(manifest['settings']['h'])))")
            s=s.replace('==512',f'=={n}').replace('range(512)',f'range({n})').replace('minlength=512',f'minlength={n}')
            s=replace(s,'np.arange(513,dtype=np.float64)/4-64',f'np.arange({n+1},dtype=np.float64)/{inv}-64')
            s=replace(s,"base=OLD/'batches'", "base=OUT/'batches'")
            s=replace(s,"relative_to(OLD)","relative_to(OUT)")
            s=replace(s,"side='right')-1,511)",f"side='right')-1,{n-1})")
            s=replace(s,"min(511,int(mp.floor(mp.mpf(float(x))*4))+256)",f"min({n-1},int(mp.floor(mp.mpf(float(x))*{inv}))+{half})")
            s=replace(s,"    old_layers=read_csv(OLD/'interval_stats.csv');old_pooled=read_csv(OLD/'pooled_interval_stats.csv')\n",'')
            start=s.index("            old_row=old_pooled[j]")
            end=s.index("            records[layer].append",start)
            s=s[:start]+"            if n:\n                assert mean<=s['max'] and 0<=s['position']/n<=mp.mpf(1)/16\n"+s[end:]
            s=replace(s,"audit['checks']['old_empirical_statistics_reconstructed']=True", "audit['checks']['new_h_empirical_statistics_recomputed']=True")
            s=replace(s,"'source_precision_checks_sha256':sha(OLD/'precision_checks.json')", "'new_reference_checks_sha256':sha(OUT/'reference_checks.json')")
            s=replace(s,"'source_manifest_sha256':audit['source_manifest_sha256']", "'source_manifest_sha256':audit['source_manifest_sha256'],'empirical_errors_recomputed_for_h':manifest['settings']['h']")
        target=source/name
        if target.exists():assert target.read_text()==s, f'Changed source: use a fresh directory: {target}'
        else:target.write_text(s)
    return out


def run(command):
    subprocess.run(command,check=True,cwd=ROOT)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--h',choices=['1','0.5','0.125'],required=True)
    parser.add_argument('--stage',choices=['prepare','uniform','empirical'],required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();out=prepare(args.h);source=out/'source'
    if args.stage=='uniform':
        run([sys.executable,str(source/'uniform_stage.py'),'--h',args.h,'--out',str(out),'--spec',str(out/'spec.md'),'--workers',str(args.workers)])
    if args.stage=='empirical':
        run([sys.executable,str(SOURCE/'step_sweep_empirical.py'),str(out),'--workers',str(args.workers)])


if __name__=='__main__':main()
