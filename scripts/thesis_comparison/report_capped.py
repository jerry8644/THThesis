"""Audit the capped-range rerun and produce one grouped Markdown table."""
import argparse, hashlib, json, shutil, statistics
from pathlib import Path
from numerics import save

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def main(dest):
    dest=dest.resolve();plan=read(dest/'plan.json');summary=read(dest/'summary.json')
    original=Path(plan['original']);oldplan=read(original/'proving_time/plan.json')
    assert sha(dest/'plan.json')==summary['plan_sha256']==(dest/'plan.sha256').read_text().strip()
    assert sha(original/'proving_time/plan.json')==plan['previous_plan_sha256']
    assert sha(original/'comparison_summary.json')==plan['previous_summary_sha256']
    metrics={(m['kind'],m['method'],m['interval']):m for m in read(original/'comparison_summary.json')['measurements']}
    rows=[];audit=[]
    for g,old in zip(plan['groups'],oldplan['groups']):
        for key in ['id','methods','counts','input_counts','total_inputs','order','case_hashes']:
            assert g[key]==old[key],key
        bits=g['digit_bits'];cap=min(n for v in g['counts'].values() for n in v.values())
        assert bits==max(b for b in [1,2,4,8] if 2**b<=cap)
        common=None
        for method in g['methods']:
            folder=dest/g['id'];casefile=folder/f'{method}.json';case=read(casefile)
            assert sha(casefile)==g['case_hashes'][method]==sha(original/'proving_time'/g['id']/casefile.name)
            selected=[(i['kind'],i['x']) for i in case['inputs']]
            if common is None:common=selected
            else:assert common==selected
            assert len(case['inputs'])==g['total_inputs']
            for kind in ['1','2']:
                count=sum(c['kind']==int(kind) for c in case['cells'])
                n=sum(i['kind']==int(kind) for i in case['inputs'])
                assert count==g['counts'][method][kind]>=2**bits
                assert n==g['input_counts'][kind]==min(v[kind] for v in g['counts'].values())
            boundary=read(folder/f'{method}_boundaries.json')
            assert sha(folder/f'{method}_boundaries.json')==g['correctness_case_hashes'][method]
            assert boundary['cells']==case['cells'] and boundary['inputs']==case['inputs']
            checked=folder/f'correctness_{method}';proof=read(checked/'verification.json');ind=read(checked/'independent_verification.json')
            assert proof['passed'] and ind['passed'] and not ind['loaded_witness']
            assert proof['boundary_operations_checked']==len(boundary['boundary_inputs'])>0
            assert len(proof['witness_tampering_rejected'])==16
            assert proof['wrong_public_rejected'] and proof['corrupt_proof_rejected'] and proof['changed_table_key_rejected']
            assert proof['physical_range_rows']==2**bits and proof['digit_bits']==bits
            assert read(checked/'public.json')==case['inputs']
            seconds=[]
            for turn in range(1,7):
                trialdir=folder/f'round_{turn}_{method}';raw=read(trialdir/'timing.json');ind=read(trialdir/'independent_verification.json')
                assert ind['passed'] and ind['proofs_checked']==2 and not ind['loaded_witness']
                assert read(trialdir/'public.json')==case['inputs']
                assert raw['inputs']==len(case['inputs']) and raw['function_rows']==len(case['cells'])
                assert raw['range_lookup_rows']==2**bits and raw['digit_bits']==bits
                needed=max(len(case['cells']),len(case['inputs']),2**bits)+64
                assert raw['domain_rows']==2**raw['k']==2**((needed-1).bit_length())
                assert raw['advice_columns']==16+352//bits and raw['lookup_arguments']==1+352//bits
                assert len(raw['trials'])==2 and raw['trials'][0]['warmup'] and not raw['trials'][1]['warmup']
                for trial in raw['trials']:
                    assert trial['verified'] and trial['wrong_output_rejected']
                    assert (trialdir/f"trial_{trial['trial']}.proof").stat().st_size==trial['proof_bytes']
                seconds.append(raw['trials'][1]['seconds'])
            t=next(r for r in summary['measurements'] if r['group']==g['id'] and r['method']==method)
            assert t['seconds']==seconds and t['median_seconds']==statistics.median(seconds)
            gm,em=[metrics[k,method,g['interval']] for k in ['gelu','exp']]
            assert gm['table_rows']==t['gelu_rows'] and em['table_rows']==t['exp_rows']
            base=next(r for r in summary['measurements'] if r['group']==g['id'] and r['method']=='H_uniform')
            rows.append(dict(**t,gelu_mae=gm['mean_absolute_error'],exp_mae=em['mean_absolute_error'],
                coefficient_row_reduction_percent=100*(1-t['total_coefficient_rows']/base['total_coefficient_rows']),
                circuit_row_reduction_percent=100*(1-t['domain_rows']/base['domain_rows']),
                gelu_mae_reduction_percent=100*(1-gm['mean_absolute_error']/metrics['gelu','H_uniform',g['interval']]['mean_absolute_error']),
                exp_mae_reduction_percent=100*(1-em['mean_absolute_error']/metrics['exp','H_uniform',g['interval']]['mean_absolute_error'])))
            audit.append(dict(group=g['id'],method=method,passed=True,boundary_inputs=len(boundary['boundary_inputs']),tampering_checks=16))
    assert len(rows)==len(audit)==19
    assert summary['correctness_proofs']==19 and summary['formal_proofs']==114 and summary['warmup_proofs']==114
    names={'H_uniform':'YC 對照 H','HR_uniform':'TH H＋R','H_tails':'TH 合併尾區 H','HR_tails':'TH 合併尾區 H＋R'}
    lines=['# 範圍表不超過 Hermite 表：重新量測結果','',
        'H＝純 Hermite；H＋R＝Hermite＋Remez。Hermite 表列數以 GELU＋exp＝合計表示。',
        '兩個平均絕對誤差欄皆以 ×10^-6 表示；沿用已驗證的完整範圍、量化後數值。',
        '電路列數是實際 proving 容量 2^k，包含保留空間；不是 Hermite 列數與範圍表列數直接相加。',
        'proving time 為六輪正式量測中位數，排除 setup、keygen、準備輸入、驗證與寫檔。時間減少率只與同區塊 YC 對照比較。','',
        '| 實驗區塊／方法 | Hermite 表列數（G＋E） | 範圍表列數 | 電路列數 | 輸入數 | GELU MAE ×10^-6 | exp MAE ×10^-6 | proving time（秒） | 時間減少 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in plan['groups']:
        title=('同分割：Remez 效果' if g['id'].startswith('A') else '合併尾區：三方法比較' if g['id'].startswith('B') else '合併尾區：較大 interval')
        lines.append(f"| **{title}；interval＝{g['interval']:g}** | | | | | | | | |")
        for method in g['methods']:
            r=next(r for r in rows if r['group']==g['id'] and r['method']==method)
            delta='—' if method=='H_uniform' else f"{r['time_reduction_percent']:+.1f}%"
            lines.append(f"| {names[method]} | {r['gelu_rows']}＋{r['exp_rows']}＝{r['total_coefficient_rows']} | {r['range_lookup_rows']} | **{r['domain_rows']}** | {r['total_inputs']} | {r['gelu_mae']*1e6:.3f} | {r['exp_mae']*1e6:.3f} | {r['median_seconds']:.4f} | {delta} |")
    lines.extend(['',
        '固定倍率：輸入／輸出 2048，係數 262144。每種函數的輸入數仍取 min(YC 表列數, TH 表列數)，且同區塊沿用原始完全相同輸入。',
        '範圍表每區塊統一使用 2、4、16 或 256 列；均不超過任一方法的 GELU 表或 exp 表。整數分段方式共用，原 32／48／96 位元界限不變；較小的表需要較多檢查欄位，不能只按列數推算速度。',
        '電路容量沿用原 max(函數表列數,輸入數,範圍表列數)+64 再向上取 2 次方的規則；64 是本實作保留量，不宣稱最小可行容量。',
        'GELU：完整 [-64,64]、中央 [-4,4]；exp：完整 [-146.853099823,0]、中央 [-8,0]。尾區誤差包含在完整範圍 MAE。',
        'YC 是固定共同倍率的四係數對照版，不是原始 YCRepo 編碼逐位重跑。exp 保留先前所有方法必要的非負常數項修正。',
        '19 組正確性證明、全部邊界與相鄰刻度、每組16項竄改檢查通過；114正式＋114暖機證明全部獨立驗證。GELU 與 exp 同一電路，但未證明完整 softmax 或模型。',
        '數值誤差與係數不變，沿用原始已驗證結果；本輪只重跑電路正確性與 proving time。微小時間差不能直接視為穩定加速。'])
    save(dest/'audit.json',dict(all_passed=True,unchanged_case_bytes=True,unchanged_quantization=True,unchanged_input_rule=True,
        range_cap_for_each_function=True,same_range_policy_within_block=True,checks=audit,
        correctness_proofs=19,formal_proofs=114,warmup_proofs=114))
    (dest/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n')
    save(dest/'final_results.json',dict(all_passed=True,rows=rows,audit_sha256=sha(dest/'audit.json'),table_sha256=sha(dest/'FINAL_RESULTS.md')))
    shutil.copyfile(Path(__file__),dest/'source'/Path(__file__).name)
    save(dest/'artifact_hashes.json',{str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path);main(p.parse_args().destination)
