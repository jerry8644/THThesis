"""Audit full-data errors, repaired heads and new proofs; one grouped chat table."""
import argparse,hashlib,json,math,shutil,statistics
from pathlib import Path
import numpy as np
from numerics import save

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SUP=str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
def sci(v):
    a,b=f'{v:.5e}'.split('e');return a+' × 10'+str(int(b)).translate(SUP)

def main(out):
    out=out.resolve();prep=read(out/'preparation.json');original=Path(prep['original'])
    data=out/'empirical';errors=read(data/'results.json');distribution=read(data/'distributions.json')
    assert errors['all_passed'] and errors['paragraphs']==2185 and errors['main_configurations']==32 and errors['diagnostic_configurations']==8
    assert sha(data/'plan.json')==errors['plan_sha256']==(data/'plan.sha256').read_text().strip()
    assert sha(data/'input_chunks.jsonl')==errors['input_chunks_sha256'] and sha(data/'paragraph_metrics.jsonl')==errors['paragraph_metrics_sha256']
    assert read(data/'independent_reducer_checks.json')['all_passed']
    measured=errors['measurements'];byid={r['id']:r for r in measured}
    by={(r['kind'],r['method'],r['interval']):r for r in measured if not r['diagnostic_old_head']}
    # Reconstruct means and maxima from every saved paragraph, independently.
    totals={k:dict(count=0,sums=np.zeros(sum(r['kind']==k for r in measured),dtype=np.longdouble),
        maxima=np.zeros(sum(r['kind']==k for r in measured))) for k in ['gelu','exp']}
    paragraphs=0
    with (data/'paragraph_metrics.jsonl').open() as file:
        for i,line in enumerate(file):
            p=json.loads(line);assert p['sample']==i;paragraphs+=1
            for kind,r in p['functions'].items():
                totals[kind]['count']+=r['count'];totals[kind]['sums']+=np.array(r['absolute_error_sums'],dtype=np.longdouble)
                totals[kind]['maxima']=np.maximum(totals[kind]['maxima'],r['maximum_absolute_errors'])
    assert paragraphs==2185
    rawcounts={k:0 for k in totals};centrals={k:0 for k in totals};seen=set();proof_sample_chunks={}
    chosen=read(original/'ranges/plan.json')['proof_sample']
    with (data/'input_chunks.jsonl').open() as file:
        for line in file:
            chunk=json.loads(line);key=chunk['sample'],chunk['kind'],chunk['layer'];assert key not in seen;seen.add(key)
            assert 0<=key[0]<2185 and 0<=key[2]<12
            rawcounts[key[1]]+=chunk['count'];centrals[key[1]]+=chunk['central_count']
            if key[0]==chosen:proof_sample_chunks[key[1],key[2]]=chunk
    assert len(seen)==2185*12*2
    # Reconstruct the archived first 64-token proof sample independently.
    # Its raw and quantized input bytes must match the full-data stream exactly.
    archived=np.load(original/'ranges/proof_sample.npz')
    for layer in range(12):
        gx=np.ascontiguousarray(archived[f'gelu_{layer}'],dtype=np.float64).reshape(-1)
        scores=archived[f'scores_{layer}'].astype(np.float64);valid=archived[f'valid_{layer}']
        maximum=np.max(np.where(valid,scores,-np.inf),axis=-1,keepdims=True)
        ex=np.ascontiguousarray((scores-maximum)[valid])
        qs=np.rint(np.where(valid,scores,0)*2048).astype(np.int64)
        qm=np.max(np.where(valid,qs,np.iinfo(np.int64).min),axis=-1,keepdims=True)
        eq=np.ascontiguousarray((qs-qm)[valid])
        for kind,x,q in [('gelu',gx,np.rint(gx*2048).astype(np.int64)),('exp',ex,eq)]:
            record=proof_sample_chunks[kind,layer]
            assert hashlib.sha256(x.tobytes()).hexdigest()==record['raw_f64_sha256']
            assert hashlib.sha256(q.tobytes()).hexdigest()==record['quantized_i64_sha256']
    for kind,t in totals.items():
        rows=[r for r in measured if r['kind']==kind]
        assert t['count']==distribution[kind]['count']==rawcounts[kind]
        assert centrals[kind]==distribution[kind]['central_count']
        for i,r in enumerate(rows):
            assert r['input_count']==t['count']
            assert abs(float(t['sums'][i]/t['count'])-r['mean_absolute_error'])<1e-15
            assert t['maxima'][i]==r['maximum_absolute_error']
            name=r['id'].removesuffix('__old_head');folder=original if r['diagnostic_old_head'] else out/'cases'
            case=read(folder/(name+'.json'));w=r['maximum_witness'];q=w['quantized_input']
            c=next(c for c in case['cells'] if c['left']<=q<=c['left']+c['width'])
            t0=q-c['left'];width=c['width'];cs=c['coefficients']
            # Re-evaluate worst witness with unbounded integers, without outputs.npy.
            expected=c['left_value'] if t0==0 else c['right_value'] if t0==width else sum(cs[k]*t0**k*width**(3-k) for k in range(4))//(128*width**3)
            assert expected==w['integer_output']
    replay=read(data/'replay.json');old=read(original/'ranges/replay.json')
    assert len(replay)==len(old)==2185
    for a,b in zip(replay,old):assert a['sample']==b['sample'] and a['tokens']==b['tokens'] and a['loss']==b['loss'] and a['matched'] and b['matched']
    # Frozen source cases and all repaired outputs must still be unchanged.
    for entry in prep['entries']:
        name=entry['id'];assert sha(out/'cases'/(name+'.json'))==entry['case_sha256']
        assert sha(out/'cases'/(name+'_outputs.npy'))==entry['outputs_sha256']
    repair=read(out/'head_repair.json');assert repair['all_passed'] and len(repair['changes'])==8
    # New circuit results use the repaired exp coefficients, not the old timings.
    proofroot=out/'proof_benchmark';timing=read(proofroot/'summary.json');plan=read(proofroot/'plan.json')
    assert timing['all_passed'] and sha(proofroot/'plan.json')==timing['plan_sha256']
    assert plan['previous_summary_sha256']==sha(out/'comparison_summary.json')
    originalplan=read(original/'proving_time/plan.json');proofchecks=[];table=[]
    for g,previous in zip(plan['groups'],originalplan['groups']):
        for key in ['id','methods','counts','input_counts','total_inputs','order']:assert g[key]==previous[key]
        bits=g['digit_bits'];assert 2**bits==g['range_lookup_rows']
        for method in g['methods']:
            folder=proofroot/g['id'];case=read(folder/(method+'.json'));oldcase=read(original/'proving_time'/g['id']/(method+'.json'))
            assert sha(folder/(method+'.json'))==g['case_hashes'][method]
            assert [(i['kind'],i['x']) for i in case['inputs']]==[(i['kind'],i['x']) for i in oldcase['inputs']]
            for kind,n in [('gelu',1),('exp',2)]:
                expected=read(out/'cases'/f"{kind}_{method}_h{g['interval']:g}.json")['cells']
                found=[c for c in case['cells'] if c['kind']==n]
                assert found==[{k:c[k] for k in found[0]} for c in expected]
                assert len(found)>=2**bits
                assert sum(i['kind']==n for i in case['inputs'])==min(v[str(n)] for v in g['counts'].values())
            checked=folder/f'correctness_{method}';v=read(checked/'verification.json');ind=read(checked/'independent_verification.json')
            assert v['passed'] and ind['passed'] and not ind['loaded_witness']
            assert len(v['witness_tampering_rejected'])==16 and v['boundary_operations_checked']>0
            assert v['wrong_public_rejected'] and v['corrupt_proof_rejected'] and v['changed_table_key_rejected']
            times=[]
            for turn in range(1,7):
                run=folder/f'round_{turn}_{method}';v=read(run/'timing.json');ind=read(run/'independent_verification.json')
                assert ind['passed'] and ind['proofs_checked']==2 and not ind['loaded_witness']
                assert read(run/'public.json')==case['inputs']
                assert v['range_lookup_rows']==2**bits and v['function_rows']==len(case['cells']) and v['inputs']==len(case['inputs'])
                assert v['domain_rows']==2**v['k'] and v['advice_columns']==16+352//bits
                assert len(v['trials'])==2 and v['trials'][0]['warmup'] and not v['trials'][1]['warmup']
                for trial in v['trials']:
                    assert trial['verified'] and trial['wrong_output_rejected']
                    assert (run/f"trial_{trial['trial']}.proof").stat().st_size==trial['proof_bytes']
                times.append(v['trials'][1]['seconds'])
            t=next(r for r in timing['measurements'] if r['group']==g['id'] and r['method']==method)
            assert t['seconds']==times and t['median_seconds']==statistics.median(times)
            gm,em=by['gelu',method,g['interval']],by['exp',method,g['interval']]
            table.append(dict(**t,gelu_mean_absolute_error=gm['mean_absolute_error'],gelu_maximum_absolute_error=gm['maximum_absolute_error'],
                exp_mean_absolute_error=em['mean_absolute_error'],exp_maximum_absolute_error=em['maximum_absolute_error']))
            proofchecks.append(dict(group=g['id'],method=method,passed=True))
    assert len(proofchecks)==19 and timing['formal_proofs']==114 and timing['warmup_proofs']==114
    names={'H_uniform':'YC 對照 H','HR_uniform':'TH H＋R','H_tails':'TH 合併 H','HR_tails':'TH 合併 H＋R'}
    lines=['# 全量實際輸入：平均與最大絕對誤差、聯合證明成本','',
        '全部 2,185 段、12 層，共用同一精確 erf GELU 模型的輸入；逐段原始 loss 與 top-1 完全重現。',
        f"GELU 共 {distribution['gelu']['count']:,} 筆；exp 共 {distribution['exp']['count']:,} 筆。每個 scalar 輸入等權重，未抽樣、未用區間長度或直方圖近似權重。",
        '平均絕對誤差為全量實際輸入 abs(量化近似輸出−精確函數值) 的平均；最大絕對誤差為同一批實際輸入中的最大值，並非整個連續範圍最壞值。',
        'GELU 輸入先按2048取最近偶數；exp 沿用既有 proof 流程，原始 attention scores 先按2048取整再減去列最大值。精確 exp 參考仍取未量化 scores 減最大值。',
        'H＝Hermite，H＋R＝Hermite＋Remez。合併組的 GELU 仍左右尾各一格；exp 僅左頭一格，頭區改為零係數，中央依 H／H＋R，−8 共同端點保留原取整輸出。',
        '全量誤差使用所有輸入；proving time 的輸入數則仍依每個函數 min(YC Hermite rows, TH rows)，同區塊輸入完全相同。',
        '時間為6次正式中位數，1次暖機/程序，4threads；排除準備、setup、keygen、驗證及寫檔。電路列數為包含原64列保留量後的2^k容量。','',
        '| 實驗區塊／方法 | Hermite 表列數（GELU＋exp＝合計） | 範圍表列數 | 電路列數 | proving 輸入數 | GELU 平均絕對誤差 | GELU 最大絕對誤差 | exp 平均絕對誤差 | exp 最大絕對誤差 | proving time（秒） | 時間減少 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in plan['groups']:
        title='① 同分割' if g['id'].startswith('A') else '② 合併區間' if g['id'].startswith('B') else '③ 合併區間，較大 interval'
        lines.append(f"| **{title}；interval＝{g['interval']:g}** | | | | | | | | | | |")
        for method in g['methods']:
            r=next(r for r in table if r['group']==g['id'] and r['method']==method)
            errs=' | '.join(sci(r[k]) for k in ['gelu_mean_absolute_error','gelu_maximum_absolute_error','exp_mean_absolute_error','exp_maximum_absolute_error'])
            delta='—' if method=='H_uniform' else f"{r['time_reduction_percent']:.1f}%"
            lines.append(f"| {names[method]} | {r['gelu_rows']}＋{r['exp_rows']}＝{r['total_coefficient_rows']} | {r['range_lookup_rows']} | **{r['domain_rows']}** | {r['total_inputs']} | {errs} | {r['median_seconds']:.4f} | {delta} |")
    diagnostics=[]
    for r in measured:
        if r['diagnostic_old_head']:
            new=byid[r['id'].removesuffix('__old_head')]
            diagnostics.append(dict(id=new['id'],old_mean=r['mean_absolute_error'],new_mean=new['mean_absolute_error'],
                old_max=r['maximum_absolute_error'],new_max=new['maximum_absolute_error']))
    lines.extend(['',
        f"實際中央占比：GELU [-4,4] 為 {distribution['gelu']['central_fraction']*100:.6f}%；exp [-8,0] 為 {distribution['exp']['central_fraction']*100:.6f}%。",
        'exp 頭區修正依 exp(-8)<1/2048 決定，沒有查看全量結果後調參；舊8組頭區同批完整重算並保存在 head_comparison.json。',
        '19組正確性 proof、全部邊界與每組16種竄改檢查通過；114正式＋114暖機proof均在另一程序獨立驗證。',
        'YC 是共同量化倍率的四係數控制版，未逐位重跑原YCRepo endpoint/slope編碼。GELU與exp在同一電路；不含完整softmax、模型或輸入來源的證明。',
        '所有方法使用固定精確模型的相同輸入，近似不回饋到後續層；這是函數誤差，不是各近似模型PPL。',
        '本輪不修改原先連續範圍誤差、proof與模型總覽；微小時間差不宣稱穩定優勢，跨區塊因範圍檢查寬度不同不可直接歸因於格數。'])
    save(out/'head_comparison.json',diagnostics)
    save(out/'completion_evidence.json',dict(all_passed=True,full_paragraphs=2185,main_configs=32,diagnostic_old_head_configs=8,
        counts=rawcounts,all_chunk_records=2185*12*2,paragraph_scores_recomputed=True,maximum_witnesses_recomputed=True,
        original_proof_inputs_unchanged=True,archived_full_proof_sample_raw_and_quantized_bytes_matched=True,
        proof_checks=proofchecks,correctness_proofs=19,formal_proofs=114,warmup_proofs=114))
    (out/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n')
    save(out/'final_results.json',dict(all_passed=True,rows=table,distributions=distribution,
        completion_sha256=sha(out/'completion_evidence.json'),table_sha256=sha(out/'FINAL_RESULTS.md')))
    shutil.copyfile(Path(__file__),out/'source'/Path(__file__).name)
    for name in ['README.txt','numerics.py','prove.py']:
        shutil.copyfile(Path(__file__).parent/name,out/'source'/name)
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
