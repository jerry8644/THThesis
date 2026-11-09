"""Validate frozen partitions, run checks, and (only when authorized) time proofs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'scripts/gelu_proof_bench/src/bin/b_weight_mixed_bench.rs'
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/b_weight_mixed_bench'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')


def validate(out):
    plan=read(out/'plan.json');assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    masks=np.load(out/'source/masks.npz');xs=np.load(out/'inputs.npz')['quantized'].reshape(-1).tolist()
    reference=read(out/'coefficient_reference.json');affine=reference['affine_integer'];hermite=reference['hermite_integer']
    manifest=read(out/'input_manifest.json');assert sha(out/'inputs.npz')==manifest['inputs_sha256']
    for name in ['freeze.json','plan.json','affine_and_importance.npz','masks.npz','hermite.npz']:
        assert sha(out/'source'/name)==manifest['source_hashes'][name]
    report=[]
    for case_id,meta in plan['cases'].items():
        path=out/meta['file'];assert sha(path)==meta['sha256'];case=read(path)
        assert case['input_count']==len(xs)==36864
        keep=masks[case_id].reshape(-1).astype(bool);seen=set();merged=[None]*len(xs)
        for group in case['groups']:
            is_h=group['mode']=='hermite';indices=np.flatnonzero(keep if is_h else ~keep).tolist()
            assert group['indices']==indices
            assert group['inputs']==[xs[i] for i in indices]
            assert group['coefficients']==(hermite if is_h else [affine[i] for i in indices])
            assert len(group['expected_outputs'])==len(indices)
            for i,y in zip(indices,group['expected_outputs']):assert i not in seen;seen.add(i);merged[i]=y
        assert seen==set(range(36864))
        report.append(dict(case=case_id,all_coordinates_once=True,masks_match_frozen_model=True,
            all_public_inputs_match_common_pool=True,affine_coefficients_match_frozen_coordinate=True,
            recombined_output_sha256=hashlib.sha256(np.asarray(merged,dtype='<i8').tobytes()).hexdigest()))
    return plan,report


def command(args,log,env):
    with Path(log).open('w') as f:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env,check=True)


def checks(out):
    plan,report=validate(out);dest=out/'checks';dest.mkdir()
    source_files=[SOURCE,Path(__file__).resolve(),ROOT/'scripts/gelu_refine/prepare_b_weight_proof.py']
    for p in source_files:
        target=out/'source'/p.name
        if target.exists():assert sha(target)==sha(p)
        else:shutil.copy2(p,target)
    frozen=dict(plan_sha256=sha(out/'plan.json'),binary_sha256=sha(BINARY),
        source_files={str(p):sha(p) for p in source_files},cases={k:v['sha256'] for k,v in plan['cases'].items()})
    save(out/'check_freeze.json',frozen)
    save(out/'public_partition_protocol.json',dict(
        case_json_sha256={k:v['sha256'] for k,v in plan['cases'].items()},
        statement='Verifier supplies each group public X/Y in the frozen case JSON index order. Verification key fixes row formulas and affine coefficients; coordinate labels live in the authenticated public manifest, not in circuit instance columns.',
        validator='validate() reconstructs every group index from the frozen masks, checks all public X and fixed coefficients, and rejects missing/duplicate coordinates before checks, proving and reporting.',
        not_proven='No upstream matrix commitment or GPT-2 computation is proved by this isolated benchmark.'))
    env={**os.environ,'RAYON_NUM_THREADS':'4','B_WEIGHT_CHECKS_ONLY':'1'}
    for case,meta in plan['cases'].items():
        print('CHECK',case,flush=True)
        command([BINARY,out/meta['file'],dest/case,out/'params',0],dest/f'{case}.log',env)
        result=read(dest/case/'checks.json');assert result['passed']
    save(out/'partition_validation.json',dict(passed=True,cases=report))
    save(out/'preflight.json',dict(passed=True,check_freeze_sha256=sha(out/'check_freeze.json'),
        cases={case:sha(dest/case/'checks.json') for case in plan['cases']},no_timed_proofs=True))
    print('CODE READY; all Mock checks passed; no timed proofs',flush=True)


def run(out):
    plan,_=validate(out);freeze=read(out/'check_freeze.json');preflight=read(out/'preflight.json')
    assert preflight['passed'] and preflight['check_freeze_sha256']==sha(out/'check_freeze.json')
    assert freeze['binary_sha256']==sha(BINARY)
    for p,digest in freeze['source_files'].items():assert sha(p)==digest,p
    assert freeze['plan_sha256']==sha(out/'plan.json')
    env={**os.environ,'RAYON_NUM_THREADS':'4'};env.pop('B_WEIGHT_CHECKS_ONLY',None)
    runs=out/'runs';runs.mkdir()
    command([BINARY,'params',out/'params'],runs/'params.log',env)
    save(out/'execution_freeze.json',dict(check_freeze_sha256=sha(out/'check_freeze.json'),
        params_sha256={p.name:sha(p) for p in (out/'params').glob('*.bin')},rounds=plan['rounds']))
    for rd in plan['rounds']:
        for case in rd['order']:
            name=f"round_{rd['round']}_{case}"
            print('PROVE',name,flush=True)
            command([BINARY,out/plan['cases'][case]['file'],runs/name,out/'params',1],runs/f'{name}.log',env)
    report(out)


def report(out):
    plan,_=validate(out);summary={};rows=[];artifacts={};verification_keys={}
    for case in plan['cases']:
        case_rows=[]
        for rd in plan['rounds']:
            folder=out/'runs'/f"round_{rd['round']}_{case}";result=read(folder/'results.json')
            assert result['case']==case and result['input_count']==36864
            assert result['partition_no_missing_or_duplicate'] and result['proof_and_wrong_public_output_tamper_rejected']
            assert len(result['trials'])==2
            for trial in result['trials']:
                assert trial['verified'] and trial['proof_count']==plan['cases'][case]['proofs_per_trial']
                assert trial['proving_seconds']==trial['hermite_proving_seconds']+trial['affine_proving_seconds']
                trace=read(folder/f"trial_{trial['trial']}_memory.json")
                assert max(v['resident_bytes'] for v in trace)==trial['peak_proving_resident_bytes']
                assert trace[0]['seconds']==0 and all(a['seconds']<=b['seconds'] for a,b in zip(trace,trace[1:]))
                paths=[folder/f"trial_{trial['trial']}_hermite.proof"]
                if trial['proof_count']==2:paths.append(folder/f"trial_{trial['trial']}_affine.proof")
                assert sum(p.stat().st_size for p in paths)==trial['proof_bytes']
                for p in paths+[folder/f"trial_{trial['trial']}.json",folder/f"trial_{trial['trial']}_memory.json"]:artifacts[str(p.relative_to(out))]=sha(p)
                if not trial['warmup']:case_rows.append(dict(case=case,round=rd['round'],**trial))
            for mode in ['hermite','affine']:
                if (folder/f'{mode}.vk').exists():
                    digest=sha(folder/f'{mode}.vk');key=f'{case}/{mode}'
                    if key in verification_keys:assert verification_keys[key]==digest
                    verification_keys[key]=digest
                    artifacts[str((folder/f'{mode}.vk').relative_to(out))]=digest
        assert len(case_rows)==6;rows.extend(case_rows)
        summary[case]=dict(hermite_operations=plan['cases'][case]['hermite_count'],affine_operations=plan['cases'][case]['affine_count'],
            proofs_per_trial=plan['cases'][case]['proofs_per_trial'],
            median_proving_seconds=statistics.median(r['proving_seconds'] for r in case_rows),
            median_verification_seconds=statistics.median(r['verify_seconds'] for r in case_rows),
            max_sampled_rss_mib=max(r['peak_proving_resident_bytes'] for r in case_rows)/1048576,
            median_sampled_rss_mib=statistics.median(r['peak_proving_resident_bytes'] for r in case_rows)/1048576,
            proof_bytes=sorted(set(r['proof_bytes'] for r in case_rows)),
            maximum_sampling_gap_seconds=max(r['max_sampling_gap_seconds'] for r in case_rows))
    baseline=summary['all_hermite'];pairs=[]
    for case in ['lowB_768','lowB_1536']:
        for rd in plan['rounds']:
            b=next(r for r in rows if r['case']=='all_hermite' and r['round']==rd['round']);a=next(r for r in rows if r['case']==case and r['round']==rd['round'])
            pairs.append(dict(case=case,round=rd['round'],time_ratio=a['proving_seconds']/b['proving_seconds'],memory_ratio=a['peak_proving_resident_bytes']/b['peak_proving_resident_bytes']))
        summary[case]['time_change_pct']=100*(summary[case]['median_proving_seconds']/baseline['median_proving_seconds']-1)
        summary[case]['max_rss_change_pct']=100*(summary[case]['max_sampled_rss_mib']/baseline['max_sampled_rss_mib']-1)
        summary[case]['faster_rounds']=sum(r['time_ratio']<1 for r in pairs if r['case']==case)
        summary[case]['lower_rss_rounds']=sum(r['memory_ratio']<1 for r in pairs if r['case']==case)
    save(out/'comparison_summary.json',dict(cases=summary,formal_trials=rows,paired_rounds=pairs,verification_key_sha256=verification_keys,each_case_uses_identical_vk_across_rounds=True))
    save(out/'artifact_hashes.json',artifacts)
    lines=['# 固定B權重通道分組：局部activation證明成本','',
        '每次完整涵蓋相同36,864筆（12層×3072通道）；全Hermite為1份proof，混合為固定Hermite與affine兩份proof。兩份時間、驗證時間、proof bytes相加，RSS取同一程序連續產生兩份proof時的最高抽樣值。','',
        '| 配置 | Hermite / affine 次數 | proof數 | 時間中位秒 | 最高抽樣RSS MiB | 驗證中位秒 | proof bytes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for case,s in summary.items():lines.append(f"| {case} | {s['hermite_operations']} / {s['affine_operations']} | {s['proofs_per_trial']} | {s['median_proving_seconds']:.6f} | {s['max_sampled_rss_mib']:.3f} | {s['median_verification_seconds']:.6f} | {s['proof_bytes']} |")
    lines+=['','六輪順序涵蓋三配置全部排列；每配置每輪新程序、一次暖機及一次正式，不排除較慢結果。',
        '全部使用[-64,64]、Hermite interval=0.5、S=2^24/C=2^40與最後一次floor。affine係數固定在verification key；通道順序由核對凍結mask的公開索引清單綁定，全部公開X/Y對回原始座標。索引標籤本身不在電路欄位；沒有以關閉selector冒充刪除成本。',
        'RSS包含兩組參數、keys、witnesses及配置器保留空間；setup/keygen不計入proving time，setup及keygen成本另保存在原始紀錄。RSS不是保證瞬時峰值。',
        '這是不同近似模型的局部activation成本比較，不是同品質比較。模型PPL是原float32/float64運算，本輪proof是獨立固定點版本；preparation_validation.json另列固定點與原浮點公式差異。',
        '共同輸入來自精確模型的一段calibration文字最後token，不是各混合模型傳播後的實際中間輸入。沒有證明完整矩陣乘法或GPT-2，也沒有完整模型加速結論。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['checks','run','report']);p.add_argument('output',type=Path);a=p.parse_args()
    globals()[a.action](a.output.resolve())
