"""Check all proofs, frozen inputs, driver identity and raw memory traces before reporting."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

root=Path(sys.argv[1]).resolve()
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(root/'plan.json');assert sha(root/'plan.json')==(root/'plan.sha256').read_text().strip()
assert sha(root/'engine')==plan['engine_hash']
assert sha(root/'engine_source.rs')==plan['driver_hash']
cases={n:read(root/f'{n}.json') for n in ['TH','YC']}
for n,c in cases.items():
    assert sha(root/f'{n}.json')==plan['case_hashes'][n]
    assert c==read(Path(plan['source'])/f'{n}.json')
    assert read(root/f'check_{n}/checks.json')['passed']
assert cases['TH']['inputs']==cases['YC']['inputs']
assert all(x['kind']==1 and abs(x['x'])<6*2**22 for x in cases['TH']['inputs'])
records=[];keys={};formal_count=0
for r,order in enumerate(plan['orders'],1):
    for method,batch in order:
        p=root/f'round_{r:02}_{method}_{batch}';d=read(p/'timing.json');v=read(p/'independent_verification.json')
        assert read(p/'public.json')==cases[method]['inputs']
        assert d['inputs']==30000 and d['batch_size']==batch
        assert d['table_rows']==(50 if method=='TH' else 512)
        expected_rows=32768 if batch==30000 else (256 if method=='TH' else 1024)
        assert d['domain_rows']==expected_rows
        assert [d[k] for k in ['advice_columns','fixed_columns','lookup_arguments','degree']]==[46,9,38,5]
        assert d['formal_proofs']==(30000+batch-1)//batch
        assert d['padded_inputs']==d['formal_proofs']*batch-30000
        assert sum(x['real_inputs'] for x in d['batches'])==30000
        assert [x['offset'] for x in d['batches']]==list(range(0,30000,batch))
        assert abs(sum(x['proof_seconds'] for x in d['batches'])-d['total_prove_seconds'])<1e-8
        assert sum(x['proof_bytes'] for x in d['batches'])==d['total_proof_bytes']
        for b in d['batches']: assert (p/f'batch_{b["batch"]:05}.proof').stat().st_size==b['proof_bytes']
        assert v['passed'] and v['warmup_verified'] and not v['loaded_witness']
        assert v['formal_proofs']==d['formal_proofs']
        assert all(x['verified'] and x['wrong_output_rejected'] for x in v['checks'])
        formal_count+=d['formal_proofs']
        trace=read(p/'formal_rss.json');assert max(x[1] for x in trace)==d['peak_rss_bytes']
        assert d['process_lifetime_peak_rss_bytes']>=d['peak_rss_bytes']
        key=(method,batch);h=sha(p/'vk.bin');assert key not in keys or keys[key]==h;keys[key]=h
        records.append(dict(round=r,method=method,batch=batch,domain_rows=expected_rows,proofs=d['formal_proofs'],prove_seconds=d['total_prove_seconds'],wall_seconds=d['formal_wall_seconds'],verify_seconds=v['valid_verify_seconds'],lifetime_peak_MiB=d['process_lifetime_peak_rss_bytes']/2**20,formal_sampled_peak_MiB=d['peak_rss_bytes']/2**20))
summary={}
for method in ['YC','TH']:
    summary[method]={}
    for batch in [30000,192]:
        rows=[r for r in records if r['method']==method and r['batch']==batch]
        assert len(rows)==4
        summary[method][str(batch)]=dict(prove_seconds=median(r['prove_seconds'] for r in rows),peak_memory_MiB=max(r['lifetime_peak_MiB'] for r in rows),formal_sampled_peak_MiB=max(r['formal_sampled_peak_MiB'] for r in rows),domain_rows=rows[0]['domain_rows'],proofs=rows[0]['proofs'],wall_seconds=median(r['wall_seconds'] for r in rows),verify_seconds=median(r['verify_seconds'] for r in rows))
    a,b=summary[method]['30000'],summary[method]['192']
    summary[method]['batch_memory_reduction_pct']=100*(1-b['peak_memory_MiB']/a['peak_memory_MiB'])
    summary[method]['batch_time_increase_pct']=100*(b['prove_seconds']/a['prove_seconds']-1)
summary['batch_TH_vs_YC_time_reduction_pct']=100*(1-summary['TH']['192']['prove_seconds']/summary['YC']['192']['prove_seconds'])
summary['verified_formal_proofs']=formal_count;summary['verified_warmup_proofs']=16
summary['source_plan_sha256']=sha(root/'plan.json')
summary['rounds']=records
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# 30,000 筆中央 GELU：一起做與每批 192 筆','',
'相同 30,000 筆量化後位於 (-6,6) 的 input，TH 50 列、YC 512 列，精度與原中央電路完全相同。4 threads，新程序串行執行，每組一次暖機；四輪平衡配置順序。每批 192 筆共157份，最後48筆有效輸入加144筆有約束的padding。',
'','| 方法 | 每批 | 每份電路列數 | 全部 proving time 秒 | 程序記憶體峰值 MiB | 證明份數 |','|---|---:|---:|---:|---:|---:|']
for method in ['YC','TH']:
    for batch in [30000,192]:
        d=summary[method][str(batch)];lines.append(f'| {method} | {batch} | {d["domain_rows"]} | {d["prove_seconds"]:.4f} | {d["peak_memory_MiB"]:.2f} | {d["proofs"]} |')
lines+=['','時間取四輪中位數，逐批加總 create_proof 到 finalize，不含輸入準備、建金鑰、暖機、寫檔與驗證。記憶體取四輪作業系統程序最高值的最大值，範圍涵蓋載入、建金鑰、暖機與全部正式批次，至正式結束；包含共用參數、原始輸入與記憶體配置保留。此口徑不同於前面30,000筆舊實驗的正式期間抽樣峰值，不跨報告計算減幅。',
'','分批保留每個原輸入的順序與完整公開輸出。共用參數與金鑰只建立一次，逐批重用；每份證明另程序驗證並拒絕錯誤輸出。未建立最終單份聚合證明，也非完整GPT-2推論證明。',
'',f'全部 {formal_count} 份正式證明與16份暖機驗證通過；原始輸入、來源指紋、電路欄位、逐批時間加總、原始RSS峰值與金鑰一致性核對通過。',
'','分批對兩方法都節省峰值記憶體，但總耗時可能增加；TH相對YC的同批次優勢不表示優於YC自行選出的最佳配置。本機非獨占，不作普遍性能保證。']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
(root/'audit.json').write_text(json.dumps(dict(passed=True,verified_formal_proofs=formal_count,verified_warmup_proofs=16,case_hashes=plan['case_hashes'],source_plan_sha256=sha(root/'plan.json'),driver_sha256=sha(root/'engine_source.rs')),indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='rounds'},indent=2))
