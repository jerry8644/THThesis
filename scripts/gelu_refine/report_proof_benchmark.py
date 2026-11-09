"""Audit raw measured trials, report paired time and resident memory results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ORDER=['H1','HR3','H05','HR4','H025','HR5']
LABELS={'H1':'Hermite，interval=1','HR3':'Hermite + Remez 三次，interval=1',
        'H05':'Hermite，interval=0.5','HR4':'Hermite + Remez 四次，interval=1',
        'H025':'Hermite，interval=0.25','HR5':'Hermite + Remez 五次，interval=1'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,v):
    Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def main(out):
    if (out/'extensions.json').exists():
        extensions=json.loads((out/'extensions.json').read_text())
        if extensions.get('multicell'):
            from report_multicell_proof import combine
            return combine(out,Path(extensions['multicell']))
        from report_single_cell_proof import combine
        return combine(out,Path(extensions['single_cell']))
    assert json.loads((out/'run_complete.json').read_text())['all_six_completed']
    for name,digest in json.loads((out/'input_freeze.json').read_text()).items():
        assert sha(out/name)==digest,name
    freeze=json.loads((out/'execution_freeze.json').read_text())
    assert sha(out/'execution_freeze.json')==(out/'execution_freeze.sha256').read_text().strip()
    for name,digest in freeze['source_files'].items():
        assert sha(out/name)==digest,name
    common=None
    rows=[]
    raw=[]
    checks=[]
    for name in ORDER:
        case=json.loads((out/f'{name}.json').read_text())
        if common is None: common=case['inputs']
        assert case['inputs']==common
        r=json.loads((out/'runs'/name/'results.json').read_text())
        assert r['operations']==len(common)==16384
        assert r['k']==15 and r['threads']=='4'
        assert r['checks']['passed'] and len(r['checks']['rejected_mutations'])==10
        assert r['proof_tamper_and_wrong_public_output_rejected']
        assert len(r['trials'])==4
        for trial in r['trials']:
            n=trial['trial']
            assert trial==json.loads((out/'runs'/name/f'trial_{n}.json').read_text())
            assert trial['verified'] and trial['warmup']==(n==0)
            proof=out/'runs'/name/f'trial_{n}.proof'
            assert proof.stat().st_size==trial['proof_bytes']
            trace=json.loads((out/'runs'/name/f'trial_{n}_memory.json').read_text())
            assert len(trace)==trial['memory_samples'] and len(trace)>3
            times=[v['seconds'] for v in trace]
            assert times==sorted(times) and times[0]==0 and times[-1]==trial['proving_seconds']
            assert max(v['resident_bytes'] for v in trace)==trial['peak_proving_resident_bytes']
            assert trace[0]['resident_bytes']==trial['resident_before_bytes']
            assert trace[-1]['resident_bytes']==trial['resident_after_bytes']
            assert trial['incremental_peak_bytes']==trial['peak_proving_resident_bytes']-trial['resident_before_bytes']
            raw.append(dict(id=name,**trial))
            checks.append(dict(id=name,trial=n,samples=len(trace),
                max_observed_sample_gap_seconds=max(b-a for a,b in zip(times,times[1:])),
                proof_sha256=sha(proof),raw_trace_sha256=sha(out/'runs'/name/f'trial_{n}_memory.json')))
        measured=[v for v in r['trials'] if not v['warmup']]
        times=[v['proving_seconds'] for v in measured]
        memories=[v['peak_proving_resident_bytes'] for v in measured]
        rows.append(dict(id=name,method=LABELS[name],cells=r['cells'],polynomial_degree=r['degree'],
            operations=r['operations'],k=r['k'],advice_columns=r['advice_columns'],constraint_degree=r['constraint_degree'],
            proving_seconds_median=statistics.median(times),proving_seconds_min=min(times),proving_seconds_max=max(times),
            proving_peak_rss_bytes_max=max(memories),proving_peak_rss_bytes_median=statistics.median(memories),
            proving_peak_rss_mib_max=max(memories)/1048576,
            pre_proving_rss_mib_median=statistics.median(v['resident_before_bytes'] for v in measured)/1048576,
            incremental_peak_mib_max=max(v['incremental_peak_bytes'] for v in measured)/1048576))
    pairs=[]
    for a,b in zip(rows[::2],rows[1::2]):
        pairs.append(dict(hermite=a['id'],remez=b['id'],
            proving_ratio=b['proving_seconds_median']/a['proving_seconds_median'],
            proving_change_percent=100*(b['proving_seconds_median']/a['proving_seconds_median']-1),
            peak_rss_ratio=b['proving_peak_rss_bytes_max']/a['proving_peak_rss_bytes_max'],
            peak_rss_change_percent=100*(b['proving_peak_rss_bytes_max']/a['proving_peak_rss_bytes_max']-1),
            measured_time_ranges_overlap=max(a['proving_seconds_min'],b['proving_seconds_min'])<=min(a['proving_seconds_max'],b['proving_seconds_max'])))
    summary=dict(primary_metrics=['proving time','peak proving resident memory'],rows=rows,pairs=pairs,
        warmup_excluded=True,timed_repeats=3,all_proofs_verified=True,all_shared_inputs_equal=True,
        total_proofs=24,timed_proofs=18,hardware=freeze,
        limitations=['16384 sampled operations, not complete GPT-2 proof or all dataset activations',
                     'one fixed prompt, 12-layer exact-erf baseline inputs shared across cases; no model PPL claims',
                     '5 ms sampled process RSS, includes keys/parameters/witness and retained allocations; not theoretical memory or proof size',
                     'one fresh process per case; measured repeats follow one warmup; processes run in fixed paired order',
                     'only this integer representation and uncompressed coefficient-row circuit were benchmarked',
                     'no claim of globally optimized proving algorithm or production cryptographic audit'])
    save(out/'comparison_summary.json',summary)
    save(out/'measurement_validation.json',dict(all_passed=True,proofs=24,measured_proofs=18,
        shared_input_count=16384,original_input_and_plan_fingerprints_unchanged=True,raw_trace_checks=checks))
    for filename,data in [('comparison.csv',rows),('raw_measurements.csv',raw)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=['# GPT-2 GELU：Hermite 與 Hermite + Remez 的 proving time、memory size','',
        '只證明輸入位於 [-4,2] 的 GELU 計算。六種設定共用 16,384 個真實 GPT-2 輸入；不是整個 GPT-2 推論的證明。','',
        '時間取三次正式量測的中位數；範圍顯示三次的最小與最大。記憶體取三次正式量測中，產生 proof 時觀察到的最高 RSS（常駐記憶體,程式當時實際留在記憶體中的資料）。每次 proof 都通過驗證。','',
        '| 方法 | [-4,2] 格數 | 合併後次數 | proving time 中位數（秒） | 三次範圍（秒） | 最高記憶體（MiB） |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['cells']} | {r['polynomial_degree']} | {r['proving_seconds_median']:.3f} | {r['proving_seconds_min']:.3f}–{r['proving_seconds_max']:.3f} | {r['proving_peak_rss_mib_max']:.1f} |")
    lines+=['','## 三組配對','',
        '| 配對 | Remez 時間 / Hermite 時間 | Remez 記憶體 / Hermite 記憶體 | 三次時間範圍重疊 |',
        '|---|---:|---:|---|']
    for p in pairs:
        lines.append(f"| {p['hermite']} → {p['remez']} | {p['proving_ratio']:.3f} 倍 | {p['peak_rss_ratio']:.3f} 倍 | {'是' if p['measured_time_ranges_overlap'] else '否'} |")
    lines+=['','比例大於1表示 Remez 較高，小於1表示較低。只有三次正式量測，細小差異不能直接認定為方法本身的優勢。','',
        '## 固定的量測條件','',
        f"- 硬體：{freeze['cpu']}，{freeze['system_memory_bytes']/1024**3:.0f} GiB 記憶體；4 threads（執行緒,同時分工的工作單位），CPU 執行。",
        '- PSE Halo2 v0.3.0，固定 commit 73408a140737d8336490452193b21f5a7a94e7de；BN254 KZG SHPLONK。全部 k=15，即 32,768 列容量。',
        '- 每種方法獨立啟動一個程序，先完整暖機一次，再量三次；六種方法依指定配對順序依序執行。',
        '- proving time 只包含 create_proof 到 transcript.finalize，不含資料準備、參數產生、keygen（產生金鑰,準備證明與驗證所需資料）、寫檔與驗證。',
        '- 記憶體每5毫秒抽樣，只統計上述證明時段。包含當時仍留存的參數、金鑰、輸入資料與配置器保留空間；不能當成新增加的用量，也不是整個流程的最高值。抽樣可能漏掉更短暫的尖峰。',
        f"- 5毫秒是目標間隔；受作業系統排程影響，全部紀錄中最長實際間隔為 {1000*max(c['max_observed_sample_gap_seconds'] for c in checks):.1f} 毫秒。",
        '- MiB = 1,048,576 bytes；這是記憶體用量，不是 proof 檔案大小。原始 proof 保留供檢查，大小不作主要比較。',
        '- 使用相同 exact-erf GPT-2、原評分資料第一個64-token段落，先核對原始輸出完全重現，再從12層所有落在範圍內的輸入，依展平順序等距選16,384個；範圍外不納入本次證明。',
        '- 每格預先保存完整多項式係數，Hermite + Remez 已合併；lookup 綁定同一表列的格子編號與全部係數。Hermite 三次加三次補償仍是三次。',
        '- 輸入以 $2^{24}$ 縮放，係數與輸出以 $2^{40}$ 縮放；輸入與係數取最近值，相同距離取偶數。以 t=x-left 精確計算整數多項式，最後只向下取整一次；沒有中途浮點運算。',
        '- 檢查選格、局部座標、整列係數、商與餘數的範圍、完整多項式等式、公開輸入與輸出。[-4,2] 包含端點；內部邊界選右格，2使用最後一格右端。',
        '- 三次、四次、五次的餘數分別需要72、96、120 bits，已包含在量測；這是本次編碼的成本，不是所有 zkp 實作的普遍結論。',
        '- 六組都有邊界與相鄰刻度測試、十種改錯測試、全16,384筆獨立整數輸出核對，以及實際 proof 驗證；改壞 proof 或公開輸出也被拒絕。',
        '- 只對此取整規則、資料量與實作成立；未量其他證明系統、隱藏完整模型、整個GPT-2推論或PPL，未宣稱最佳電路或完成正式密碼學安全稽核。','',
        '## 如何理解格數與成本','',
        'Hermite 的6、12、24格均為三次，在本次實作使用相同運算欄位；增加的固定表仍低於共同容量。Remez 的表較小，但四次、五次增加求值與取整檢查的成本，因此不能直接以表格較小推論證明較快或省記憶體。',
        'Halo2 的 lookup 表與運算共同受電路列容量影響：[Halo2 官方 lookup 說明](https://zcash.github.io/halo2/user/lookup-tables.html)。實際數字來自本資料夾的測量，不來自文獻估算。','',
        '## 保存的證據','',
        '- plan.json 保存最初設定，metric_amendment.json 保存使用者在計時前將 proof size 改為 memory size 的要求，原計畫未覆寫。',
        '- input_freeze.json、execution_freeze.json 與各自指紋固定輸入、係數、程式、依賴版本與執行條件。',
        '- runs/ 保存六組的24份 proof、逐次時間、記憶體抽樣、檢查結果及日誌；trial_0 是暖機，不納入主表。',
        '- comparison.csv 與 comparison_summary.json 保存主表與比例；raw_measurements.csv 保存所有量測。',
        '- measurement_validation.json 核對原始資料、共同輸入、抽樣最高值、時間界線、proof 檔案與指紋。',
        '- 原模型雙總覽保持不變：本次沒有新增全模型分數，不以局部 proof 測量冒充模型推論實驗。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    # Standalone scientific figure, not a replacement for model error overviews.
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),layout='constrained')
    x=np.arange(3);w=.34
    hs=rows[::2];rs=rows[1::2]
    for ax,key,title,ylabel in [(axes[0],'proving_seconds_median','Proving time','Seconds (median of 3)'),
                                (axes[1],'proving_peak_rss_mib_max','Peak proving memory','MiB (largest sampled peak of 3)')]:
        for offset,series,label,color in [(-w/2,hs,'Hermite only','#3069a1'),(w/2,rs,'Hermite + Remez','#d98232')]:
            values=[r[key] for r in series]
            err=None
            if ax is axes[0]:
                err=np.array([[r[key]-r['proving_seconds_min'] for r in series],
                              [r['proving_seconds_max']-r[key] for r in series]])
            bars=ax.bar(x+offset,values,w,label=label,color=color,yerr=err,capsize=3)
            ax.bar_label(bars,fmt='%.2f' if ax is axes[0] else '%.0f',padding=5,fontsize=9)
        ax.set_xticks(x,['h=1 vs h=1 + R3','h=0.5 vs h=1 + R4','h=0.25 vs h=1 + R5'],fontsize=9)
        ax.set_title(title);ax.set_ylabel(ylabel);ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,loc='upper left')
    fig.suptitle('GPT-2 GELU in [-4, 2] | 16,384 shared inputs | PSE Halo2 | Apple M4 Pro, 4 threads',fontsize=12)
    fig.savefig(out/'comparison.png',dpi=180)
    plt.close(fig)
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps({'rows':rows,'pairs':pairs,'all_passed':True},indent=2,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    main(p.parse_args().output.resolve())
