"""Append the 18 width-three/two proof runs without replacing earlier rows."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_proof_benchmark import ROOT,sha,save
from report_single_cell_proof import audit,write_csv,ratios

ARCHIVES=['RESULTS.md','comparison.csv','comparison_summary.json','comparison.png',
          'raw_measurements.csv','measurement_validation.json','artifact_hashes.json',
          'extensions.json','combined_validation.json']


def render(rows,path):
    fig,axes=plt.subplots(1,2,figsize=(12,15),layout='constrained')
    labels=[f"Hermite h={6/r['cells']:g}" if 'R' not in r['id'] else
            f"h={6/r['cells']:g} + Remez d={r['polynomial_degree']}" for r in rows]
    colors=['#3069a1' if 'R' not in r['id'] else '#d98232' for r in rows]
    ys=np.arange(len(rows))
    for ax,key,title,xlabel in [(axes[0],'proving_seconds_median','Proving time','Seconds, median of 3'),
                                (axes[1],'proving_peak_rss_mib_max','Peak proving memory','MiB, largest sampled peak of 3')]:
        vals=[r[key] for r in rows]
        err=None
        if ax is axes[0]:err=np.array([[r[key]-r['proving_seconds_min'] for r in rows],
                                     [r['proving_seconds_max']-r[key] for r in rows]])
        bars=ax.barh(ys,vals,color=colors,xerr=err,capsize=2,height=.66)
        if ax is axes[0]:
            pad=max(r['proving_seconds_max'] for r in rows)*.012
            for y,r in zip(ys,rows):ax.text(r['proving_seconds_max']+pad,y,f"{r[key]:.2f}",va='center',fontsize=8)
        else:ax.bar_label(bars,fmt='%.0f',padding=4,fontsize=8)
        ax.set_yticks(ys,labels if ax is axes[0] else ['']*len(rows),fontsize=9)
        ax.invert_yaxis();ax.set_title(title);ax.set_xlabel(xlabel)
        ax.set_xlim(0,ax.get_xlim()[1]*1.15)
        for i in range(1,len(rows)):
            if rows[i]['cells']!=rows[i-1]['cells']:
                ax.axhline(i-.5,color='#bbbbbb',linewidth=.7)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.suptitle('GPT-2 GELU [-4,2] | 16,384 shared inputs | Apple M4 Pro, 4 threads',fontsize=12)
    fig.savefig(path,dpi=165);plt.close(fig)


def combine(base,out):
    new_rows,new_raw,checks,freeze=audit(out)
    host_observations=[json.loads(line) for line in (out/'host_observations.jsonl').read_text().splitlines()] if (out/'host_observations.jsonl').exists() else []
    if host_observations:
        observation=host_observations[0]
        host_note=(f"- 本輪未獨占整部電腦。量測期間的一次系統觀察顯示{observation['logical_cpus']}核心整體CPU使用率"
                   f"{observation['system_cpu_percent_1second']:.1f}%、1分鐘平均負載{observation['load_average'][0]:.2f}，"
                   f"仍有約{observation['virtual_memory']['available']/1024**3:.1f} GiB可用記憶體，"
                   f"已使用swap為{observation['swap_memory']['used']/1024**3:.1f} GiB。"
                   "此單次觀察不能證明哪筆時間差的原因，也不能將全部差異歸因於方法；原始值及範圍完整保留。host_observations.jsonl保存紀錄。")
    else:
        host_note='- 本輪未獨占整部電腦，未另記錄整體系統負載；原始三次時間範圍完整保留，不由小差異判定穩定優勢。'
    assert len(new_rows)==18
    plan=json.loads((out/'plan.json').read_text())
    assert plan['intervals']==[3,2]
    for width,source in plan['coefficient_sources'].items():
        directory=Path(source['path'])
        assert sha(directory/'artifact_hashes.json')==source['artifact_hashes_sha256']
        for cell,digest in source['cell_coefficients_sha256'].items():
            assert sha(directory/cell/'coefficients.json')==digest
    archive=base/'previous_fifteen_case_report'
    if not archive.exists():
        for name,digest in json.loads((base/'artifact_hashes.json').read_text()).items():assert sha(base/name)==digest,name
        archive.mkdir()
        for name in ARCHIVES:shutil.copy2(base/name,archive/name)
    original=json.loads((archive/'comparison_summary.json').read_text())
    assert len(original['rows'])==15
    assert sha(archive/'artifact_hashes.json')==plan['prior_aggregate_hashes_sha256']
    for name,digest in json.loads((archive/'artifact_hashes.json').read_text()).items():
        assert sha(archive/name if name in ARCHIVES else base/name)==digest,name
    assert freeze['cpu']==original['hardware']['cpu'] and freeze['threads']==original['hardware']['threads']
    rows=original['rows']+new_rows
    display_rows=sorted(rows,key=lambda r:(r['cells'],'R' in r['id'],r['polynomial_degree']))
    pairs=original['pairs']+[ratios(new_rows[offset],r) for offset in [0,9] for r in new_rows[offset+1:offset+9]]
    summary=dict(original,rows=rows,pairs=pairs,total_proofs=132,timed_proofs=99,
                 multicell_extension=str(out),multicell_hardware=freeze,original_fifteen_rows_unchanged=True,
                 multicell_host_observations=host_observations,
                 display_order=[r['id'] for r in display_rows])
    assert rows[:15]==original['rows']
    save(out/'comparison_summary.json',dict(rows=new_rows,pairs=pairs[-16:],total_proofs=72,timed_proofs=54,
         all_proofs_verified=True,hardware=freeze,shared_input_count=16384,coefficient_sources=plan['coefficient_sources']))
    write_csv(out/'comparison.csv',new_rows);write_csv(out/'raw_measurements.csv',new_raw)
    save(out/'measurement_validation.json',dict(all_passed=True,proofs=72,formal_measurements=54,
        prior_inputs_and_parameters_identical=True,source_coefficients_unchanged=True,
        configurations=18,curve_cell_checks=45,raw_checks=checks))
    old_raw=list(csv.DictReader((archive/'raw_measurements.csv').open()))
    write_csv(base/'comparison.csv',display_rows);write_csv(base/'raw_measurements.csv',old_raw+new_raw)
    save(base/'comparison_summary.json',summary)
    lines=['# GPT-2 GELU：Hermite 與 Hermite + Remez 的 proving time、memory size','',
        '完整表共33種設定，依interval=6、3、2、1、0.5、0.25分組；每組先列Hermite only，再按Remez次數排序。所有原始數值不變，全部使用相同16,384個真實GPT-2輸入。','',
        '時間為3次正式量測中位數；記憶體為3次證明期間觀察到的最高程序RSS（常駐記憶體,當時留在實體記憶體中的資料），包含保留的參數、金鑰與輸入。MiB=1,048,576 bytes。','',
        '| interval | [-4,2]格數 | 方法 | proving time（秒） | 三次時間範圍（秒） | memory size（MiB） |',
        '|---|---:|---:|---:|---:|---:|']
    for r in display_rows:
        label=f"Hermite + {r['polynomial_degree']}次 Remez" if 'R' in r['id'] else '**Hermite only**'
        lines.append(f"| {6/r['cells']:g} | {r['cells']} | {label} | {r['proving_seconds_median']:.3f} | {r['proving_seconds_min']:.3f}–{r['proving_seconds_max']:.3f} | {r['proving_peak_rss_mib_max']:.1f} |")
    lines+=['',
        'interval=3：[-4,-1]、[-1,2]；interval=2：[-4,-2]、[-2,0]、[0,2]。每格使用自己的係數；同一列各格使用相同次數。內部邊界選右格，x=2使用最後一格右端。',
        'interval=1目前只有三至五次Remez結果；interval=0.5與0.25目前只有Hermite only，沒有補入未量測的結果。']
    lines+=['','## 固定條件與解讀','',
        '- Apple M4 Pro、48 GiB、4個工作執行緒；PSE Halo2 v0.3.0固定版本，BN254 KZG SHPLONK，相同參數檔與k=15。',
        '- 每組獨立程序，先暖機1次再正式量3次，依序執行。新增72份proof全通過，54份正式；連同前輪共132份proof、99份正式。新舊分輪量測，舊值未覆寫。',
        '- proving time只含create_proof到finalize，不含係數、輸入資料準備、參數/金鑰產生、寫檔或驗證。',
        '- 記憶體目標每5毫秒抽樣，只統計證明期間的程序用量；不是表格大小、proof檔案大小、新增加的用量或整個流程最高值。可能漏掉更短尖峰。',
        f"- 本輪最大實際抽樣間隔為{1000*max(c['max_sample_gap_seconds'] for c in checks):.1f}毫秒；每次完整軌跡均保留。",
        '- 共用前輪同一64-token段落、exact-erf GPT-2全12層中固定選出的16,384個範圍內輸入。不是整個GPT-2推論、全部資料或全部GELU的證明。',
        '- interval=3/2使用各自先前已驗證的逐格曲線係數。原座標u=(x-left)/h轉成t=x-left時，第k項係數除以h^k，沒有重新擬合或用模型結果調係數。45組逐格轉換、導數、全部誤差極值與先前最大值重核通過。',
        '- 全部維持輸入縮放2^24、係數與輸出縮放2^40；預先合併完整多項式，精確整數計算後最後向下取整一次。H加d次補償的最高次數仍為d。',
        '- 整列lookup綁定格子與全部係數，包含選格、局部座標、商/餘數範圍及公開輸入輸出。寬2、3、6沿用相同寬格範圍檢查結構。',
        '- 九次、十次保留前輪的額外模2^48整數檢查，並逐格驗證整數差界，防止只在有限體成立的錯誤答案。其成本已包含在量測；精度與取整不變。',
        '- 八次跨過目前實作的內部運算容量級距；九、十次又增加整數正確性檢查。成本不能只用格數或次數作線性推估。',
        '- 同次數的寬2、3、6配置使用相同運算欄位與容量，固定係數表只有1、2、3列的差別，未必造成明顯時間差。只有3次正式量測，小差異不視為穩定優勢。',
        host_note,
        '- 這是本次實作的成本，不代表所有zkp方案，也不代表各組近似誤差或模型品質相同。沒有新增PPL，未變更正式模型雙總覽。','',
        '## 驗證與保存','',
        '- 新18組完整原始proof、逐次時間、記憶體軌跡、係數與45組轉換檢查在本輪資料目錄。',
        '- 每組原始邊界及相鄰刻度、11種改錯測試（九/十次15種）、16,384筆Python/Rust整數輸出核對、實際proof驗證全部通過。錯誤proof與公開輸出被拒絕；高次也拒絕刻意構造的有限體繞回假答案。',
        '- 舊15列主表、圖、指紋與合併設定封存在previous_fifteen_case_report；舊proof與逐次結果保持不變。更早六列表仍在previous_six_case_report。',
        f'- 本輪原始資料：`{out}`。',
        '- plan、input_freeze、execution_freeze與指紋保留跑前設定；measurement_validation與combined_validation核對來源、原值、時間與記憶體數字。',
        '- 重現見scripts/gelu_proof_bench/README.md。這些功能檢查不等於完整密碼學安全稽核，本機參數只供開發量測。','']
    text='\n'.join(lines)
    (base/'RESULTS.md').write_text(text);(out/'RESULTS.md').write_text(text)
    render(display_rows,base/'comparison.png');shutil.copy2(base/'comparison.png',out/'comparison.png')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    shutil.copy2(Path(__file__).parent/'report_single_cell_proof.py',out/'source/report_single_cell_proof.py')
    extensions=json.loads((archive/'extensions.json').read_text());extensions['multicell']=str(out)
    save(base/'extensions.json',extensions)
    save(base/'combined_validation.json',dict(all_passed=True,cases=33,proofs=132,formal_measurements=99,
        original_fifteen_rows_unchanged=True,original_raw_files_unchanged=True,
        extension_validation=str(out/'measurement_validation.json')))
    for folder in [out,base]:
        save(folder/'artifact_hashes.json',{str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p!=folder/'artifact_hashes.json'})
    print(json.dumps({'added_rows':new_rows,'all_cases':33,'verified_proofs':132},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('extension',type=Path)
    p.add_argument('--base',type=Path,default=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02')
    a=p.parse_args();combine(a.base.resolve(),a.extension.resolve())
