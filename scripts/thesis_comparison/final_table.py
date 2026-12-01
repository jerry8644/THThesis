"""One grouped chat-readable table, after auditing all formal timing trials."""
import argparse,hashlib,json,statistics
from pathlib import Path
from numerics import save


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    timing=json.loads((out/'proving_time/summary.json').read_text());assert timing['all_passed']
    plan=json.loads((out/'proving_time/plan.json').read_text());assert sha(out/'proving_time/plan.json')==timing['plan_sha256']
    previous=json.loads((out/'comparison_summary.json').read_text());assert previous['all_passed']
    metrics={(r['kind'],r['method'],r['interval']):r for r in previous['measurements']}
    audit=[]
    for group in plan['groups']:
        common=None
        for method in group['methods']:
            source=out/'proving_time'/group['id']/f'{method}.json';assert sha(source)==group['case_hashes'][method]
            case=json.loads(source.read_text());selected=[(r['kind'],r['x']) for r in case['inputs']]
            if common is None:common=selected
            else:assert common==selected
            for kind in ['1','2']:
                n=sum(r['kind']==int(kind) for r in case['inputs'])
                expected=min(group['counts']['H_uniform'][kind],group['counts'][method][kind])
                # For a shared 3-way block, use the matched candidate minimum;
                # the control also gets the same smaller input workload.
                if method=='H_uniform':expected=min(g[kind] for g in group['counts'].values())
                assert n==expected==group['input_counts'][kind]
            formal=[]
            for turn in range(1,7):
                folder=source.parent/f'round_{turn}_{method}'
                raw=json.loads((folder/'timing.json').read_text());ind=json.loads((folder/'independent_verification.json').read_text())
                assert ind['passed'] and ind['proofs_checked']==2 and not ind['loaded_witness']
                assert json.loads((folder/'public.json').read_text())==case['inputs']
                assert raw['inputs']==len(case['inputs']) and raw['function_rows']==len(case['cells'])
                assert raw['range_lookup_rows']==256 and raw['domain_rows']==2**raw['k']
                assert len(raw['trials'])==2 and raw['trials'][0]['warmup'] and not raw['trials'][1]['warmup']
                for trial in raw['trials']:
                    assert trial['verified'] and trial['wrong_output_rejected']
                    assert (folder/f"trial_{trial['trial']}.proof").stat().st_size==trial['proof_bytes']
                formal.append(raw['trials'][1]['seconds'])
            reported=next(r for r in timing['measurements'] if r['group']==group['id'] and r['method']==method)
            assert formal==reported['seconds'] and statistics.median(formal)==reported['median_seconds']
            audit.append(dict(group=group['id'],method=method,input_count=len(case['inputs']),formal_proofs=6,passed=True))
    assert len(audit)==19 and timing['formal_proofs']==114 and timing['total_proofs']==228
    save(out/'proving_time/audit.json',dict(all_passed=True,groups_checked=8,method_workloads_checked=len(audit),
        exact_minimum_input_rule=True,same_inputs_within_block=True,formal_proofs=114,warmup_proofs=114,
        trials_independently_verified=228,checks=audit))
    methods={'H_uniform':'YC 對照：均勻 H','HR_uniform':'TH：均勻 H＋R','H_tails':'TH：合併尾區 H','HR_tails':'TH：合併尾區 H＋R'}
    lines=['# 全部結果：依實驗分區的同一張總表','',
        'H＝Hermite only；H＋R＝Hermite＋三次 Remez。GELU／exp 平均絕對誤差均包含取整，表內誤差數字全部乘 10^-6。',
        'proving time 是六次正式量測的中位數，每次獨立程序先暖機一次。每個區塊只比較相同輸入數、相同輸入內容；不同區塊的對照時間不可混用。',
        '列數與輸入欄均以 GELU＋exp＝合計表示。','',
        '| 方法／實驗區塊 | GELU＋exp 表格列數 | GELU 平均誤差 ×10^-6 | exp 平均誤差 ×10^-6 | 輸入筆數 | proving time（秒） |',
        '|---|---:|---:|---:|---:|---:|']
    table_rows=[]
    for group in plan['groups']:
        gid=group['id'];h=group['interval']
        if gid.startswith('A'):title=f'同分割比較，interval＝{h:g}'
        elif gid.startswith('B'):title=f'尾區合併比較，interval＝{h:g}'
        else:title=f'新增粗 interval 比較，interval＝{h:g}'
        lines.append(f'| **{title}** | | | | | |')
        for method in group['methods']:
            t=next(r for r in timing['measurements'] if r['group']==gid and r['method']==method)
            g,e=metrics['gelu',method,h],metrics['exp',method,h]
            assert g['table_rows']==t['gelu_rows'] and e['table_rows']==t['exp_rows']
            lines.append(f"| {methods[method]} | {t['gelu_rows']}＋{t['exp_rows']}＝{t['total_coefficient_rows']} | {g['mean_absolute_error']*1e6:.6f} | {e['mean_absolute_error']*1e6:.6f} | {t['gelu_inputs']}＋{t['exp_inputs']}＝{t['total_inputs']} | {t['median_seconds']:.6f} |")
            base=next(r for r in timing['measurements'] if r['group']==gid and r['method']=='H_uniform')
            table_rows.append(dict(**t,gelu_mae=g['mean_absolute_error'],exp_mae=e['mean_absolute_error'],
                row_reduction_percent=100*(1-t['total_coefficient_rows']/base['total_coefficient_rows']),
                gelu_mae_reduction_percent=100*(1-g['mean_absolute_error']/metrics['gelu','H_uniform',h]['mean_absolute_error']),
                exp_mae_reduction_percent=100*(1-e['mean_absolute_error']/metrics['exp','H_uniform',h]['mean_absolute_error'])))
    lines.extend(['','固定條件：GELU 完整 [-64,64]、中央 [-4,4]；exp 完整 [-146.853099823,0]、中央 [-8,0]。輸入／輸出倍率 2048，四係數倍率 262144。',
        'YC 對照為依本輪固定倍率要求建立的共同四係數控制版，不是原 YCRepo endpoint/slope 編碼的逐位重跑。',
        'exp 的所有方法都做必要的非負常數項修正，包含純 Hermite；完整修正量、最大誤差與取整前診斷保存在個別結果。',
        '電路仍有共用的 256 列範圍表。因此實際容量在同分割 h=1/0.5/0.25 時為 512/1024/2048 列；尾區合併候選皆為 512 列。h=2、4 的均勻對照也為 512 列，不能期待列數每減少一倍就等比例加速。',
        '228 份計時用證明（114 正式、114 暖機）均通過獨立驗證。證明只包含公開整數 GELU 與 exp 函數計算，不含完整 softmax 或模型；本輪沒有模型 PPL 或等品質加速結論。',
        '時間結果限於本機與這份電路；六輪最小／最大值及逐輪資料在 proving_time/summary.json，不能把微小時間差直接解讀為穩定優勢。'])
    (out/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n')
    save(out/'final_results.json',dict(all_passed=True,groups=plan['groups'],rows=table_rows,
        formal_proofs=114,warmup_proofs=114,source_correctness_proofs=16,
        timing_audit_sha256=sha(out/'proving_time/audit.json'),chat_table_sha256=sha(out/'FINAL_RESULTS.md')))
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
