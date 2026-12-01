"""Report complete 10,000-input runs after the independent audit succeeds."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "output/halo2-joint-batch-packing-2026-11-18"
REFERENCE = ROOT / "output/halo2-small-table-many-inputs-2026-11-18/final_summary.json"
METHODS = {"HR_tails": "TH", "H_uniform": "YC-style"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setting(point):
    return point["batch"], point["lanes"], point["bits"]


def describe(point):
    return f"{point['batch']}／{point['lanes']}／{1 << point['bits']}"


def summarize(out, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["h"], row["method"], *setting(row)].append(row)
    result = []
    for (h, method, batch, lanes, bits), runs in sorted(grouped.items()):
        timing = [read(out / 'runs' / r['name'] / 'timing.json') for r in runs]
        cold = [r["t"] + data["params_load_seconds"] + data["keygen_seconds"]
                for r, data in zip(runs, timing)]
        entry = dict(h=h, method=method, batch=batch, lanes=lanes, bits=bits,
                     repeats=len(runs), runs=[r['name'] for r in runs],
                     m=max(r['m'] for r in runs), cold_estimate=statistics.median(cold))
        for k in ("t", "keygen", "verify", "formal"):
            entry[k] = statistics.median(r[k] for r in runs)
        for k in ("proof_bytes", "domain", "proofs"):
            assert len({r[k] for r in runs}) == 1
            entry[k] = runs[0][k]
        result.append(entry)
    return result


def compare(points):
    th = [p for p in points if p["method"] == "HR_tails"]
    yc = [p for p in points if p["method"] == "H_uniform"]
    assert {setting(p) for p in th} == {setting(p) for p in yc}
    fastest = min(yc, key=lambda p:p["t"])
    leanest = min(yc, key=lambda p:p["m"])
    def beats_both(candidate, target):
        return candidate["t"] < target["t"] and candidate["m"] < target["m"]
    frontier = {}
    for method, choices in (("TH",th), ("YC-style",yc)):
        frontier[method] = sorted([p for p in choices if not any(
            q["t"] <= p["t"] and q["m"] <= p["m"] and (q["t"] < p["t"] or q["m"] < p["m"])
            for q in choices)], key=lambda p:p["t"])
    same = []
    for p in th:
        y = next(y for y in yc if setting(p) == setting(y))
        same.append(dict(th=p,yc=y,both_lower=beats_both(p,y),
                         time_change_percent=100*(p['t']/y['t']-1),
                         memory_change_percent=100*(p['m']/y['m']-1)))
    budgets = []
    for y in frontier["YC-style"]:
        no_more_memory=[p for p in th if p["m"]<=y["m"]]
        no_more_time=[p for p in th if p["t"]<=y["t"]]
        budgets.append(dict(yc_reference=y, fastest_th_within_yc_memory=min(
            no_more_memory,key=lambda p:p["t"],default=None), leanest_th_within_yc_time=min(
            no_more_time,key=lambda p:p["m"],default=None)))
    return dict(yc_fastest=fastest, yc_lowest_memory=leanest, frontier=frontier,
                th_joint_winners=[p for p in th if p["t"]<fastest["t"] and p["m"]<leanest["m"]],
                th_dominating_actual_fast_yc=[p for p in th if beats_both(p,fastest)],
                th_dominating_actual_lean_yc=[p for p in th if beats_both(p,leanest)],
                matched_settings=same, equal_budget_comparisons=budgets)


def analyze(out):
    audit = read(out/'independent_audit.json')
    rows = read(out/'rows.json')
    assert audit['passed'] and len(rows)==audit['reviewed_runs'] and sha(out/'rows.json')==audit['rows_sha256']
    stages = {stage:read(out/f'{stage}_plan.json') for stage in audit['stages']}
    confirmed = summarize(out,[r for r in rows if stages[r['stage']]['rounds']>=3])
    explored = summarize(out,[r for r in rows if stages[r['stage']]['rounds']==1])
    comparisons = {}
    for h in sorted({p['h'] for p in confirmed}):
        subset = [p for p in confirmed if p['h']==h]
        comparisons[h] = dict(all=compare(subset), combined=compare([p for p in subset if p['batch']<10000 and p['lanes']>1]))
        independent = audit['independent_confirmed_comparison'][h]
        for mine, their in [('yc_fastest','yc_fastest'),('yc_lowest_memory','yc_least_memory')]:
            assert comparisons[h]['all'][mine]['t'] == independent[their]['t'] and comparisons[h]['all'][mine]['m'] == independent[their]['m']
        assert len(comparisons[h]['all']['th_joint_winners'])==len(independent['th_joint_winners'])
    references = [r for r in read(REFERENCE)["main_confirmed"] if r["config"] in ("packed256_L3","bounded256_b960")]
    hashes = {str(p):sha(p) for p in [Path(__file__), REFERENCE,out/'rows.json',out/'independent_audit.json',*out.glob('*_plan.json')]}
    return dict(passed=True, evidence_counts={k:audit[k] for k in ['reviewed_runs','formal_proofs','warmup_proofs']},
                confirmed=confirmed, exploration=explored, comparisons=comparisons, historical=references,
                evidence_hashes=hashes)


def markdown(result):
    out = ['# 分批與 packing 合併實測', '',
           '每個設定證明相同的 10,000 筆 GELU input。係數、輸入精度與輸出規則沿用前次實驗。TH 使用 18 或 34 列係數表，YC-style 使用 256 或 512 列。YC-style 採用兩方法共用的四係數表示法。',
           '', '同一個 TH 設定要達成雙贏，必須同時低於 YC-style 所有確認設定中的最快時間與最低記憶體。兩個門檻可以來自不同設定。下表依 interval 和可選配置分別判定。',
           '', '| interval | 比較範圍 | YC 最快秒 | YC 最低 MiB | TH 同一設定雙贏 |',
           '|---|---|---:|---:|---|']
    for h, scopes in result['comparisons'].items():
        for scope, comp in scopes.items():
            label = '全部確認配置' if scope=='all' else '每批少於10,000且每列多於1筆'
            out.append(f"| {h} | {label} | {comp['yc_fastest']['t']:.4f} | {comp['yc_lowest_memory']['m']:.2f} | "
                       f"{'、'.join(describe(p) for p in comp['th_joint_winners']) or '本輪未找到'} |")
    out += ['', '配置依序寫成「每批筆數／每列筆數／範圍表列數」。時間取每次全程產生及寫入證明加有效驗證後的三輪中位數。記憶體取三輪中整個證明程序最高值，包含參數、金鑰建立及暖機。',
            '', '![已確認設定的時間與記憶體](confirmed_time_memory.png)', '',
            '確認時每輪調整配置次序，並在兩個 interval 間輪替起始順序。同一個 interval 與配置之內，TH 和 YC-style 的先後沒有逐輪交替。很小的差距可能受到執行順序或本機負載影響。', '',
            '## 各自調整後的時間與記憶體取捨', '',
            '每列是該方法的一個有效選項。相同 interval 下，該方法其餘已確認配置無法在時間與記憶體兩項都不增加時，進一步改善其中一項。',
            '', '| interval | 方法 | 配置 | 總秒 | 最高 MiB |',
            '|---|---|---|---:|---:|']
    for h, scopes in result['comparisons'].items():
        for method, frontier in scopes['all']['frontier'].items():
            for p in frontier:
                out.append(f"| {h} | {method} | {describe(p)} | {p['t']:.4f} | {p['m']:.2f} |")
    out+=['','## 同配置下，TH 是否同時更快、更省記憶體','',
          '下列為全部確認配置。負值表示 TH 使用較少時間或記憶體。資料可直接與上表各方法自己選出的設定比較。','',
          '| interval | 配置 | TH / YC 電路列數 | TH 時間變化 | TH 記憶體變化 |','|---|---|---:|---:|---:|']
    for h,scopes in result['comparisons'].items():
        for pair in scopes['all']['matched_settings']:
            p,y=pair['th'],pair['yc']
            out.append(f"| {h} | {describe(p)} | {p['domain']} / {y['domain']} | {pair['time_change_percent']:+.2f}% | {pair['memory_change_percent']:+.2f}% |")
    for key,label in [('confirmed','三輪確認'),('exploration','探索測量')]:
        out+=['',f'## {label}','',
              '| interval | 方法 | 配置 | 次數 | 合計秒 | 驗證秒 | 最高 MiB | 建立金鑰秒 | 加準備估計秒 | 證明數 | 合計 KiB |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for p in result[key]:
            out.append(f"| {p['h']} | {METHODS[p['method']]} | {describe(p)} | {p['repeats']} | {p['t']:.4f} | {p['verify']:.4f} | {p['m']:.2f} | {p['keygen']:.4f} | {p['cold_estimate']:.4f} | {p['proofs']} | {p['proof_bytes']/1024:.2f} |")
    out+=['','「加準備估計」把實測參數載入與建立金鑰時間加到每次正式總時間，再取中位數。暖機與故意改錯輸出的驗證另做。較慢的探索與確認結果全數保存。',
          '', '前次 256 列範圍表的速度參考為每批 10,000、每列 3 筆，低記憶體參考為每批 960、每列 1 筆。前次與本次實驗分別統計。[前次完整報告](../halo2-small-table-many-inputs-2026-11-18/FINAL_RESULTS.md)',
          '', '兩方法本輪使用相同輸入、相同候選及相同執行緒數。結果適用於本機與已測設定，僅涵蓋局部 GELU 證明。[原始量測](rows.json) · [獨立核對](independent_audit.json)']
    return '\n'.join(out)+'\n'


def plot_confirmed(points, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"H_uniform":"#2563A3","HR_tails":"#D16B18"}
    markers = {"H_uniform":"s","HR_tails":"o"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    for ax, h in zip(axes, sorted({p["h"] for p in points})):
        current = [p for p in points if p["h"] == h]
        ax.set_xscale("log")
        ax.set_xlim(24,450)
        ax.set_xticks([25,50,100,200,400],labels=["25","50","100","200","400"])
        ax.set_title(f"Interval {h}", loc="left", weight="bold")
        ax.set_xlabel("Peak prover memory (MiB, log scale)")
        ax.grid(True, which="major", linewidth=.6, alpha=.25)
        for p in current:
            joint = p["batch"] < 10000 and p["lanes"] > 1
            ax.scatter(p["m"], p["t"], s=75 if joint else 48, color=colors[p["method"]],
                       marker=markers[p["method"]], edgecolors="#24282B" if joint else "white",
                       linewidths=1.25 if joint else .65, zorder=3)
        candidates = [p for p in current if p["method"]=="HR_tails" and
                      p["lanes"]==2 and p["batch"] in (384,834)]
        if candidates:
            label = min(candidates, key=lambda p:p["t"])
            ax.annotate(f"TH {label['batch']} / {label['lanes']}", (label["m"],label["t"]),
                        xytext=(4,9),textcoords="offset points",fontsize=8)
    axes[0].set_ylabel("Full proving pipeline + valid verification (seconds)")
    fig.suptitle("10,000 GELU inputs: confirmed time and memory",x=.075,ha="left",
                 fontsize=16,weight="bold")
    handles = [Line2D([],[],linestyle="none",marker=markers[m],markersize=8,color=colors[m],
                      label=METHODS[m]) for m in METHODS]
    handles.append(Line2D([],[],linestyle="none",marker="o",markersize=8,
                          markerfacecolor="white",markeredgecolor="#24282B",markeredgewidth=1.2,
                          label="Outlined: both batching and packing"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.915),ncol=3,frameon=False)
    fig.text(.075,.025,"Lower left is better. Each point uses median time and maximum memory across confirmation rounds.",
             fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.15,wspace=.2)
    fig.savefig(target,dpi=180,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out.resolve()
    result = analyze(out)
    report = markdown(result)
    assert not (out/'summary.json').exists() and not (out/'RESULTS.md').exists()
    assert not (out/'confirmed_time_memory.png').exists()
    plot_confirmed(result['confirmed'],out/'confirmed_time_memory.png')
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (out/'RESULTS.md').write_text(report)


if __name__ == '__main__':
    main()
