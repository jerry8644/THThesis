"""Summarize saved Hermite precision experiments; never evaluate new candidates.

Run from the repository with .venv/bin/python. Output is a standalone research
figure/report, not an update to the model-comparison overview.
"""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/hermite-total-error-convergence-2026-11-18"
OUT.mkdir(exist_ok=True)
WIDTHS = [1., .5, .25, .125]
SOURCES = {}
DATA = []


def source(relative):
    path = ROOT / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(relative):
    return json.loads(source(relative).read_text())


def aggregate(rows, origin, batch, n, seed, role="main", io="float32"):
    groups = defaultdict(list)
    for row in rows:
        groups[(float(row["h"]), int(row["A"]))].append(row)
    for (h, a), cells in groups.items():
        cells.sort(key=lambda c: float(c["left"]))
        assert len(cells) == round(10/h)
        assert float(cells[0]["left"]) == -5 and float(cells[-1]["right"]) == 5
        assert all(float(c["right"])-float(c["left"]) == h for c in cells)
        assert all(float(l["right"]) == float(r["left"]) for l, r in zip(cells, cells[1:]))
        def avg(key):
            return math.fsum(float(c[key])*h for c in cells)/10
        u, e, q = [avg(k) for k in ["ideal_mae", "total_mae", "quantization_extra_mae"]]
        DATA.append(dict(h=h, power=a.bit_length()-1, A=a, C=int(a*h)**2,
                         U=u, E=e, Q=q, E_over_U_pct=100*e/u, Q_over_U_pct=100*q/u,
                         source=origin, batch=batch, samples_per_cell=n, seed=seed,
                         role=role, io_precision=io))


for folder in ["hermite-width-shape-sweep-2026-09-23", "hermite-fourth-derivative-sweep-2026-09-23"]:
    rel = f"output/{folder}/interval_results.csv"
    aggregate(list(csv.DictReader(source(rel).open())), rel, "shape_32768_seed20260923", 32768, 20260923)
    source(f"output/{folder}/protocol.json")
    source(f"output/{folder}/experiment.py")

base = "output/hermite-mean-quantization-threshold-2026-11-18"
rel = f"{base}/historical_replay_cells.json"
for case in read_json(rel):
    assert case["all_archived_metrics_exactly_reproduced"]
    aggregate(case["cells"], rel, "followup_8192_seed317", case["samples_per_cell"], case["seed"])
for name in ["one_level_higher", "two_levels_higher", "three_levels_higher"]:
    rel = f"{base}/{name}.json"
    payload = read_json(rel)
    for case in payload["results"]:
        aggregate(case["cells"], rel, "followup_8192_seed317", payload["samples_per_cell"], payload["seed"])
        assert math.isclose(DATA[-1]["E"], case["mean_total_error"], rel_tol=2e-15)

rel = "output/gelu-quantization-threshold-2026-09-22/interval_results.csv"
aggregate(list(csv.DictReader(source(rel).open())), rel, "common_32768_seed1231", 32768, 1231, "separate_reference")
source("output/gelu-quantization-threshold-2026-09-22/experiment.py")

control_path = "output/hermite-width-shape-sweep-2026-09-23/precision_control_intervals.csv"
control_rows = list(csv.DictReader(source(control_path).open()))
source("output/hermite-width-shape-sweep-2026-09-23/precision_control.json")
source("output/hermite-width-shape-sweep-2026-09-23/diagnose_precision.py")
for io in ["float32", "float64"]:
    aggregate([r for r in control_rows if r["io_precision"] == io], control_path,
              "storage_control", 32768, 20260925, "storage_control", io)

series = {}
for h in WIDTHS:
    rows = sorted([r for r in DATA if r["h"] == h and r["role"] == "main"], key=lambda r:r["power"])
    assert len({r["power"] for r in rows}) == len(rows)
    assert [r["power"] for r in rows] == list(range(11, rows[-1]["power"]+1))
    u = rows[0]["U"]
    for i, r in enumerate(rows):
        assert math.isclose(r["U"], u, rel_tol=2e-15)
        r.update(previous_power=None, decrease=None, decrease_over_U_pct=None,
                 decrease_over_previous_E_pct=None, paired_samples=None)
        if i:
            prev = rows[i-1]
            d = prev["E"]-r["E"]
            r.update(previous_power=prev["power"], decrease=d,
                     decrease_over_U_pct=100*d/u,
                     decrease_over_previous_E_pct=100*d/prev["E"],
                     paired_samples=prev["batch"] == r["batch"])
        # Reference U is independently integrated, E/Q are sample averages.
        # Do not treat their sub-percent differences as confidence intervals.
        assert abs(r["E"]-u) <= r["Q"] + 1e-10
    series[h] = rows

# Descriptive candidates chosen from the observed adjacent-step tables.
# No fitted knee, universal epsilon, cost optimum, or forward stopping rule.
candidate_powers = {1.:14, .5:19, .25:22, .125:27}
observations = {
    1.: "2^14 後改變小且有回升；屬候選，不是單調下降。",
    .5: "2^19 後兩次改善明顯變小；2^20、2^21 略低於原 Hermite，不能忽略抵消。",
    .25: "2^22 後上下小幅波動；不能把 2^24 的局部最低直接稱為最佳。",
    .125: "2^24 開始放慢，2^27 後近乎停滯；float32 限制使總誤差仍偏高。",
}
candidates = []
for h, p in candidate_powers.items():
    rows = series[h]
    row = next(r for r in rows if r["power"] == p)
    later = [r for r in rows if r["power"] > p]
    candidates.append(dict(h=h, candidate_power=p, E=row["E"], E_over_U_pct=row["E_over_U_pct"],
                           Q_over_U_pct=row["Q_over_U_pct"], observation=observations[h],
                           later_adjacent_changes_over_U_pct=[r["decrease_over_U_pct"] for r in later],
                           max_later_absolute_step_over_U_pct=max(abs(r["decrease_over_U_pct"]) for r in later)))

plt.rcParams.update({"font.family":"Arial Unicode MS", "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.unicode_minus":False, "figure.facecolor":"white"})
BLUE, ORANGE, GOLD, GRAY = "#176ca5", "#bd5c36", "#bf891a", "#626b73"


def draw_curve(ax, rows, key):
    for left, right in zip(rows, rows[1:]):
        ax.plot([left["power"],right["power"]], [left[key],right[key]],
                color=BLUE, lw=1.8, ls="-" if left["batch"] == right["batch"] else ":")
    ax.scatter([r["power"] for r in rows],[r[key] for r in rows],s=25,color=BLUE,zorder=4)


def format_axis(ax, ticks):
    ax.grid(axis="y", color="#e7e9ec", lw=.7)
    ax.set_axisbelow(True)
    ax.set_xticks(ticks, [f"$2^{{{p}}}$" for p in ticks])
    ax.set_xlabel("放大倍率 A（每往右一級，倍率加倍）")


fig, axs = plt.subplots(2,2,figsize=(15,10))
fig.subplots_adjust(top=.85,bottom=.09,left=.095,right=.97,hspace=.46,wspace=.26)
fig.suptitle("四種格寬的總平均絕對誤差",fontsize=22,y=.97)
fig.text(.5,.917,"既有 float32 實驗；評估範圍 [-5,5]。藍線：總誤差；灰虛線：未量化 Hermite。",ha="center",fontsize=12)
fig.text(.5,.886,"縱軸為對數刻度。點線連接不同取樣批次；空心菱形是另一批 2²³ 對照，不跨缺級連線。",ha="center",fontsize=11,color=GRAY)
for ax,h in zip(axs.flat,WIDTHS):
    rows=series[h]
    draw_curve(ax,rows,"E")
    ax.axhline(rows[0]["U"],color=GRAY,ls="--",lw=1.4)
    for ref in [r for r in DATA if r["h"]==h and r["role"]=="separate_reference"]:
        ax.scatter(ref["power"],ref["E"],marker="D",s=50,facecolors="white",edgecolors=GRAY,zorder=5)
    p=candidate_powers[h]; point=next(r for r in rows if r["power"]==p)
    ax.scatter(p,point["E"],s=100,facecolors="none",edgecolors=GOLD,lw=2,zorder=6)
    ax.set_yscale("log")
    title=f"格寬 {h:g}  ·  金圈：候選 $2^{{{p}}}$"
    if h==.125:
        title=f"格寬 {h:g}  ·  $2^{{{p}}}$ 後停滯（float32 受限）"
    ax.set_title(title,loc="left",fontsize=14,pad=10)
    ax.set_ylabel("總平均絕對誤差")
    ticks=sorted(set([r["power"] for r in rows][::2]+[rows[-1]["power"],p]+([23] if h!=.125 else [])))
    format_axis(ax,ticks)
fig.savefig(OUT/"total_error_curves.png",dpi=160)
fig.savefig(OUT/"total_error_curves.svg")
plt.close(fig)

fig, axs = plt.subplots(4,2,figsize=(15,17))
fig.subplots_adjust(top=.89,bottom=.065,left=.095,right=.97,hspace=.57,wspace=.26)
fig.suptitle("下降開始變小的位置",fontsize=24,y=.974)
fig.text(.5,.945,"左：把原本 Hermite 誤差設為 100，觀察總誤差。右：每提高一級的改善幅度。",ha="center",fontsize=12)
fig.text(.5,.921,"改善幅度 =（前一級總誤差 − 本級總誤差）÷ 原 Hermite 誤差 × 100%；負值表示變差。",ha="center",fontsize=11)
starts={1.:12,.5:15,.25:19,.125:22}
for (ax,bx),h in zip(axs,WIDTHS):
    rows=[r for r in series[h] if r["power"]>=starts[h]]
    p=candidate_powers[h];point=next(r for r in rows if r["power"]==p)
    draw_curve(ax,rows,"E_over_U_pct")
    ax.axhline(100,color=GRAY,ls="--",lw=1.3)
    ax.scatter(p,point["E_over_U_pct"],s=110,facecolors="none",edgecolors=GOLD,lw=2,zorder=6)
    ax.set_title(f"格寬 {h:g}：$2^{{{p}}}$ 後變化較小" + ("（格式受限）" if h==.125 else ""),loc="left",fontsize=14,pad=12)
    ax.set_ylabel("總誤差（原 Hermite = 100）")
    lo=min(100,min(r["E_over_U_pct"] for r in rows));hi=max(r["E_over_U_pct"] for r in rows)
    ax.set_ylim(lo-(hi-lo)*.09,hi+(hi-lo)*.15)
    for r in rows:
        val=r["decrease_over_U_pct"]
        bar=bx.bar(r["power"],val,width=.58,color=BLUE if val>=0 else ORANGE,
                   alpha=.87,hatch="//" if not r["paired_samples"] else None)
        label=f"{val:+.3f}" if abs(val)<.1 else f"{val:+.2f}"
        bx.annotate(label,(r["power"],val),xytext=(0,5 if val>=0 else -5),textcoords="offset points",
                    ha="center",va="bottom" if val>=0 else "top",fontsize=9)
    bx.axhline(0,color=GRAY,lw=.8)
    bx.margins(y=.24)
    bx.set_title("提高到這一級時，總誤差減少多少",loc="left",fontsize=13,pad=12)
    bx.set_ylabel("改善幅度（原插值誤差的 %）")
    for a in (ax,bx):format_axis(a,[r["power"] for r in rows])
fig.text(.095,.021,"僅整理舊實驗，未補跑。點線／斜線柱：不同批次差值；金圈是觀察候選，並非唯一最佳精度。",fontsize=11,color=GRAY)
fig.savefig(OUT/"convergence_detail.png",dpi=160)
fig.savefig(OUT/"convergence_detail.svg")
plt.close(fig)

payload=dict(domain=[-5,5],table_domain=[-64,64],averaging="uniform x, cell-width weighted",
             definition=dict(U="mean abs(f-H), verified integral",E="mean abs(f-Y), saved samples",
                             Q="mean abs(H-Y), saved samples",step="(E_previous-E_current)/U*100"),
             format="Old float32 input/output; exact integer intermediates; A input/output and endpoint scale, C=(A*h)^2",
             scope="Reanalysis only. No new function evaluation, model inference, proof benchmark, or overview change.",
             selection="Descriptive visual candidates supported by all saved subsequent adjacent changes; not an epsilon rule or optimality claim.",
             rows=DATA,candidates=candidates,source_sha256=SOURCES)
(OUT/"results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")

lines=["# 四種格寬的總誤差收斂整理", "",
       "只使用已保存的實驗資料，沒有補跑新精度。LUT 範圍 [-64,64]；統計範圍 [-5,5]，均勻取樣。",
       "這是舊 float32 輸入／輸出版本，不與純整數 ZKP 成本測試的準確度混用。A 同時控制輸入、輸出與端點值；斜率倍率 C=(A×格寬)²。", "",
       "## 觀察到的候選位置", "",
       "|格寬|候選倍率|總誤差／原插值誤差|量化／插值誤差|後續每級最大絕對變動／原插值誤差|觀察|",
       "|---|---|---:|---:|---:|---|"]
for c in candidates:
    lines.append(f"|{c['h']:g}|2^{c['candidate_power']}|{c['E_over_U_pct']:.4f}%|{c['Q_over_U_pct']:.4f}%|{c['max_later_absolute_step_over_U_pct']:.4f}%|{c['observation']}|")
lines += ["", "候選位置是看完這批資料後的描述，不是已驗證的自動停止規則。『後續』只包含連續已測級數，不含缺級的遠端對照。",
          "曲線有回升或低於未量化 Hermite 的位置；不能把總誤差最低直接當成量化影響最小。",
          "本次不以單一步驟改善小就停止，也沒有先訂 1%、2% 等門檻來挑結果。", "",
          "## 如何讀表", "", "總誤差 = mean|真正函數−量化輸出|。原插值誤差 = mean|真正函數−未量化 Hermite|。",
          "改善幅度 =（前一級總誤差−本級總誤差）÷ 原插值誤差 ×100%。正值是改善，負值是回升。",
          "『較前級減少 %』另以『前一級總誤差』為分母，兩者不可混用。首級沒有前級，故留空。",
          "S = 32768 點／格、seed 20260923；F = 8192 點／格、seed 317。* 表示跨批次，非同一組輸入的配對差值。",
          "U 來自積分，E/Q 來自樣本；沒有保存足夠資料來計算每級差值的信賴區間。很小的變化不宣稱統計顯著。", ""]
for h in WIDTHS:
    rows=series[h]
    lines += [f"## 格寬 {h:g}", "", f"原插值平均誤差 U = {rows[0]['U']:.12e}。", "",
              "|倍率|總平均絕對誤差 E|E/U|較前級減少 %|改善幅度：ΔE/U|Q/U|批次|", "|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        star="*" if r["paired_samples"] is False else ""
        delta="—" if r["decrease"] is None else f"{r['decrease_over_U_pct']:+.6f}%{star}"
        rel="—" if r["decrease"] is None else f"{r['decrease_over_previous_E_pct']:+.6f}%{star}"
        lines.append(f"|2^{r['power']}|{r['E']:.12e}|{r['E_over_U_pct']:.6f}%|{rel}|{delta}|{r['Q_over_U_pct']:.6f}%|{'S' if r['batch'].startswith('shape') else 'F'}|")
    lines.append("")
lines += ["## 另一批已保存的 2^23 對照", "", "32768 點／格，seed 1231；分開列出，不補造缺少的中間級數。",
          "", "|格寬|倍率|總誤差 E|E/U|Q/U|", "|---|---|---:|---:|---:|"]
for r in DATA:
    if r["role"]=="separate_reference":
        lines.append(f"|{r['h']:g}|2^{r['power']}|{r['E']:.12e}|{r['E_over_U_pct']:.6f}%|{r['Q_over_U_pct']:.6f}%|")
lines += ["", "## 格寬 0.125 的數值格式對照", "", "舊對照固定 A=2^26、LUT、整數公式、取樣點；只改輸入／輸出的數值格式。",
          "", "|格式|總誤差 E|E/U|Q/U|", "|---|---:|---:|---:|"]
for r in DATA:
    if r["role"]=="storage_control":
        lines.append(f"|{r['io_precision']}|{r['E']:.12e}|{r['E_over_U_pct']:.6f}%|{r['Q_over_U_pct']:.6f}%|")
lines += ["", "因此 0.125 的後段停滯受到 float32 影響，不能當成純整數 ZKP 的最低足夠精度。",
          "0.25 的高精度端也可能受同類限制，但本次沒有同格寬的配對格式實驗，不能單由曲線確診。", "",
          "## 資料來源", ""]
lines += [f"- `{path}`" for path in SOURCES]
(OUT/"REPORT.md").write_text("\n".join(lines)+"\n")

# Verify all archived sources remain byte-identical and all reported differences
# telescope back to the observed endpoint change. No new precision experiment.
for path,digest in SOURCES.items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
for h,rows in series.items():
    assert math.isclose(math.fsum(r["decrease"] for r in rows[1:]),rows[0]["E"]-rows[-1]["E"],rel_tol=1e-12,abs_tol=1e-18)
audit=dict(source_files_unchanged=True, source_count=len(SOURCES),
           main_cases=sum(len(v) for v in series.values()), other_saved_cases=len(DATA)-sum(len(v) for v in series.values()),
           complete_cell_coverage=True, unique_contiguous_main_powers=True,
           aggregate_saved_means_match=True, differences_telescope=True,
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(dict(candidates=candidates,audit=audit),ensure_ascii=False,indent=2))
