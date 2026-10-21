GELU 指定區段拆細實驗（本session修正後）

固定規則：
1. PPL相對變化一律為 100*(版本PPL / erf GELU baseline PPL - 1)。
2. Last-token top-1 match一律比較每段最後位置與 erf GELU 的首選預測。
3. --parent 只決定沿用哪一輪的區段；不會改變指標的比較基準。
4. 柱高永遠是相對精確 erf GELU 的均勻連續输入區間平均絕對誤差。
不再提供 --metric-baseline，避免誤把起始版本當成指標基準。

執行位置：/Users/jerry/Desktop/THThesis
.venv/bin/python scripts/gelu_refine/run.py --section=-2:0:1 --section=0:2:1 --output output/NEW_CENTER
.venv/bin/python scripts/gelu_refine/run.py --parent output/NEW_CENTER --section=-2:-1:0.5 --section=1:2:0.5 --output output/NEW_OUTER
.venv/bin/python scripts/gelu_refine/run.py --parent output/NEW_OUTER --section=-1:0:0.5 --section=0:1:0.5 --output output/NEW_FULL

--section=左端:右端:interval，可重複指定多區段。
--parent 使用已完成實驗的完整成果目錄。單側或不對稱區段也支援。
--base-width 預設2。--reference 可指定同樣結構的 erf/h2 原始參考目錄。
output 必須是尚未存在的新目錄，避免覆寫。
端點必須是既有節點；interval 要整除指定區段，保留現有節點，且比受影響的每格更細。

兩條路線合併圖各自依序產生：
.venv/bin/python scripts/gelu_refine/plot_sequence.py --experiment output/NEW_CENTER --experiment output/NEW_OUTER --experiment output/NEW_FULL --output output/NEW_SEQUENCE

每組都與同一個起始版本放在一張圖（指標仍比較erf）：
.venv/bin/python scripts/gelu_refine/plot_selected.py --baseline output/NEW_CENTER --experiment output/NEW_OUTER --experiment output/NEW_FULL --output output/NEW_SUMMARY
此 plot_selected 的 --baseline 只選擇放在圖上方的起始版本，所有數字仍以 erf 為基準。

全session全部重新計算：
.venv/bin/python scripts/gelu_refine/recompute_session.py --output output/NEW_FRESH_SESSION
.venv/bin/python scripts/gelu_refine/audit_session.py output/NEW_FRESH_SESSION
restore_session.py 用於本次舊連結更新，含固定session檔名，請勿用於一般新實驗。

全session重算不讀取任何舊推論、token_ids、係數或積分結果；重新處理相同WikiText-2與本機GPT-2模型。
7組完整推論：erf、h2、中央interval1、兩組單側拆細、兩組對稱拆細。
每組2185段、每段最多64 tokens、113711個next-token計分位置；全部12層替換；未量化。
模型表[-64,64]，圖示[-8,8]；模型輸入/輸出float32，係數/運算float64。
完整重算過程中相同數學區間只積分一次，供同一次重跑中的多個圖共用；沒有引用歷史積分數據。

一般run.py可沿用已驗證erf參考，以加快後續實驗；manifest會記錄此事。
需要連erf一起重新推論时，使用recompute_session.py。
輸出 results.json/csv、逐段推論、區間CSV、模型/數值驗證與PNG/SVG/PDF。
PPL更低不等於近似誤差更小，請搭配top1和柱狀圖一起看。

2026-10-06 新增中央優先路線：
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-refined-center-2026-10-05 --section=-1:0:0.5 --output output/gelu-h2-central-negative-half-2026-10-06
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-central-negative-half-2026-10-06 --section=0:1:0.5 --output output/gelu-h2-central-both-half-2026-10-06
兩步都保持 [-2,-1]、[1,2] interval=1，其他區域仍h=2。

extend_overview.py 可在原本單頁總覽加入新實驗，每個版本只出現一次。
--previous 指定已有 overview_figure_manifest.json 和 interval_stats.json 的總覽目錄；首次也可用本session重算目錄。
--experiment、--title 依序各提供一組；--output 指定新目錄。
所有新增版本必須已完成 audit.py，且使用與先前圖相同的 erf GELU baseline。

2026-10-06 新增每格對半：
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-refined-center-2026-10-05 --halve-all --output output/gelu-all-intervals-halved-2026-10-06
--halve-all 必須搭配 --parent，不能與 --section 同時使用。
它把完整 [-64,64] 表中的每一格都乘0.5；不是把所有格子統一改成0.5。
截圖起始設定中央1→0.5，區域外2→1；完整表66→132格，圖中10→20格。
manifest保存全部實際拆細sections，以及refinement_mode=halve_all、halving_factor=0.5。

2026-10-06 新增向外擴展 interval=1：
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-refined-center-2026-10-05 --section=-4:-2:1 --output output/gelu-left-extended-interval1-2026-10-06
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-left-extended-interval1-2026-10-06 --section=2:4:1 --output output/gelu-both-extended-interval1-2026-10-06
第一步結果為[-4,2] interval=1；第二步結果為[-4,4] interval=1。
[-2,2]已有interval=1，不重複指定已達目標寬度的區間。
extend_overview.py會保留已有面板標示的獨立縱軸設定。

分組版總覽（只重排已驗證數據）：
.venv/bin/python scripts/gelu_refine/plot_grouped.py --source output/gelu-overview-extended-interval1-2026-10-06 --output output/NEW_GROUPED
--layout可指定另一份JSON；預設grouped_layout.json。
每組有title、description、panels；每張指定id、condition、parent、title，可選ymax。
parent表示格子設定的接續關係；所有模型指標仍固定比較erf GELU。
程式檢查每版本只出現一次、沒有漏掉版本，以及下一步確實保留並增加上一步的節點。

六組從B0獨立出發：
.venv/bin/python scripts/gelu_refine/run_independent_batch.py --config scripts/gelu_refine/independent_b0_six.json --output output/NEW_B0_SIX
每個config實驗都從h=2參考重新計算，沒有--parent；各組都完整推論並執行audit.py。
config內experiments包含id、sections、title；各組互相獨立。
I5、I6設定分別等同已有A1、A2，但仍各自從B0完整重跑，並在圖上標示此關係。
分組版使用--layout scripts/gelu_refine/grouped_layout_b0_six.json；F組置於共同起點下面。

分組圖現在每張都附「起點／結果」對照表：
欄位為top-1 match、PPL相對變化（vs erf）、PPL。
起點取layout的parent指向版本；B0沒有parent，直接比較erf GELU。
起點與結果的PPL相對變化均維持比較erf，不改成兩者互相比。
.venv/bin/python scripts/gelu_refine/plot_grouped.py --source output/gelu-overview-grouped-b0-six-2026-10-06 --layout scripts/gelu_refine/grouped_layout_b0_six.json --output output/NEW_COMPARISON

正負error分段圖（保留分組與模型指標，另存新PDF）：
.venv/bin/python scripts/gelu_refine/plot_signed_grouped.py --source output/gelu-overview-grouped-b0-six-2026-10-06 --base-pdf output/pdf/gelu_overview_grouped_b0_six_2026-10-06.pdf --output output/NEW_SIGNED
error = erf_GELU(x) - endpoint_Hermite(x)。每個同號小段的柱高=該段signed integral / 該段寬度。
在所有內部error零點拆段；原格子邊界也保留。藍色為正、橘色為負，各段實際寬度連續排列。
菱形與x標籤標示變號位置，包含原格邊界與格內零點。
正負分段積分均由另一套直接端點Hermite公式核對；各段絕對面積之和/原格寬度能重建原MAE。
signed_interval_stats.json/csv保存高精度左右邊界、signed mean、signed area與正負方向。
PPL、top1沿用同份已驗證模型數據；error呈現方式改變不需要重新推論。
原始PDF不覆寫，--output需使用新目錄。

【固定要求：雙圖同步，2026-10-06】
以後新增實驗或修改分組／表格／標色，必須同時更新以下兩份固定PDF：
/Users/jerry/Desktop/THThesis/output/pdf/gelu_overview_parent_comparison_2026-10-06.pdf
/Users/jerry/Desktop/THThesis/output/pdf/gelu_overview_signed_parent_comparison_2026-10-06.pdf

流程：
1. 新實驗完成run.py和audit.py後，使用同一份實驗摘要與分組layout生成絕對error總覽。
2. plot_signed_grouped.py的--source指向這份絕對error總覽目錄；--base-pdf指向該目錄的overview.pdf。
3. 分別檢查兩份PDF版面與實際圖形；核對通過後更新上述兩個固定路徑及對應資料／程式／ZIP。
4. 執行下列同步核對；若來源資料目錄變更，傳入新來源，不能僅核對舊檔：
.venv/bin/python scripts/gelu_refine/check_overview_alignment.py --absolute-source output/ABSOLUTE_OVERVIEW --signed-source output/SIGNED_OVERVIEW
預設PDF路徑為上述兩個固定檔名；也可用--absolute-pdf、--signed-pdf明確指定。

兩者必須一致：實驗ID、順序、組別、起點、原始interval、模型指標、起點／結果表格及紅字規則。
error柱的定義與正負方向、變號位置及縱軸可以不同。
紅字：top-1 match較高、PPL相對變化絕對值較小；PPL原始值不標紅；相同顯示值不標紅。
保留去重後排列，不恢复組別小段說明或頁尾說明。只更新一份PDF不算完成。
根目錄AGENTS.md保存此要求，供後續session沿用。

圖表 section 樣式（使用者已核准）：所有圖白底，原始 section 柱組之間留細白縫，下方只保留短刻度與單排邊界數字；不加 section 底色、垂直線、括號、格條或頂部範圍標籤。每側白縫上限 0.6 pt，微小 signed 子段兩側共用自適應間距，至少保留70%畫寬；同一 section 內正負切分保持相連，變號座標與柱高不變。正負 error 保留藍／橘柱與金色變號標記，圖例置於圖下方。

使用者已刪除「縱軸獨立放大」圖內文字；保留實際尺度設定，後續製圖不恢復該文字。

2026-10-06 U1：從B0將完整[-64,64]全部interval改為1（128格），圖示[-8,8]有16格。
.venv/bin/python scripts/gelu_refine/run.py --section=-64:64:1 --output output/NEW_B0_ALL_INTERVAL1
.venv/bin/python scripts/gelu_refine/audit.py output/NEW_B0_ALL_INTERVAL1
新增布局：scripts/gelu_refine/grouped_layout_with_uniform1.json；U1的parent為B0，放在F組。
模型指標仍比較erf GELU；起點／結果表分別顯示B0與U1。
extend_overview.py保留已從圖中去重的實驗數據，供aliases核對，不重新畫出重複版本。

2026-10-06 全範圍細分三組：U2=0.5、U3=0.25、U4=0.125，皆從B0獨立重新推論，完整模型表[-64,64]。
.venv/bin/python scripts/gelu_refine/run_independent_batch.py --config scripts/gelu_refine/independent_b0_uniform_fine.json --output output/NEW_UNIFORM_FINE
布局：scripts/gelu_refine/grouped_layout_uniform_fine.json；U1–U4統一置於G組，由寬至細排列，每組parent=B0。
細格保留所有section邊界短刻度；密集時只顯示間隔足夠的座標數字，避免重疊。
細分誤差圖使用獨立縱軸；signed圖即使誤差小於25×10^-6也按實際量級設定軸限，不加已刪除的文字。

正式發佈前核對實際 SVG 柱高、柱寬、邊界刻度、表格標色：
.venv/bin/python scripts/gelu_refine/audit_overview_geometry.py --source output/gelu-overview-parent-comparison-2026-10-06
.venv/bin/python scripts/gelu_refine/audit_overview_geometry.py --source output/gelu-overview-signed-parent-comparison-2026-10-06
接著執行 check_overview_alignment.py 核對兩份正式 PDF。

2026-10-12 P3：從 B0 只把 [0,2] 的 interval=2 改為 1，新增節點 1。
原始實驗：output/gelu-p3-positive-central-2026-10-12；預測驗證：output/gelu-p3-validation-2026-10-12。
.venv/bin/python scripts/gelu_refine/run.py --section=0:2:1 --output output/NEW_P3
.venv/bin/python scripts/gelu_refine/audit.py output/NEW_P3
實測 top-1 match=95.0572%（2077/2185），PPL=71.94852355，相對 erf=-0.546239%。
原相加法預測 PPL=72.01352528；B0 gradient 一階預測=71.94003347；兩者方向符合，幅度不同。
原始預測檔案保留，不用實測結果回寫預測；pre_run_forecasts.json 保存跑前副本與檔案指紋。
P3 在 F 組 I1 後面，各組仍獨立從 B0 出發；最新固定總覽各20張、8組。
雙圖資料目錄的 grouped_layout.json 及 scripts/gelu_refine/grouped_layout_deduplicated.json 同步。

2026-10-12 接著驗證 P1、P2：兩組都從 B1 獨立出發，P2 不接續 P1。
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-refined-center-2026-10-05 --section=1:2:0.5 --output output/NEW_P1
.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-h2-refined-center-2026-10-05 --section=0:1:0.5 --output output/NEW_P2
兩組各自再執行 audit.py；原始資料為 output/gelu-p1-positive-outer-2026-10-12、output/gelu-p2-positive-inner-2026-10-12。
原始預測仍保留於 output/gelu-section-error-diagnosis-2026-10-06；跑前副本與比較在 output/gelu-p1-p2-validation-2026-10-12。
P1 PPL=72.35739500、top-1=98.9474%（2162/2185）；P2 PPL=72.33394684、top-1=99.0389%（2164/2185）。
兩組一階預測的絕對PPL誤差都比相加法小；連同P3為3/3組，僅代表這三個既定案例，不能推論普遍較準。
P1、P2放在最後的新H組，parent均為B1；最新固定總覽各22張、9組，保留原20張的數據、尺度與相對順序。

2026-10-13 全量重新驗證 B0→B1 是否值得做：
資料 output/gelu-b0-b1-fresh-validation-2026-10-13；recompute_predictions.py 重新跑全部B0並計算全量梯度，不沿用舊乘積，預測階段不跑完整B1模型。
相加法用 L(I1)+L(P3)-L(B0)；一階用 B0 gradient × 假設B1−B0修正；兩種預測先封存於 frozen_predictions.json。
之後正式重跑：.venv/bin/python scripts/gelu_refine/run.py --section=-2:0:1 --section=0:2:1 --output output/NEW_B1_RERUN
原始重跑資料 output/gelu-b0-b1-fresh-rerun-2026-10-13；audit.py 通過，逐段結果完全重現舊B1。
相加法PPL預測72.28510355；一階72.00639572；重新實測72.35040937。兩者判對更接近erf，這組相加法數值較準。
以保留erf行為的標準，B0→B1值得做；原始PPL本身上升，不能說這個分數變低。
既有B1結果已知，這次為重新計算與重現驗證，不是未知組別的盲測。原P1/P2/P3預測保留。
雙圖保留既有B1、不加重複圖，仍各22張、9組；模型指標、數值柱高、尺度、排列及標色一致。

2026-10-13 新增 U5：從 B0 獨立出發，完整 [-64,64] interval=0.0625，共 2048 格；不接續 U4。
先保存預測：output/gelu-u5-validation-2026-10-13/frozen_prediction.json 與 frozen_prediction.sha256。
預測僅為相對 erf PPL 變化的絕對值：abs(U4.delta_ppl_pct)/16 = 0.0000016198365156150363%。
再執行：.venv/bin/python scripts/gelu_refine/run.py --section=-64:64:0.0625 --output output/gelu-b0-uniform-u5-2026-10-13
驗證：.venv/bin/python scripts/gelu_refine/audit.py output/gelu-b0-uniform-u5-2026-10-13
比較：.venv/bin/python output/gelu-u5-validation-2026-10-13/compare_prediction.py
實測 PPL=72.34368913368944；相對 erf=-0.0000055726261161126445%；top-1=100%（2185/2185）。
U4→U5 的 PPL 相對變化絕對值只縮小 4.65084 倍，實測為預測的 3.44024 倍；不支持固定每次縮小16倍。
原因尚未另行診斷，不可將差異直接歸因於計算精度。原預測不改寫。
U5 放在 G 組 U4 後面；兩份總覽各23張、9組，既有22張設定與模型數據保留。
