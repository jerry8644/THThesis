GELU 指定區段拆細實驗（本session修正後）

2026-11-02 U1 局部12格，可重複按頻率拆細：
資料 output/gelu-u1-recursive-frequency-budget12-2026-11-02。使用者指定只改、只計[-4,2]；U1的6格逐次選當前最大使用次數格對半拆，子格可再次選中；每步重新跑2185段、12層的全量計數，六步到12格。
RF12最後[-2,0]格寬0.25，其餘1；UF12對照[-4,2]格寬0.5，其餘1，兩者局部12格、完整134格、範圍外節點/值/斜率完全相同。完整U2只有局部格數相同，外側更細，僅作額外參考。
最後RF12標準程式獨立重跑與動態最後一步所有係數及2185段分數相同，audit通過；PPL=72.34856647013585，相對erf+0.006736323222744645%。UF12沿用既有驗證結果：72.33966161422381、-0.005572774533313396%。
主要還原比較使用兩批各32段、3414個計分位置的整組機率TV。RF12／UF12倍數為4.538547／4.675003，GELU實際輸入平均絕對誤差倍數為2.729058／2.718335，均勻較好；不是「均勻GELU誤差更大仍獲勝」的例子。不宣稱所有不均勻較差、獨立全新驗證或實際加速。64段距離不可混稱全量2185段結果。
重現：先複製原protocol.json與protocol.sha256到新目錄，再執行：
  .venv/bin/python scripts/gelu_refine/adaptive_frequency.py --initial output/gelu-b0-all-interval1-2026-10-06 --domain -4 2 --steps 6 --output output/NEW_RECURSIVE/search
  .venv/bin/python scripts/gelu_refine/finish_recursive_frequency.py prepare output/NEW_RECURSIVE
  .venv/bin/python scripts/gelu_refine/check_output_fidelity.py output/NEW_RECURSIVE/fidelity --cases-json output/NEW_RECURSIVE/fidelity_cases.json --sample-plan output/gelu-output-fidelity-check-2026-11-02/plan.json
  .venv/bin/python scripts/gelu_refine/report_recursive_frequency.py output/NEW_RECURSIVE
  .venv/bin/python scripts/gelu_refine/finish_recursive_frequency.py stage output/NEW_RECURSIVE
stage包含雙圖生成、幾何與同步核對；仍須目視檢查新增面板並保存visual_validation.json後才publish。正式總覽新增W組UF12/RF12，各126張、24組；保留前124張，搜尋中間狀態保留於search，不作重複最終面板。獨立比較圖gelu_recursive_frequency_budget12_2026-11-02.pdf。來源及ZIP包含recursive_frequency子目錄中的完整計數與診斷證據。

2026-11-02 Hermite + Remez 選次數前的離線曲線表：
資料 output/gelu-hermite-remez-degree-table-2026-11-02；RESULTS.md 與 error_table.json 為六格 [-2,4]、三至十次的48組連續最大絕對誤差。
重現：.venv/bin/python scripts/gelu_refine/degree_error_table.py build output/NEW_DEGREE_TABLE
接著：.venv/bin/python scripts/gelu_refine/degree_error_table.py audit output/NEW_DEGREE_TABLE
32組正側擬合加鏡像建出六格，48組全部以直接erf公式獨立複核；110位擬合、140位複核，非區間算術機器證明。
coefficients.json 的 merged 是 t=x-left 的完整 GELU 係數，正側線性項已合併，不可再加x。保存理想Hermite與原U1儲存係數兩種H+C分解。
無端點限制，尚未選epsilon或混合次數配置；沒有dataset、模型推論、定點或zkp成本測試。本表不新增模型總覽面板，正式雙圖維持124張、23組。
初次複核因整數端點使部分二分中點降成一般浮點數，封存於 output/gelu-hermite-remez-degree-table-initial-check-2026-11-02；已改用高精度端點，48組多項式係數完全不變，未放寬驗證門檻。
同日新增平均絕對誤差：.venv/bin/python scripts/gelu_refine/add_degree_mean_error.py output/NEW_COMPLETED_DEGREE_TABLE
輸入須已完成build與audit且尚未加平均值；沿用固定係數，計算整格abs(error)積分/格寬。48組加原Hermite六格共54組，140位解析積分與90位數值積分逐段核對通過。
RESULTS.md同表以最大/平均兩列呈現，使用乘10次方，不使用e記法；error_table.json新增mean_absolute_errors，原最大誤差完全不變。舊報告封存於previous_maximum_only，原係數/跑前計畫保留。仍是離線曲線表，正式雙總覽不變。
同日原Hermite獨立表：uncompensated_error_table.py output/NEW_UNCOMPENSATED_TABLE；既有資料output/gelu-u1-uncompensated-error-2026-11-02。
誤差曲線：plot_uncompensated_error.py INPUT_TABLE_DIR NEW_CURVE_DIR；既有圖output/gelu-u1-uncompensated-curves-2026-11-02/hermite_error_curves.png及.svg。
圖上方為[-2,4]整體，下方六格細節；error=精確erf GELU-Hermite，藍正橘負，金色標出[2,3]內x約2.898433的變號並局部放大。白底、次方標示，圖像與極值核對通過，仍不新增模型總覽面板。
補償前後曲線：plot_compensated_error.py DEGREE_TABLE_DIR ORIGINAL_CURVES_DIR NEW_OUTPUT_DIR --degree 8（支援3至10）。本次示意output/gelu-hermite-remez-degree8-curves-2026-11-02/hermite_remez_error_curves.png及.svg；八次只為展示選擇，並非使用者已決定最終次數。
上方左右為原Hermite與補償後整體，下方六格為補償後細節；各軸次方明示，沿用已固定係數，不重擬合。沒有把補償後端點強制歸零，格間分開畫，不暗示接縫連續；高精度極值與版面核對通過。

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


2026-10-21 從 U1 獨立出發搜尋不均勻 interval：
五組原始資料：output/gelu-u1-nonuniform-2026-10-21/N01–N05；search_plan.json、search_results.json、RESULTS.md 保存計畫與全部結果。
N01=[-3,3] 0.5；N02=[-4,4] 0.5；N03=[-2,2] 0.25；N04=[-3,3] 0.25；N05=[-3,0] 0.25、[0,3] 0.5。其餘 interval=1，所有組別 parent=U1，互不接續。
全部完成 2,185 段全量推論與 audit.py，均使用同一 erf GELU baseline。
本輪最佳 N04：146 格，PPL=72.3439854162618，相對 PPL=+0.0004039759598173376%，top-1 match=2185/2185。
U2 相對 PPL=-0.00550878513260189%；N04 絕對偏差縮小13.6364倍，格數比U2少42.96875%。只代表這份資料的本輪搜尋結果，未作獨立資料驗證，不宣稱全域最佳或實際加速。
新實驗加入 I 組，雙圖各28張、10組；舊版封存於 output/gelu-u1-nonuniform-2026-10-21/previous_overview。
run.py 與 audit.py 優先讀取 YCThesisRepo-macos/src/models/gpt2，逐一核對原參考的模型檔案指紋後才執行，無需原 Hub 暫存路徑。
重現批次：.venv/bin/python scripts/gelu_refine/search_u1_nonuniform.py output/NEW_SEARCH （先複製 search_plan.json 至新目錄）。


2026-10-21 第二輪 U1 中央內部混合 interval：
原始資料 output/gelu-u1-mixed-2026-10-21/Q01–Q10；search_plan.json 與指紋保存跑前計畫，RESULTS.md、comparison.csv 保存全部成功與失敗結果。
[-3,3] 切成六個長度1的區段，混用1、0.5、0.25、0.125；其餘維持1，各組均從U1獨立出發。Q01/Q02對照中央較細與兩端較細（150格）；Q03–Q10相同六段寬度組合的排列與左右對調（各143格）。不是每一小格寬度都唯一的任意節點搜尋。
十組全部完成2185段全量推論與audit.py。勝U2：Q01, Q02, Q04；勝前輪N04：Q01, Q04。
本輪最佳Q01：六段interval依序0.5、0.25、0.125、0.125、0.25、0.5，共150格，PPL=72.34373346790066，相對PPL=+0.0000557101330179%，top-1=2185/2185。
最佳不對稱交錯Q04：六段interval依序1、0.25、0.5、0.25、0.5、0.125，共143格，PPL=72.34375092395106，相對PPL=+0.0000798394657053%，top-1=2182/2185。相對PPL絕對偏差比U2小約69倍。
新實驗加入J組，兩份固定總覽各38張、11組；上一版封存於本輪previous_overview。同步更新資料、分組與ZIP。新圖縱軸依實際最大柱高設定，audit_overview_geometry.py增加柱高不得被縱軸截斷的檢查。不恢復「縱軸獨立放大」文字。
結果僅代表同一份評分資料上的本輪搜尋，未驗證獨立資料，不宣稱全域最優或實際加速。


2026-10-22 U1 單位區段內不等距、減少格數：
原始資料 output/gelu-u1-irregular-2026-10-22/R01–R08；跑前計畫及指紋在search_plan.json、search_plan.sha256，各組完整分割點在nodes/Rxx.json與實驗內requested_nodes.json。
run.py 新增 --nodes（完整排序JSON陣列），需搭配 --parent，不能混用 --section/--halve-all；保留全部parent節點、零點及[-64,64]範圍，允許單一單位區段內不等距。audit.py核對原始節點指紋、實際格點，並對實際候選執行獨立高精度公式檢查。
全部8組從U1獨立推論2185段並通過audit.py；R01–R03參考Q04配置減少分割點，但parent仍是U1。所有指標仍比較相同erf GELU。
達標條件：總格數<143，且abs(相對PPL)<0.00550878513260189%。7/8達標，只有R04未達標。
最少達標格數134：R05、R08，其中R05相對PPL與top-1較好。R05在[-3,3]每個單位拆成0.4375+0.5625，其餘interval=1；新增節點[-2.5625,-1.5625,-0.5625,0.4375,1.4375,2.4375]。PPL=72.33999611971505，相對PPL=-0.005110390769635931%，top-1=2182/2185。比Q04少9格，但相對PPL不如Q04；符合優於U2門檻。
本輪相對PPL最佳R03：139格，PPL=72.34374638800472，相對PPL=+0.00007356947013814619%，top-1=2182/2185；比Q04少4格且相對PPL更接近零。R03配置等同Q04去除2.125、2.375、2.625、2.75四個節點；[2,3]依序寬0.25、0.25、0.375、0.125。
完整八組結果與每個單位內的寬度在RESULTS.md、comparison.csv、comparison_summary.json。這是固定評分資料上的搜尋，未驗證獨立資料，不宣稱全域最少格數或實際加速。
新增K組；兩份正式總覽各46張實驗圖、12組，保留原38張。舊版封存於本輪previous_overview；雙圖幾何、標色、同步與版面均須核對後發佈，並更新ZIP。
重現單組：.venv/bin/python scripts/gelu_refine/run.py --parent output/gelu-b0-all-interval1-2026-10-06 --nodes output/gelu-u1-irregular-2026-10-22/nodes/R05.json --output output/NEW_R05
重現批次：先把search_plan.json與nodes目錄複製至新目錄，再執行search_u1_nonuniform.py；輸出目錄必須未有舊實驗。

2026-10-22 U1 十種自由不等距方法（T01–T10）
資料：output/gelu-u1-ten-methods-2026-10-22；RESULTS.md按abs(相對PPL)排序。
十組均從U1獨立建立，單位內不等距，146–176格，全部比U2（256格、abs相對PPL=0.00550878513260189%）更接近精確erf GELU；全量2185段及audit通過。
最佳T02：150格、相對PPL=+0.000011425792334485152%、PPL=72.34370143097313、top-1=2185/2185。格數較少不代表PPL最好；R05不再作最佳PPL代表。
完整方法、節點、跑前指紋及對照：search_plan.json、nodes/、comparison_summary.json；報告產生器 scripts/gelu_refine/report_u1_ten_methods.py。
雙圖新增L組後各56張、13組；原46張保留。stage_u1_search_overview.py為新圖設定adaptive_tick_labels=True，以數字實際寬度避免重疊，保留每一邊界短刻度；plot_grouped.py與plot_signed_grouped.py共用設定。
核對：audit_overview_geometry.py兩份都通過；check_overview_alignment.py通過；previews/已目視逐張檢查。previous_overview/保存前版，*_first_layout保存初版排版，不作正式輸出。
重現：複製search_plan.json、search_plan.sha256與nodes/到新目錄，執行search_u1_nonuniform.py，再執行report_u1_ten_methods.py。模型與評分資料沿用既有設定；未做獨立資料驗證。

2026-10-22 B0長度2區段內自由不等距（V01–V11）
資料：output/gelu-b0-ten-methods-2026-10-22。目標為格數<128且abs(相對PPL)<abs(U1)=0.039836161043194096%。全組保留B0每隔2節點，[-4,4]內四區段均不等距，外側interval=2。
共11組實測、10組達標；V10失敗仍保留。初始V01–V10計畫/結果為initial_*，V11在V10失敗後另凍結設定，不回寫原計畫。RESULTS.md與comparison.csv按接近零排序，nodes/保存精確節點。
最佳V08：84格、PPL=72.34337696916566、相對PPL=-0.00043707468264653215%、top-1=2185/2185。比U1少34.375%格數，絕對偏差縮小91.1427倍。所有組均全量2185段及audit通過；未作獨立資料驗證。
更新：run.py --nodes現在可不帶--parent，預設從B0（base-width=2）建立；仍驗證保留所有起點節點。這取代先前「--nodes必須帶--parent」的限制。
重現：複製search_plan.json、search_plan.sha256、initial_*與nodes/到新目錄，執行search_node_methods.py，再執行report_b0_node_methods.py。若只重現初始十組，改用initial_search_plan.json及其SHA256。
新增M組後雙圖各67張、14組，含V10失敗例，前56張保留。stage_u1_search_overview.py可從plan讀parent_id/outside_width，兩圖皆由同一布局建立；center_tick_labels與adaptive_root_labels只為新圖啟用。
雙圖幾何、同步及目視檢查已通過；previous_overview保存前版，*_first_layout與*_second_layout為排版修正前的封存。

2026-10-22 更正範圍後的U1搜尋：只修改、只計數[-4,2]（Z01–Z12）
資料 output/gelu-u1-local-minus4-plus2-2026-10-22。範圍外完整保留U1；U2/U3/U4的區域格數分別12/24/48，必須嚴格較少，且abs相對PPL嚴格較小。先前全範圍格數比較不能代表達到本輪目標。
成功代表：Z01=11格、-0.005206212646569064%勝U2；Z10=18格、-0.00016226355573634166%勝U3；Z12=18格、-0.000009346487594985575%勝U4且勝U3，但不滿足U2格數限制。全部12組完整2185段推論及audit通過。
report_local_search.py驗證區域外節點、區域格數、起點、檔案指紋與三項目標；結果見RESULTS.md、comparison_summary.json。append_local_candidate.py將追加前計畫與結果存入plan_history；refine_local_ppl_root.py以完整PPL尋找正負交界。N03是既有相同端點對照，記於reused_reference.json，不重複呈現。
run.py新增integrate_endpoints，精確相減實際端點後才積分，避免浮點h=b-a再重建右端點的偏差；仍維持1e-35核對門檻。Z05保留修正前積分與圖，原推論檔案完全不變。新候選採正確端點。
雙圖新增N組，各79張、15組；新圖標示[-4,2]區域格數，前67張保留。audit_overview_geometry.py兩份及check_overview_alignment.py通過，previews/完成目視檢查。previous_overview保留前版。


2026-10-23 最新要求：從B0獨立出發，只修改、只計數[-4,2]，比較U1/U2/U3/U4。
資料 output/gelu-b0-local-minus4-plus2-2026-10-23；範圍外完整維持B0 interval=2，保留全部B0偶數邊界。目標區域格數嚴格少於6/12/24/48，且abs相對PPL分別嚴格小於U1/U2/U3/U4。不得混用先前U1、U2或U3起點的結果。
X01–X06共6組，全部區域5格、完整2185段推論及audit通過。X01重現既有B1，完整coefficients及所有樣本完全相同，並非未知設定盲測；總覽沿用B1，不新增重複圖。X02、X03、X05未勝U2仍保留全部結果；X04勝U1/U2。
X06同時達成四個目標：區域5格，PPL=72.34369820815388，相對PPL=+0.000006970919907978157%，top-1=2163/2185。區域分割點[-4,-2,-0.985459626721,0,1.014540373279,2]，依序格寬[2,1.014540373279,0.985459626721,1.014540373279,0.985459626721]。abs相對PPL比U4小約3.71793倍；top-1低於U4，不宣稱所有模型指標較好。
先測三種5格位置，再保持5格，用完整相對PPL正負交界縮小內點同移量；跑前節點與計畫指紋、每次追加前plan_history全部保留。scope.json、RESULTS.md、comparison_summary.json及search_complete.json核對四項目標；all_targets_met=true。這是同一評分資料上的自適應搜尋，可能涉及誤差抵消，未作獨立資料驗證，不宣稱全域最少格數或實際加速。
新腳本 refine_b0_local_ppl.py、report_parent_local_search.py；search_node_methods.py及append_local_candidate.py支援無parent的B0局部搜尋。stage_u1_search_overview.py支援overview_same_as去重，舊設定保留。新增O組5張圖，雙圖各84張、16組；前79張保留。兩份幾何、同步與全部新圖目視檢查通過，PDF/ZIP同步；previous_overview保存前版，first_layout保存去重前圖。
使用者中途改起點前已完成的U3三組W01–W03保留於output/gelu-u3-local-minus4-plus2-2026-10-23，標為superseded，不當作本次B0結果，不加入本輪總覽。


2026-10-23 新一輪U2與U3局部搜尋：只修改、只計數[-4,2]，三條路線全部達成。
三項條件分別為U2→勝U3（區域<24格、abs相對PPL<0.00035257900713459023%）、U2→勝U4（<48格、abs相對PPL<0.00002591738424984058%）、U3→勝U4（<48格、同U4門檻）。各組直接從各自U2/U3獨立建立，範圍外保持各自起點，不沿用前輪B0或U1結果。
U2資料 output/gelu-u2-local-minus4-plus2-2026-10-23/Y01–Y08；U3資料 output/gelu-u3-local-minus4-plus2-2026-10-23/W01–W05。總計13組完整2185段、113711個計分位置與audit通過；其中W01–W03是前次已有結果，本次重新核對後沿用，resumed.json保存恢復原因，不當作未知設定盲測。本次新增Y01–Y08及W04/W05共10組。
Y08：從U2，區域20格，PPL=72.34367832730449，相對PPL=-0.000020510189402411783%，top-1=2185/2185，同時勝U3/U4。[-2,2]主要interval=0.25，唯[-0.5,0]分割點為-0.403905728865，格寬0.096094271135+0.403905728865；其餘保持U2 interval=0.5。Y06、Y07也勝U3，Y01–Y05未達本輪U3/U4門檻，全部保留。
W05：從U3，區域44格，PPL=72.34368321469715，相對PPL=-0.000013754392935716453%，top-1=2185/2185，勝U4。[-3,2]主要interval=0.125，唯[-0.25,0]分割為0.1+0.15（內點-0.15），其餘保持U3 interval=0.25。W04同為44格、相對PPL=-0.000014493272104676436%，亦勝U4；W01–W03未勝U4。
U2先測正側內點位置，未找到交界後，依已驗證的U2逐段分析選[-0.5,0]，保持20格以完整PPL縮小正負交界。selection_evidence.json、family_history、plan_history、family.json及各組跑前節點指紋保留全部歷程。數據只代表同一評分資料上的搜尋，接近零可能涉及誤差抵消，未作獨立資料驗證，不宣稱全域最少格數或實際加速。
整合資料 output/gelu-u2-u3-local-combined-2026-10-23，含兩條來源計畫與歷史source_searches/、全部原始實驗、RESULTS.md、comparison.csv、comparison_summary.json、scope.json、completion_evidence.json。all_three_routes_met=true；額外核對每組區域外節點、values及cell_slopes完全等於各自起點，並逐組從全部保存loss重算PPL。
新增P組（U2，8張）與Q組（U3，5張），兩份正式總覽各97張、18組，前84張保留。兩份幾何、標色、同步及26張新圖目視檢查通過；PDF/ZIP與來源同步，previous_overview保存前版。stage_u1_search_overview.py支援group_definitions與逐組parent_id/outside_width；本輪新圖minimum_ymax=0，依實際柱高設定縱軸，舊圖設定不變，不恢復「縱軸獨立放大」文字。
新增腳本refine_parent_local_ppl.py與collect_parent_local_searches.py；前者依family.json保存的設計進行全量PPL交界搜尋，後者先驗證兩個來源的全部目標，再整合成共同雙圖資料。所有失敗候選與未找到交界的family紀錄保留，不覆寫成成功結果。


2026-10-23 X06／Y08 取最近2次方interval的對照與補測。
此輪「2次方」指每一格寬度本身為2^k（2、1、0.5、0.25、0.125等），不是節點只需落在1/64等最小刻度。格數與修改範圍仍只計[-4,2]，範圍外維持各自起點。
X06取最近值後變為[2,1,1,1,1]，完全等同已驗證X01／B1，5格，相對PPL=+0.009283740144394592%，僅保留勝U1，未保留勝U2/U3/U4效果；原X06為+0.000006970919907978157%。不新增相同設定的重複圖。
Y08特殊區段[-0.5,0]的0.096094271135+0.403905728865逐格取最近值為0.125+0.5，總長0.625而非0.5，不能直接放回原範圍。若保留此區段總長及兩格，唯一正寬度2次方組合為0.25+0.25，完全等同已驗證Y01，區域20格、相對PPL=-0.000541277334831225%，未保留勝U3/U4；原Y08為-0.000020510189402411783%。不新增Y01重複圖。
另從U2獨立補測D01、D02，皆區域21格，全部[-64,64]interval皆為2的整數次方，[-4,2]外完整維持U2。D01在[-0.5,0]使用0.125+0.125+0.25，相對PPL=-0.0005565309997623835%，PPL=72.34329055005414；D02為0.125+0.25+0.125，相對PPL=-0.0005858713024942119%，PPL=72.34326932419556。兩組均未勝U3/U4，但top-1皆2185/2185，完整2185段、113711計分位置及audit通過。失敗結果保留，不能推論所有2次方配置皆不可能達標。
資料 output/gelu-power2-interval-check-2026-10-23，含跑前search_plan與節點指紋、rounding_references.json、power2_validation.json、completion_evidence.json、RESULTS.md與comparison.csv。report_power2_check.py核對既有對照指紋、合法總長、格數與全部2次方寬度；並核對區域外節點/values/cell_slopes及全量loss重算PPL。兩組不同的21格候選皆保留。
雙圖新增R組2張，正式總覽各99張、19組，前97張保留。兩份幾何、標色、同步與新增四張圖目視檢查通過，PDF/ZIP及來源同步；previous_overview保存前版。這是同一評分資料上的對照，不宣稱泛化或實際加速。若要堅持2次方間距，後續應在此限制下重新搜尋，不能假定原節點取最近值仍達標。


2026-10-27 U1 單點策略重現與獨立資料驗證（C01–C13）。
使用者明確選擇：允許不等距，節點固定在1/65536刻度；不是每個interval只能為2^k。只修改、只計數[-4,2]，全部直接從U1獨立建立，保留U1所有節點，範圍外節點、values、cell_slopes完全相同。本輪全組固定區域11格，同時少於U2/U3/U4的12/24/48格。
資料 output/gelu-u1-strategy-replication-2026-10-27。先用已驗證U1逐段使用頻率與同位置修正影響選[-1,0]；固定新增點-2.5、-1.5、0.5、1.5，只移動[-1,0]的一個內點。C01(k=32768)相對PPL=-0.004918522194030661%，C02(k=8192)=+0.021842533189020408%，先找到正負交界，再以全量計分損失縮小範圍，位置全部取65536分之一的整數刻度。原始資料為既有WikiText-2 raw test，2185段、113711計分位置；全部13組完整推論與audit通過，包含失敗候選與鄰近刻度檢查。先前Z/X結果只用作提出假設，不宣稱未知模型盲測。
最終固定C11，k=21915，[-1,0]內點=-43621/65536=-0.6656036376953125，兩格寬21915/65536=0.3343963623046875及43621/65536=0.6656036376953125；其餘[-3,2]單位段各加中點，[-4,-3]及[-4,2]外保持U1。搜尋PPL=72.34368978896211，相對PPL=-0.000004666848929524292%，top-1=2179/2185，三條路線皆達標，abs相對PPL比X06更小。附近k=21914的C12為-0.00000533632732446776%、k=21916的C13為-0.000005108415335186578%，兩者仍符合三項門檻。這些鄰近檢查都在固定候選、查看驗證結果之前完成。
獨立驗證使用Salesforce/wikitext的wikitext-2-raw-v1 validation，revision b08601e04326c79dfdd32d625aee71d232d685c3；parquet SHA256=204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c。相同去空行/標題、每段最多64 tokens規則，1841段、100447計分位置；與搜尋資料沒有完全相同的輸入token序列。先跑精確erf與U2/U3/U4對照且封存分數，待candidate_freeze.json及SHA256固定C11後才評估與查看候選的驗證結果，之後不回頭調節點。frozen_search保存固定時的原始計畫、分數與指紋，protocol保持跑前內容不回寫。
驗證結果：精確erf PPL=74.47933491990331；C11 PPL=74.47826025216425，相對PPL=-0.0014429072711430457%，top-1=1834/1841。驗證U2=-0.005916532097327565%、top-1=1838/1841；U3=-0.0003157261599939787%、U4=-0.000017457649259533525%，兩者top-1皆1841/1841。各自比較驗證資料自己的精確erf baseline，不能套用搜尋資料的基準數字。
判定：搜尋資料成功重現三項PPL/格數目標；獨立驗證只維持U1→U2，未維持U1→U3/U4。overall_strategy_success_on_all_three_targets=false，不能宣稱已重現跨資料的三項成功。不因驗證失敗回頭調參，也不宣稱全域最優或實際加速。
新腳本refine_u1_strategy.py、validate_strategy_heldout.py、report_u1_strategy_replication.py、plot_u1_strategy_replication.py。heldout內保留全量原始分數、各自模型對照、token指紋、full-loss重算及獨立直接公式模型抽查；configuration.json記錄實際uniform interval，原result.h只是舊評估器命名標籤，不可用來判斷實際節點寬度。RESULTS.md與strategy_summary.json明確分開搜尋/驗證；strategy_validation.png獨立比較兩份資料，紅柱只表示該份資料中相對PPL絕對值最小，候選用黑框標記。
雙圖新增S組13張搜尋資料的實驗圖，各112張、20組，前99張保留；正式雙圖仍只用原WikiText-2 test與同一erf baseline，驗證資料不混入正式圖分數，另在驗證報告/診斷圖呈現。兩份幾何、標色、同步與26張新圖目視檢查通過，PDF/ZIP與來源同步；previous_overview保存前版。所有13組raw資料、跑前計畫、固定候選、獨立驗證結果及未達標結果均保留。

2026-10-27 Z12／X06／Y08逐interval方向診斷與跑前新節點驗證（AD01–AD06）。
資料 output/gelu-interval-direction-2026-10-27；只修改、只計數[-4,2]，其他範圍維持各自parent。Z12=U1起點18格，X06=B0起點5格，Y08=U2起點20格。診斷定義C_i=L(目前配置)-L(只把該格換成精確erf)，全部12層介入，其他格公式固定；C正表示該格目前推高loss，C負表示壓低。這是條件影響，不可直接相加重建全模型loss；完整局部修正另測並保存非相加殘差。
共43格，原資料與既有WikiText-2 validation各固定512段，分別26794／27837計分位置。先用目前候選的實際Hermite導數與同位置gradient×輸出差計算、封存預測，再量逐格影響。逐格結果只代表這兩份512段；不是全2185／1841段逐格結果。另一批validation已用於先前研究，不稱整個研究首次接觸的新資料。
主方向門檻1e-7：兩批各34符合、0明確反向、1實測太小、8預測保留；其中33格在兩批都有明確訊號且符合，不可說43格全準。保守1e-6：原資料14符合／29預測保留，validation13符合／1實測太小／29預測保留。門檻為操作判讀，不是嚴格數值誤差上界。
主要實測影響：Z12推高[0.3585337204,1)、[-4,-3)，壓低[-3,-2)；X06推高[-4,-2)、[-0.985459626721,0)、[0,1.014540373279)，壓低[-2,-0.985459626721)、[1.014540373279,2)；Y08主要推高[-0.403905728865,0)，壓低[-2.5,-2)、[-1.75,-1.5)、[-1.5,-1.25)。兩批主要方向相同但大小不同，例如Y08特殊格C從5.391895e-6變成1.698774e-6，因此方向穩定不保證抵消後仍近零。
先準備44個合法單點移動（移動相鄰較短格寬的1/8，只將被移動點取到1/65536，其他點不變），每個起點依預測Δloss選最負／最正兩個，共6個全新配置。AD01／02參考Z12，將0.3585337204移到0.37347412109375／0.343597412109375；AD03／04參考X06，將-0.985459626721移到-0.862274169921875／-1.108642578125；AD05／06參考Y08，將-0.403905728865移到-0.3918914794921875／-0.415924072265625。各自保留原parent節點，區域格數不變。
六組全部完成2185段標準推論、audit、同512段float64計分及另一批1841段完整驗證；不看結果回調節點。1e-7下各資料集合6方向符合、0反向；1e-6下4符合，AD05／06預測微小而保留。原資料相對erf PPL依序-0.00020487400256286037%、+0.00024066150579038492%、-0.10544810264141447%、+0.09092609285488162%、-0.00010176568903119687%、+0.00007740917147280868%；全部比原Z12／X06／Y08更遠離零。本輪測方向，不宣稱找到更佳PPL配置。
預測式s=sum(g*(新近似輸出-目前近似輸出))/計分位置數；未知case可先量D=L(current)-L(erf)，再按abs(expm1(D+s))篩選（近零可近似abs(D+s)），並檢查分組穩定性與固定後驗證。本輪選的是min/max s，尚未驗證此對齊排序在未知model有效。AD02 validation相對PPL=-0.000006495764959257855%雖勝U4，只是本輪結果，不可事後改稱跑前對齊策略成功。
數值控制：最初batch8在短段落控制分數漂移，全部封存於rejected_batch_interventions且拒用。正式介入全部batch1／原4threads，3072份accepted raw控制float32 loss與top1逐段精確重現；gradient和逐格診斷採float32 logits上的float64 loss，正式PPL仍用既有float32計分。measurement_amendment、所有跑前指紋及失敗資料保留。獨立subagents核對原始資料、端點、係數、方向與全量PPL通過。
雙圖新增T組6張，各118張、21組；前112張保留，正式雙圖仍只呈現原2185段及同一erf baseline。新資料診斷另存output/pdf/gelu_interval_loss_direction_2026-10-27.pdf兩頁；REPORT.md／interval_direction.csv／direction_results.json含全部43格、預測、實測及限制。雙圖幾何、標色、同步與12張新圖目視檢查通過；同步正式PDF、來源與ZIP，previous_overview保留前版。


2026-10-30 U1 純三次 Remez 誤差補償：RC01。
使用 Pachón & Trefethen (2009) 的 Remez 交換與 barycentric 等高誤差公式，對原 U1 每格 residual=f-H 求三次補償 C，合併 H+C 仍為純三次。完整 [-64,64] 固定 interval=1、128 格，格點完全不動；沒有用模型 PPL 調係數。110 位擬合、140 位重核；由 GELU 四階導數零點逐階隔離所有誤差極值，以五點正負交替及上下界差核對。這是高精度數值最優性檢查，不是區間算術的嚴格機器證明。
資料 output/gelu-u1-remez-cubic-2026-10-30；計畫、係數指紋、每格 H/C/H+C、全部 128 格誤差保留。使用者最新要求只看 [-2,4]：報告、獨立比較圖及兩份總覽的 RC01 面板只顯示此六格；既有 118 張面板維持原設定。這是顯示範圍，不是只修改此區域；模型分數對應完整 128 格補償。
[-2,4] 最大絕對誤差 0.0021067314789743095 → 0.0002679819089043707，降低87.2797311105428%，約7.861469倍；均勻平均絕對誤差0.0007540194005652101 → 0.00011500417746855615，降低84.74784900993933%，約6.556452倍。128格的理想實數最大誤差全部下降。端點數值與斜率允許改變；最大接縫跳動約0.0005306414150426205，在x=±1，不宣稱連續。僅測浮點，未測定點量化或zkp成本。
RC01完整2185段、113711計分位置、12層替換通過；PPL=72.34449025636769，相對同一erf baseline=+0.001101811643611228%，top-1=2183/2185。U1原為-0.039836161043194096%、2158/2185。全量loss重算、格點與相鄰浮點數的高精度核對、七個獨立模型公式抽查通過。未作獨立資料泛化驗證。
首次模型試跑的負整數邊界選格與U1規則不同，封存至RC01/superseded_abs_boundary_selection後改為原U1的x座標右側格重跑；係數與誤差積分未改，不隱藏初次已知分數。candidate_freeze保留原先指紋，execution_freeze記錄修正後運算，display_scope_amendment記錄使用者縮小顯示範圍。
新腳本 run_u1_remez.py、remez_cubic.py、remez_native.cpp、finish_u1_remez.py；舊端點Hermite檢查未用於冒充新方法。plot_signed_grouped.py依近似種類與係數區分相同格點，支援有指紋核對的既有積分重用。plot_grouped.py支援明確標示的同格點係數補償；雙圖及幾何核對支援逐面板顯示範圍。RC01變號標籤採交錯上下直排，保留所有位置與金色標記。
雙圖新增U組RC01，各119張、22組；前118張的幾何、數據、表格、標色保持。新增兩圖及獨立比較PDF已目視檢查，雙圖幾何與同步核對通過；原PDF及ZIP封存previous_overview。正式新比較圖 output/pdf/gelu_u1_remez_cubic_2026-10-30.pdf。
重現：.venv/bin/python scripts/gelu_refine/run_u1_remez.py build output/NEW_REMEZ；接著同程式 infer、audit；finish_u1_remez.py report 產生指定範圍報告，stage 產生待發佈雙圖。


2026-10-30 U1 固定 [-2,4] 六格：1～4個共用形狀與八次Remez（SS01–SS04、RM08）。
資料 output/gelu-u1-shared-shapes-2026-10-30。五組均直接使用原U1，完整128格節點不變，只改[-2,4]六格，範圍外資料及運算完全維持U1；另以原hermite.dylib在50,129點比對，外側逐位相同。不同於RC01，本輪不是全128格補償。
共用形狀沿用方法②：每格H+t²(1−t)²ΣαP4，總次數8；六條誤差曲線各1001點做SVD，再擬合共用四次P4，四組截取相同擬合的前1/2/3/4個形狀。理想算術保留端點值與斜率；SVD最優性只對原抽樣矩陣平方誤差成立，不宣稱連續最大誤差全域最優。RM08逐格求無端點限制的八次Remez，十個交替誤差點、相對上下界差<1e-35；最大接縫跳動1.5279645902450135e-9。110位分析、140位重核，全部極值根隔離、分段積分與獨立積分通過；非區間算術機器證明。
原U1最大絕對誤差0.0021067314789743096；SS01/02/03/04/RM08依序0.00018712612940886947、3.6287151161850944e-6、4.86836987807859e-7、7.710551567368112e-9、2.553584745563741e-9，縮小11.2584、580.572、4327.386、273227.079、825009.424倍。均勻平均絕對誤差依序4.378422726399489e-5、9.01728402604889e-7、9.704546212886163e-8、2.1962967600869813e-9、9.270017319994326e-10。
兩種成本不可混算：沿用端點格式U1/SS01/SS02/SS03/SS04/RM08需26/37/48/59/70/61個數值，乘法11/18/23/28/33/8，加減6/11/16/21/26/8。預存每格四係數格式需31/42/53/64/75/61個數值，乘法3/12/17/22/27/8，加減3/9/14/19/24/8。皆含7個邊界、不做對稱壓縮；常數乘法也計數，省略共同選格、座標與線性項、lookup/range checks/定點縮放。這是程式核對的標量運算安排，不是zkp約束或時間實測。lookup_tables/提供最小表並核對數值個數；完整實驗npz另含原始資料，不能用其檔案大小代替表成本。
五組均完成GPT-2原2185段、113711計分位置、12層替換與audit；相對同一erf PPL依序-0.004653507208163266%、-0.0008038333190074631%、-0.0008625808649243005%、-0.0008714244860263953%、-0.000868524766362011%；top-1依序2184/2185、2184/2185、2185/2185、2185/2185、2185/2185。曲線誤差排序不等於模型PPL排序；未用模型分數調係數，未新增獨立資料驗證。
每組6385點以100位公式核對實際運算，另240007點密集網格驗證float32輸出；SS04與RM08的抽樣最大差同為2.384185791015625e-7，不能把理想曲線精度當成float32或定點最終精度。未量化、未建立有限體電路，不宣稱實際zkp加速。
新程式run_shared_shapes.py、polynomial_gelu.py、shared_shapes_native.cpp、finish_shared_shapes.py。跑前計畫、training.npz、係數指紋、原始模型分數、極值/積分、成本計數及兩種最小數值表均保留。獨立比較圖output/pdf/gelu_u1_shared_shapes_2026-10-30.pdf。
雙圖新增V組5張，各124張、23組，前119張保持；兩份幾何/標色/同步、十張新增面板及獨立比較PDF目視檢查通過。PDF、來源與ZIP同步；previous_overview封存前版。
重現：run_shared_shapes.py依序build、infer、audit；finish_shared_shapes.py依序report、stage；每次以新輸出目錄開始。


2026-11-02 GPT-2 GELU proving time / memory size：
資料 output/gelu-hermite-remez-proof-benchmark-2026-11-02；只量[-4,2]內16,384個共同真實輸入，不是整個GPT-2。
六組H1/HR3、H05/HR4、H025/HR5均完成1暖機+3正式proof，全部驗證通過；主表為三次時間中位數及證明期間最高抽樣RSS。
使用者已將proof size更正成memory size；原始計畫與metric_amendment均保留。
重現使用全新目錄：先cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml，再依序prepare_proof_benchmark.py、run_proof_benchmark.py、report_proof_benchmark.py。詳見scripts/gelu_proof_bench/README.md。
只有局部證明成本，沒有新模型PPL，不新增或替換正式雙總覽；所有原始數據與既有變更保留。


2026-11-02 單格[-4,2]、interval=6曲線比較：
.venv/bin/python scripts/gelu_refine/single_cell_remez_comparison.py output/NEW_SINGLE_CELL --left -4 --right 2 --workers 4
原Hermite與三至十次Remez共九組；最大誤差及整格平均絕對誤差均驗證。既有資料output/gelu-single-cell-minus4-plus2-remez-2026-11-02，RESULTS.md、results.json、coefficients.json、checks/保存全部結果。格寬縮放已處理，沒有模型推論或正式總覽變更。


2026-11-02 等寬多格Hermite/Remez最大與平均誤差比較：
.venv/bin/python scripts/gelu_refine/uniform_cell_remez_comparison.py output/NEW_UNIFORM_COMPARISON --left -4 --right 2 --interval 3
既有資料output/gelu-two-cell-minus4-plus2-remez-2026-11-02；兩格獨立擬合，同次數列彙整整個[-4,2]最大與平均誤差；原始逐格資料保存在cell_00、cell_01。


2026-11-02 interval=2三格比較：
.venv/bin/python scripts/gelu_refine/uniform_cell_remez_comparison.py output/NEW_THREE_CELL --left -4 --right 2 --interval 2
既有資料output/gelu-three-cell-minus4-plus2-remez-2026-11-02，九種配置27個逐格檢查全部通過。理想Hermite複核以高精度重建並使用精確端點條件，避免保存係數微小捨入造成假的端點小段；補償多項式仍保留實際端點值。回歸檢查：.venv/bin/python scripts/gelu_refine/test_single_cell_remez_comparison.py。修正與初次資料詳見endpoint_precision_repair.json及同名-initial-check目錄。


2026-11-02 合併interval=1/2/3/6誤差表：
.venv/bin/python scripts/gelu_refine/collect_interval_comparison.py output/NEW_INTERVAL_COMPARISON
既有資料output/gelu-interval-comparison-minus4-plus2-2026-11-02，全部範圍[-4,2]；interval1以GELU鏡像公式映射並重新驗證54個逐格結果，其他三組核對來源指紋。RESULTS.md同一張表依interval分組共36列。


2026-11-02 單一interval=6擴充：H6與H6R3–H6R10，共9組。
資料output/gelu-hermite-remez-single-cell-proof-2026-11-02-v2，原失敗準備目錄保留；整格重新擬合，不拼接六格。新36份proof全部通過，原表合併成15組，舊6組數字/原始proof不改。
重現：prepare_single_cell_proof.py NEW_OUTPUT，再run_proof_benchmark.py NEW_OUTPUT、report_single_cell_proof.py NEW_OUTPUT。Rust先依scripts/gelu_proof_bench/README.md編譯。
九、十次包含額外模2^48整數檢查以維持相同精度與取整；主表需保留此成本說明。原六組報告封存previous_six_case_report，合併主表仍是原proof-benchmark目錄的RESULTS.md。
不新增模型PPL或改動正式雙圖。


2026-11-02 interval=3/2證明成本：各9種，共新增18種。
重現：prepare_multicell_proof.py NEW_OUTPUT，再run_proof_benchmark.py NEW_OUTPUT、report_multicell_proof.py NEW_OUTPUT；Rust先依scripts/gelu_proof_bench/README.md編譯。
正式資料output/gelu-hermite-remez-width3-width2-proof-2026-11-02；72份新proof全通過，合併主表33列，前15列原值封存且不變。使用同一批16,384個輸入及既有逐格曲線係數，45組轉換檢查通過。九/十次包含模2^48額外檢查成本。
本輪系統負載曾偏高，保留全部時間範圍；memory為抽樣值，最大實際抽樣間隔799.4ms，可能漏峰。限制與原始紀錄見RESULTS.md，不由小差異斷言穩定優勢。不新增模型PPL或改動正式雙圖。


2026-11-03 非均勻 Phi-Hermite 1–9 格精度搜尋：
新目錄依序執行 search_phi_hermite_nonuniform.py OUTPUT、audit_phi_hermite_nonuniform.py OUTPUT、report_phi_hermite_nonuniform.py OUTPUT（使用 .venv/bin/python）。
資料 output/gelu-phi-hermite-nonuniform-search-2026-11-03。9格mean abs=3.4210430033628948e-5，比直接H12低25.04%；本輪8格候選未達，非全域最少證明。完整nodes/N09.json，端點/斜率保持標準Hermite，節點2^-24，係數2^40；先凍結節點再高精度及全16384定點輸入核對，全部通過。失敗搜尋與積分修正前資料保留。只有精度，沒有新proof、memory或PPL；不更新正式模型雙圖。


2026-11-04 共享加權非均勻Hermite同容量比較：
資料 output/gelu-weighted-hermite-table-2026-11-04；SUMMARY.md整合兩階段，最終候選W10C在stage2_max_guard/tables。固定公開B、標準三次Hermite、同400-byte儲存上限（原版有效400、新表有效372+28padding），兩者每個x都只求值一次。只比較原模型B實數乘積誤差，未新增B/乘積量化，未量ZKP成本。
新目錄依序執行（以下腳本均位於scripts/gelu_refine，使用.venv/bin/python）：
1. weighted_hermite_table.py NEW_OUTPUT
2. audit_weighted_hermite_table.py NEW_OUTPUT
3. audit_weighted_hermite_data.py NEW_OUTPUT
4. weighted_hermite_max_guard.py NEW_OUTPUT/stage2_max_guard --stage1 NEW_OUTPUT
5. audit_weighted_hermite_max_guard.py NEW_OUTPUT/stage2_max_guard
6. audit_weighted_hermite_stage2_data.py NEW_OUTPUT/stage2_max_guard
7. plot_weighted_hermite_comparison.py NEW_OUTPUT/stage2_max_guard
輸出與review目錄都必須未存在，不覆寫歷史。第一階段W10平均好但max差；第二階段W10C在另四段驗證平均減41.4800%、最大減26.2454%。嚴格training 95%安全餘量以極小差距未過，guard_passed=false保留；依事前fallback選候選，新資料後不調參。報告保留全部搜尋、freeze、獨立審查及限制。不跑proof/PPL，不更新正式模型雙圖。

2026-11-04 每次GELU輸出均勻隨機誤差：
  .venv/bin/python scripts/gelu_refine/random_output_error.py output/NEW_RANDOM_OUTPUT_ERROR --workers 4
完整2185段，epsilon=0.1/0.01/0.001各一次，全部x、12層逐scalar獨立Uniform[-epsilon,+epsilon]。三組共用標準化亂數序列；epsilon是最大幅度，平均絕對值期望epsilon/2。精確erf全量重跑、逐段相同，所有分數與雜訊抽查保存。
  .venv/bin/python scripts/gelu_refine/finish_random_output_error.py output/NEW_RANDOM_OUTPUT_ERROR
建立同步雙圖，舊126圖保持；新圖顯示隨機分布期望，正負期望0不是無誤差或固定零點。核對幾何/同步，目視檢查新增圖後寫visual_validation.json，再用publish_search_overview.py同步。每組一次，不宣稱所有亂數的保證。

2026-11-04 固定正負GELU輸出偏移：
  .venv/bin/python scripts/gelu_refine/fixed_output_error.py output/NEW_FIXED_OUTPUT_ERROR --workers 4
  .venv/bin/python scripts/gelu_refine/audit_fixed_output_error.py output/NEW_FIXED_OUTPUT_ERROR
  .venv/bin/python scripts/gelu_refine/finish_fixed_output_error.py output/NEW_FIXED_OUTPUT_ERROR
六組delta=+0.1/-0.1/+0.01/-0.01/+0.001/-0.001，全部x、全部12層、完整2185段。每組始終加入同方向同數值；不是隨機±epsilon。新目錄避免覆寫先前中止與隨機實驗。雙圖顯示取整前理想偏移，signed error=-delta；完成幾何/同步/目視檢查後再publish_search_overview.py。


2026-11-04 逐邊權重 abs(B)<1 線性、>=1 Hermite：
結果 output/gelu-edge-weight-interpolation-2026-11-04/RESULTS.md。完整[-64,64]，兩者interval=0.5；同一GELU可能兩種近似都需要，proof成本包含此重複工作。模型品質和局部proof成本分開，不含矩陣證明。
重現（NEW_OUTPUT須不存在，以下Python使用.venv/bin/python）：
1. edge_weight_interpolation.py prepare NEW_OUTPUT。
2. 依序evaluate NEW_OUTPUT --case exact_erf/all_hermite/all_hermite_split_control/edge_mixed（每次一個case）。
3. cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin edge_weight_bench。
4. edge_weight_proof.py prepare NEW_OUTPUT，接著check NEW_OUTPUT。
5. audit_edge_weight_interpolation.py NEW_OUTPUT，check_edge_weight_model_replay.py NEW_OUTPUT，report_edge_weight_interpolation.py model_audit NEW_OUTPUT。
6. 確認模型工作停止，再edge_weight_proof.py run NEW_OUTPUT；六輪AB/BA循序，勿與其他實驗主動並行。
7. report_edge_weight_interpolation.py report NEW_OUTPUT。
上述Python腳本皆在scripts/gelu_refine。run核對凍結來源、binary、case、preflight及獨立公式audit的指紋；保留完整原始資料，不可只複製passed旗標。proof中同一座標兩種近似的輸入必須一致，外部manifest核對逐權重分組；不能宣稱整個模型或門檻規則已在電路內證明。


2026-11-04 門檻0.1重測：
output/gelu-edge-weight-threshold01-2026-11-04/RESULTS.md。逐邊abs(B)<0.1線性，其餘Hermite，interval0.5；每個座標均需兩種近似。本輪兩份專用proof實作沒有省掉Hermite，成本時間/記憶體皆增加。
重現沿用前節步驟，但腳本使用edge_weight_t01_interpolation.py、edge_weight_t01_proof.py、audit_edge_weight_t01_interpolation.py、check_edge_weight_t01_model_replay.py、report_edge_weight_t01_interpolation.py，Rust編譯--bin edge_weight_t01_bench。prepare至全新目錄，四組完整模型評分與audit/replay完成後才啟動六輪proof run。
最終report另需previous_threshold1_reference.json，從門檻1保存結果建立來源路徑/指紋/PPL/top1的歷史品質對照（格式見本輪檔案）；不使用舊輪時間作本輪成本比較。舊門檻1程式及資料保持不變。
