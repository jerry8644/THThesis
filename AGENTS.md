# GELU 實驗固定要求

使用繁體中文，簡單說明。每次回覆以「已做／是否成功／你的下一步」結束。

## 雙圖同步（使用者於 2026-10-06 指定）

往後新增 GELU 實驗或調整實驗的排列、對照表、標色時，必須同步更新：

- `/Users/jerry/Desktop/THThesis/output/pdf/gelu_overview_parent_comparison_2026-10-06.pdf`：平均絕對 error 圖。
- `/Users/jerry/Desktop/THThesis/output/pdf/gelu_overview_signed_parent_comparison_2026-10-06.pdf`：正負 error 與變號位置圖。

兩份圖共用同一份已驗證實驗數據與分組設定。實驗 ID、順序、組別、起點、區間設定、top-1 match、PPL、PPL 相對變化及對照表標色必須一致。error 柱的定義、正負方向、變號標記與相應縱軸可以不同。

所有模型指標比較 erf GELU baseline。top-1 match 較高者標紅；PPL 相對變化絕對值較小者標紅；相同顯示數值不標紅；PPL 原始數值不標紅。保留起點／結果對照表，不恢復已刪除的組別小段說明或頁尾說明，不重複呈現相同設定。

先用 `scripts/gelu_refine/plot_grouped.py` 產生絕對 error 版，再用 `scripts/gelu_refine/plot_signed_grouped.py` 從同一版產生正負 error 版。交付前執行 `scripts/gelu_refine/check_overview_alignment.py` 並檢查兩份 PDF 的版面；只更新其中一份不算完成。

完整流程參見 `scripts/gelu_refine/README.txt`。保留原始實驗數據與既有工作，不重設或清理無關變更。

圖表 section 樣式（使用者已核准）：所有圖白底，原始 section 柱組之間留細白縫，下方只保留短刻度與單排邊界數字；不加 section 底色、垂直線、括號、格條或頂部範圍標籤。每側白縫上限 0.6 pt，微小 signed 子段兩側共用自適應間距，至少保留70%畫寬；同一 section 內正負切分保持相連，變號座標與柱高不變。正負 error 保留藍／橘柱與金色變號標記，圖例置於圖下方。

使用者已刪除「縱軸獨立放大」圖內文字；保留實際尺度設定，後續製圖不恢復該文字。

最新總覽含 U1–U4：全部從 B0 獨立出發，完整 [-64,64] interval 分別為 1、0.5、0.25、0.125，集中於 G 組。2026-10-12 新增 P3：從 B0 將 [0,2] interval=2 改為 1，放在 F 組 I1 後面。接著新增 P1、P2：各自從 B1 獨立出發，分別把 [1,2]、[0,1] 改成 interval=0.5，集中於新 H 組；P2 不接續 P1。兩份各22張、9組。P1、P2 原始資料：output/gelu-p1-positive-outer-2026-10-12、output/gelu-p2-positive-inner-2026-10-12；原始預測與驗證：output/gelu-p1-p2-validation-2026-10-12。P3 原始資料：output/gelu-p3-positive-central-2026-10-12。U1 原始資料：output/gelu-b0-all-interval1-2026-10-06；U2–U4：output/gelu-b0-uniform-fine-2026-10-06。後續擴充以固定總覽資料目錄和其中 grouped_layout.json 為起點；scripts/gelu_refine/grouped_layout_deduplicated.json 已同步。

密集 section 保留每一個邊界的短刻度，邊界數字可等距減少至約33個，避免重疊。製圖後使用 scripts/gelu_refine/audit_overview_geometry.py 核對實際柱高、寬度、刻度、表格與標色，再執行雙圖同步核對。

2026-10-13 全量重新驗證 B0→B1：全部 B0 梯度重新計算、先封存相加法與一階預測，再重新跑 B1。資料：output/gelu-b0-b1-fresh-validation-2026-10-13、output/gelu-b0-b1-fresh-rerun-2026-10-13。逐段結果完全重現原 B1；雙圖仍各22張、9組，不新增相同設定的重複圖。保留 P1、P2、P3 原預測；B1 已有結果，此次不可標為未知組別盲測。

2026-10-13 新增 U5：從 B0 獨立出發，完整 [-64,64] interval=0.0625，共2048格，放在 G 組 U4 後面；最新雙圖各23張、9組。原始資料 output/gelu-b0-uniform-u5-2026-10-13；跑前預測與驗證 output/gelu-u5-validation-2026-10-13。跑前預測 abs(U4相對PPL)/16=0.0000016198365156150363%；實測絕對值0.0000055726261161126445%，U4→U5只縮小4.65084倍，不支持固定16倍規律。原預測已保存檔案指紋，不得以實测回寫；差異原因尚未診斷。

## Llama 3.2-1B / SiLU（2026-10-13）

使用者指定另做 SiLU 版本，只含完整 [-64,64] interval=2、1、0.5、0.25、0.125；圖示 [-8,8]。B0=2；U1–U4 各自從 B0 獨立出發。保留 GPT-2 GELU 原始雙圖與數據。
SiLU 的所有模型指標比較同次精確 SiLU baseline，不使用 erf GELU 或 GPT-2 分數。沿用2,185段 WikiText-2、最多64 tokens、未量化、模型float32與近似運算float64；改用Llama自身tokenizer（預設BOS），本次114,844個計分位置，全部16層替換。
新程式 scripts/silu_refine/README.txt；原始推論 output/silu-llama32-1b-uniform-2026-10-13；積分 output/silu-llama32-1b-intervals-2026-10-13。
共同圖表資料 output/silu-llama32-1b-overview-input-2026-10-13；雙圖資料 output/silu-llama32-1b-overview-absolute-2026-10-13、output/silu-llama32-1b-overview-signed-2026-10-13，各5張、2組。
正式PDF：output/pdf/silu_llama32_1b_overview_parent_comparison_2026-10-13.pdf、output/pdf/silu_llama32_1b_overview_signed_parent_comparison_2026-10-13.pdf。
SiLU 後續更新也要雙圖同步，沿用相同白縫、刻度、表格與標色規則；使用 scripts/silu_refine/audit_overview_geometry.py 及 check_overview_alignment.py，勿誤覆寫GELU檔名。
本次精確SiLU PPL=26.20910584951521；五組PPL相對變化依序 +0.23444869322397643%、+0.05381129793013972%、+0.005464912977393155%、+0.00031524462804632947%、+0.00002277914525894431%；top-1 match依序2160/2185、2181/2185、2185/2185、2185/2185、2185/2185。
