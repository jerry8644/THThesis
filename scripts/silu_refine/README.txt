Llama 3.2-1B / SiLU 五組完整範圍等距實驗

只做 interval = 2、1、0.5、0.25、0.125。
B0 = interval 2；U1–U4 各自从 B0 獨立細分完整 [-64,64]，不累積。
基準是相同模型的 torch.nn.SiLU（x sigmoid(x)），不是 GPT-2 或 erf GELU。
所有 16 層的 mlp.act_fn 替換成未量化三次端點 Hermite，保留其餘模型操作。
模型載入 float32；近似表與運算 float64，再輸出 float32。係數以90位十進位精度生成。
出界 [-64,64] 或非有限輸入直接報錯，不截斷，也不偷偷改用精確函數。

沿用 GPT-2 實驗的 WikiText-2 raw test 文字、去空行及標題方式：2,185 段，各段最多64 tokens。
使用 Llama 自己的 tokenizer，保留預設 BOS；實際計分位置由 token_ids.json 計數，不能沿用 GPT-2 的113711。
PPL：每段 next-token 平均 NLL 依計分位置加權，再取 exp。
top-1：每段最後位置 argmax 與同次精確 SiLU 比較，一段一筆。
PPL 相對變化 = 100 * (近似 PPL / 精確 SiLU PPL - 1)。
B0表格起點為精確SiLU；U1–U4表格起點為B0，但指標基準始終為精確SiLU。

圖示範圍 [-8,8]。平均絕對 error 與正負 error 雙圖共享全部模型數據、分組、順序、表格與標色。
正負 error = SiLU(x) - endpoint_Hermite(x)。每個同號子區間按實際寬度畫柱。
沿用白底、窄白縫、所有邊界短刻度、密集數字約33個、藍橘柱與金色變號標記。
紅字只標 top-1 較高與 PPL 相對變化絕對值較小的一方；相同顯示值不標紅；原始PPL不標紅。
保留各圖實際縱軸尺度，不加入「縱軸獨立放大」文字，不新增組別說明或頁尾。

數值驗證：
1. 所有格點、格點左右浮點鄰點與隨機輸入，以獨立90位端點公式核對，至多1 float32 ULP。
2. 誤差積分用60及90位精度，各以解析原始函數與獨立Gauss-Legendre積分核對，相對誤差 <1e-35。
3. 四階導數零點先固定範圍二分，再用Rolle定理逐階隔離誤差零點。
   令 t=tanh(x/2)，四階導數零點滿足
   (3t²-1)+t*atanh(t)*(2-3t²)=0。
   正半軸在 (0,1/sqrt(3)) 及 (sqrt(2/3),1) 各恰一根：
   atanh(t) 嚴格遞增，另一側有理函數嚴格遞減；中間兩項同為正。
   有理函數導數分子為 -9t^4+3t²-2，始終負。
   對稱得到四個零點；正根約1.03195824178、4.42923510056。
4. 正負子段另用直接端點公式積分，絕對面積相加必須重建平均絕對誤差。
5. 由每段原始結果重算PPL及top-1，檢查全部16層呼叫數、輸入數及範圍。
6. audit_overview_geometry.py 核對實際SVG，check_overview_alignment.py 核對雙圖與PDF表格。

執行（輸出目錄須不存在；模型完整條件可使用 --resume 恢復）：
.venv/bin/python scripts/silu_refine/run.py --output output/silu-llama32-1b-uniform-2026-10-13
.venv/bin/python scripts/silu_refine/run_intervals.py --output output/silu-llama32-1b-intervals-2026-10-13
.venv/bin/python scripts/silu_refine/prepare_overview.py --experiments output/silu-llama32-1b-uniform-2026-10-13 --intervals output/silu-llama32-1b-intervals-2026-10-13 --output output/silu-llama32-1b-overview-input-2026-10-13
.venv/bin/python scripts/silu_refine/plot_grouped.py --source output/silu-llama32-1b-overview-input-2026-10-13 --layout output/silu-llama32-1b-overview-input-2026-10-13/grouped_layout.json --output output/silu-llama32-1b-overview-absolute-2026-10-13
.venv/bin/python scripts/silu_refine/plot_signed_grouped.py --source output/silu-llama32-1b-overview-absolute-2026-10-13 --base-pdf output/silu-llama32-1b-overview-absolute-2026-10-13/overview.pdf --integration-source scripts/silu_refine/run_intervals.py --output output/silu-llama32-1b-overview-signed-2026-10-13

原始 GPT-2 GELU 的資料與正式雙圖不變。SiLU 另存新檔名。

完成模型與積分後，可一次製圖並核對：
.venv/bin/python scripts/silu_refine/finish.py --date 2026-10-13
另行數學核對：
.venv/bin/python scripts/silu_refine/audit_math.py --intervals output/silu-llama32-1b-intervals-2026-10-13

run.py 共用 scripts/gelu_refine/run.py 的通用係數與獨立端點核對函式；傳入的是本目錄的 SiLU 函數與導數，不讀取 GELU 實驗結果。

2026-10-14：使用者要求每組一分鐘內，可縮小 dataset，且此次只回報數據、不改圖。
快速模式固定抽256段，seed=20261014，保存完整 source_indices；每組用同一批資料。
精確SiLU及U2分數由已驗證完整推論中的相同256段重新加權計算，不與2,185段分數混比。
兩組均從U2独立出發：[-0.5,0.5] interval=.25；[-1,1] interval=.25；外側仍.5。
.venv/bin/python scripts/silu_refine/run_u2_quick.py --samples 256 --seed 20261014 --output output/NEW_QUICK
保留全精度 float32 模型、float64 近似運算，未降低精度或量化。
performance/native_fast.cpp 依等距區段直接定位格子並用4個工作執行緒計算，保留原運算順序；超過200萬點與舊版逐位相同，12段模型分數亦相同。
速度與一致性證據：output/silu-speed-diagnosis-2026-10-14。
本次快速結果：output/silu-llama32-1b-u2-quick256-2026-10-14。
先前全量兩組已停止；部分資料保留於 output/silu-llama32-1b-u2-central-2026-10-13，不能把其中未完成結果當正式分數。
