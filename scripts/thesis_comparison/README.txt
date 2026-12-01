固定倍率 GELU／exp 比較（2026-11-12）

獨立實驗程式，不覆寫原 YCRepo 程式、既有模型數據或模型總覽。
完整結果：output/thesis-two-scenarios-2026-11-12/RESULTS.md

固定倍率：input/output=2048，normalized cubic coefficients=262144。
來源：YC canonical hermite_erf_budget512_full_layer/config.windows.json。
兩方法都用共同四係數編碼；不是原 YC endpoint/slope 編碼的逐位重現。
GELU 完整 [-64,64]、中央 [-4,4]；exp 完整由模型實測，中央 [-8,0]。
主要指標包含輸入取整、係數取整、端點值直接回傳及輸出向下取整。
exp 全部方法需要非負檢查；若不合格，只上移常數項，保存修正量。

從專案根目錄，選全新的輸出目錄 output/NEW_COMPARISON；依序執行：

.venv/bin/python scripts/thesis_comparison/capture_ranges.py output/NEW_COMPARISON/ranges
.venv/bin/python scripts/thesis_comparison/compare.py output/NEW_COMPARISON --kind gelu
.venv/bin/python scripts/thesis_comparison/compare.py output/NEW_COMPARISON --kind exp --exp-central -8
.venv/bin/python scripts/thesis_comparison/extend_hermite_tails.py output/NEW_COMPARISON
.venv/bin/python scripts/thesis_comparison/extend_wide.py output/NEW_COMPARISON

cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin joint_function_check

各自依序執行三次，分別不加旗標、加 --hermite-tails、加 --wide：
.venv/bin/python scripts/thesis_comparison/audit.py output/NEW_COMPARISON
.venv/bin/python scripts/thesis_comparison/audit_fits.py output/NEW_COMPARISON
.venv/bin/python scripts/thesis_comparison/prove.py output/NEW_COMPARISON

最後：
.venv/bin/python scripts/thesis_comparison/report.py output/NEW_COMPARISON

prove.py 會在另一程序執行真正的獨立驗證。每個設定各一份 proof，
包含 192 個 GELU 與 192 個 exp 公開整數輸入。全部設定共用同一批輸入。
電路不含原始分數來源、遮罩、找最大值、相減、softmax 除法或 GPT-2。
每個格子的全部邊界及相鄰刻度另用 MockProver 檢查。

範圍檢查以 byte 拆解與補數約束 0 <= offset <= width；共用 256 列 byte 表，
不要求範圍表與係數表一樣大。端點另支線；內部 1 <= offset <= width-1。
固定表綁定函數種類、左右端點、四係數與端點回傳值，公開輸入輸出均綁定。
16 種設定共 32 個函數配置；每種方法都沒有重新搜尋邊界或以結果調參。

如果要完全重現原 YC 數值，必須另外保留原 endpoint/slope 表與各自量化，
不能把本輪共同四係數控制版稱為原始編碼的 bitwise 重現。

使用者追加的 proving time 配對規則：
每種函數的 input 數量 = min(均勻 Hermite 表列數, 候選表列數)。
同一區塊的所有方法使用完全相同的 GELU／exp 輸入。
兩方法用 AB/BA 六輪；三方法用全部六種排列。每方法每輪新程序，
一次暖機、一次正式；主值為六次正式時間的中位數。

cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin joint_table_bench
.venv/bin/python scripts/thesis_comparison/benchmark.py output/NEW_COMPARISON
.venv/bin/python scripts/thesis_comparison/final_table.py output/NEW_COMPARISON

benchmark.py 的 proving_time 目錄必須未存在，不覆寫已量測資料。
計時包含 create_proof 到 transcript.finalize，不含 setup、keygen、
準備輸入、驗證及寫檔。228 份 proof 另外以只讀公開資料與金鑰的程序核對。
共用 256 列範圍表保留；不可假設係數列數減少就必然等比例縮小電路。
FINAL_RESULTS.md 為聊天中同一張分區總表；final_results.json 保留全部精度。

2026-11-12 使用者改為「範圍檢查表不得大於 Hermite 表」：
舊結果及舊電路保留；新版 joint_capped_table_bench 使用較小 radix 拆解。
同區塊所有方法共用 radix，從每個 digit 的 1/2/4/8 bits 中取符合限制的最大值。
因此共用範圍表為 2/4/16/256 列，且不超過該區塊任一 GELU 或 exp 表。
1/2/4/8 都整除原 32/48/96-bit 容量，沒有放寬整數界限。
原始 case 檔逐位複製，量化、係數、輸入數量及內容完全不變。
每組額外檢查全部邊界與相鄰刻度、16種 witness 竄改，再做獨立 proof 驗證。
電路列數明列為 2^k，沿用原 max(表列數,輸入數,範圍表列數)+64 的 sizing。
64 是保守保留量，沒有宣稱已縮至最小可行容量。

cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin joint_capped_table_bench
.venv/bin/python scripts/thesis_comparison/benchmark_capped.py output/thesis-two-scenarios-2026-11-12 output/NEW_CAPPED_RANGE
.venv/bin/python scripts/thesis_comparison/report_capped.py output/NEW_CAPPED_RANGE

新版輸出目錄必須不存在；不覆寫歷史 timing。報告含範圍表、電路列數、
原始 MAE 與新計時，全部是同一張分區 Markdown 表，不產生 Excel。

2026-11-12 改用全量實際輸入，以及修正 exp 合併頭區：
原完整範圍「均勻積分平均」不代表資料分布加權誤差，舊數據保留。
本輪重播原2185段、12層精確erf模型；所有候選共用同一批原始輸入。
逐scalar計算 abs(近似整數輸出/2048 - 原始輸入的精確函數值)，
全部值相加除以總數；最大值也只在這批實際輸入上取，不是全域最壞值。
沒有抽樣、沒有直方圖近似，也沒有將候選輸出回饋到模型後續層。
所有原始loss與top1必須逐段重現，輸入計數/範圍必須等於先前完整收集。
原始輸入分塊指紋、逐段誤差和、最大值見empirical/；不另存數十GB輸入。
程式同次保留修正前8個exp頭區對照，不刪除差結果。

修正：exp(-8)<1/2048；合併左頭區的四個係數設為0，
左端輸出0、-8共同端點輸出1（整數刻度）維持原規則。
頭區仍占一列表格，中央所有係數/端點、GELU、量化、輸入數量完全不變。
合併組H/HR表示中央擬合；exp頭區使用共同零分支，不冒稱整個頭區為三次Hermite。
exp量化沿用原proof輸入：先round原attention scores，再減round後列最大值；
精確參考仍是未量化scores減最大值後的exp，誤差包含此取整過程。

.venv/bin/python scripts/thesis_comparison/prepare_empirical.py output/thesis-two-scenarios-2026-11-12 output/NEW_EMPIRICAL
.venv/bin/python scripts/thesis_comparison/capture_empirical.py output/NEW_EMPIRICAL
# 完整推論結束後才計時，避免兩個工作爭用CPU。
.venv/bin/python scripts/thesis_comparison/benchmark_capped.py output/NEW_EMPIRICAL output/NEW_EMPIRICAL/proof_benchmark
.venv/bin/python scripts/thesis_comparison/report_empirical.py output/NEW_EMPIRICAL

重跑全部19種方法/工作量、19 correctness proof與228 timing proof。
最後FINAL_RESULTS.md為同一張分區表，Hermite列數明列GELU+exp=合計，
四種誤差欄均用×10的次方；artifact_hashes.json保存所有新檔指紋。
本輪是固定點函數誤差與局部proof比較，沒有近似模型PPL；不改正式模型雙總覽。


2026-11-18 快速10,000筆GELU比較：
使用 benchmark_large_inputs.py 與 large_input_table_bench.rs。
只載入GELU，完整[-64,64]、熱區[-4,4]；YC-style H_uniform對TH HR_tails，
interval=0.5/0.25，四組共同10,000筆實際模型輸入、相同既有係數與倍率。
維持共同四係數編碼，不是原YC endpoint/slope程式逐位重跑。
沿用joint_capped_table_bench完整電路，exp支援欄位仍在兩邊，但沒有exp輸入/表。
共同範圍表16列，k14。AB/BA兩輪，每方法新程序先暖機一次、正式一次；
主要數字為兩次正式時間中位與正式時段最高抽樣RSS，僅作快速初評。
1ms目標抽樣；保留全部軌跡與實際最大間隔，不當作保證瞬時峰值。

cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin large_input_table_bench
.venv/bin/python scripts/thesis_comparison/benchmark_large_inputs.py output/NEW_LARGE_INPUTS

目的目錄必須不存在；原始報告/模型雙圖保持不變。


2026-11-18 小表格、大量 input：逐筆成本、分批與自適應 packing

資料與最終報告：output/halo2-small-table-many-inputs-2026-11-18/FINAL_RESULTS.md。
保留原10,000筆、原係數/輸出、完整[-64,64]與共同四係數YC-style控制；不改模型PPL與正式雙圖。
先比較原通用電路與GELU專用[20,20,48,60,60]位元界；原16列範圍表保留。
本輪使用者另明確允許256列範圍表，僅作獨立對照，不代表取消其他實驗的原限制。
分批64/192/960/10000皆完成完整10,000筆，末批公開合法補齊，共用金鑰。
packing依數據追加1/3/6、11/23、53，再作256列對照與2/4鄰近檢查；最終3筆/列以三輪確認。
每個packing通道保留完整原公式、範圍檢查與公開值綁定，共用一份係數表及範圍表。
所有正式量測串行、新程序、4執行緒；全量pipeline、有效驗證、proof大小、keygen、程序完整時間分開保存。
記憶體同時記完整正式區間1ms目標抽樣RSS及OS整程序最高RSS，後者包含keygen/暖機。
128次完整工作量量測；最終以各3輪確認中位時間及最大記憶體呈現，初篩不混入確認統計。
原始sum時間精確相等檢查因8.88e-16秒差異中斷；memory_resume_amendment封存原程式/計畫/證據。
只修報告時間加總比較為1e-12容差，前三次不重跑，原順序完成其餘21次。

新入口：stream_batch_table_bench.rs、stream_bounded_table_bench.rs、packed_bounded_table_bench.rs。
量測：benchmark_small_table_many_inputs.py、confirm_small_table_memory_tradeoff.py、
resume_small_table_memory_tradeoff.py、benchmark_packing_adaptive.py。
獨立核對：audit_small_table_many_inputs.py；整合報告：report_small_table_many_inputs.py。
腳本拒絕覆寫既有量測；新實驗須另建資料目錄、先凍結來源/計畫/節點與輸入，勿直接清理舊資料。
同packing下TH勝YC不等於勝YC自己最佳配置；不得由較少列數推論時間或記憶體必改善。
