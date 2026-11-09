# GPT-2 GELU 局部 proving time / memory benchmark

固定六組：H1、H05、H025 是三次 Hermite，interval 分別為1、0.5、0.25；HR3、HR4、HR5 是 interval=1 的 Hermite + Remez，合併後次數分別為3、4、5。只處理 [-4,2]，每份 proof 使用相同16,384個 GPT-2 真實輸入。

本次結果在 `output/gelu-hermite-remez-proof-benchmark-2026-11-02/RESULTS.md`。不是整個 GPT-2 的證明，也沒有新增全模型PPL結果。

## 重現

從專案根目錄執行，每次使用全新輸出目錄：

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml
.venv/bin/python scripts/gelu_refine/prepare_proof_benchmark.py output/NEW_PROOF_BENCH
.venv/bin/python scripts/gelu_refine/run_proof_benchmark.py output/NEW_PROOF_BENCH
.venv/bin/python scripts/gelu_refine/report_proof_benchmark.py output/NEW_PROOF_BENCH
```

原始2026-11-02計畫先寫了proof size，使用者在計時前更正成memory size；原計畫保留，`metric_amendment.json`記錄修正。新程式預設已是時間與記憶體，不需要重新建立該歷史修正。

## 被證明的運算

令輸入縮放 S=2^24，係數與輸出縮放 C=2^40；格寬為 h，整數局部座標 T=x_int-left_int。每格預存完整多項式的整數係數 a_k=round(C p_k)。

```text
N = sum(a_k * T^k * S^(d-k), k=0..d)
y_int = floor(N / S^d)
N = y_int * S^d + r, 0 <= r < S^d
```

取最近值時同距離取偶數；沒有中間取整。這是實際量測的固定表示，不可把數字套用到逐步取整或其他電路實作。

每次操作佔一列，包含整列係數lookup、格子編號與輸入綁定、局部座標範圍、商與餘數範圍，以及公開輸入輸出。內部邊界選右格，x=2選最後一格右端。表格另含啟用標記，不能使用停用的全零表列。

局部座標 T 在[0,S]；係數為有號64位整數，y_int在[-2^47,2^47)。d<=5時，多項式、商乘分母及餘數的整數差絕對值小於BN254純量體模數，因此等式不能靠模數繞回冒充成立。準備程式另保存每組更緊的上界。

## 量測

PSE Halo2 v0.3.0固定commit、BN254 KZG SHPLONK、Blake2b；依賴版本在Cargo.lock。每組獨立程序，4個工作執行緒，一次暖機、三次正式量測。

時間僅包含create_proof到finalize。記憶體為同一時段的整個程序RSS，每5毫秒抽樣；包含仍留存的參數、金鑰、輸入與配置器空間。不是配置表大小、proof size、新增加用量或整個執行流程的最高用量；短暫尖峰可能漏測。主表用三次時間中位數和三次最高抽樣記憶體。原始抽樣、開始用量與增量均保存。

macOS使用Darwin task_info；其他系統的Rust取值函式可讀Linux /proc，但目前準備與報告環境紀錄針對macOS，未宣稱完整Linux重現已測試。

每組有邊界及相鄰刻度檢查、10種錯誤拒絕檢查、Python/Rust完整整數輸出比對、所有實際proof驗證、損壞proof與錯誤公開輸出拒絕檢查。這些檢查不是完整的密碼學安全稽核。參數由本機開發用途產生，不是正式部署儀式。

## 2026-11-02 擴充：[-4,2]整個當一格

新增H6以及H6R3至H6R10，共9組。interval全部為6，Remez在整格重新擬合；原六組量測不覆寫。資料：`output/gelu-hermite-remez-single-cell-proof-2026-11-02-v2`；合併表仍在原本的`output/gelu-hermite-remez-proof-benchmark-2026-11-02/RESULTS.md`。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml
.venv/bin/python scripts/gelu_refine/prepare_single_cell_proof.py output/NEW_SINGLE_CELL
.venv/bin/python scripts/gelu_refine/run_proof_benchmark.py output/NEW_SINGLE_CELL
.venv/bin/python scripts/gelu_refine/report_single_cell_proof.py output/NEW_SINGLE_CELL
```

準備程式從既有六組資料讀取並核對同一批16,384個輸入。輸入、係數、輸出的精度及最後一次取整保持相同。單格局部座標可到6，另以非負補數檢查範圍；x=2仍允許。

九次、十次的完整整數式會超過Fr模數p，因此不能只檢查原等式在Fr成立。新增B=2^48下的有界整數Horner檢查：

```text
z0 = a_d mod B
z1 = (z0*T + (a_(d-1)*S mod B)) mod B
zj = (z_(j-1)*T) mod B, j=2..d
zd = r mod B
```

因S=2^24，j>=2的其餘係數項皆為B的倍數。每步z用6個byte限制在[0,B)，商用4個byte限制在[0,2^32)；T<=6S，因此每個步驟的整數差絕對值小於2^81，遠小於p。兩個初始值與原完整係數綁在同一固定表列。

原等式加上此檢查，使整數差同時為p及B的倍數；p為奇數，兩者互質。程式逐組檢查整數差絕對值小於pB，所以差只能為0，確保沒有以模數繞回的錯誤答案。原本三至八次則直接檢查整數差界小於p，不增加此檢查。

初次規劃B=2^40不足以覆蓋十次的保守整數界，準備程式在產生proof前拒絕。原計畫、全部原係數與失敗紀錄保存在無`-v2`的資料夾；v2只增大檢查容量，重新驗證且逐檔確認係數沒有變動。不是降低精度或放寬正確性條件。

新增單格11種改錯檢查；九次、十次共15種，包含刻意加上p構造的錯誤整數商/餘數（原Fr等式仍成立），必須由額外檢查拒絕。`GELU_CHECKS_ONLY=1`可只執行這些檢查；正式量測仍逐組重核。

九次、十次的時間與記憶體包含額外檢查成本。與其他次數比較時需保留此說明，不能把結果宣稱為所有Remez/zkp實作的普遍成本，也不能把一格較少直接解讀為更快。

## 2026-11-02 擴充：interval=3與interval=2

新增18組：H3、H3R3至H3R10；H2、H2R3至H2R10。寬3分為[-4,-1]、[-1,2]；寬2分為[-4,-2]、[-2,0]、[0,2]。同一列每格使用相同次數、自己的獨立係數。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml
.venv/bin/python scripts/gelu_refine/prepare_multicell_proof.py output/NEW_MULTICELL
.venv/bin/python scripts/gelu_refine/run_proof_benchmark.py output/NEW_MULTICELL
.venv/bin/python scripts/gelu_refine/report_multicell_proof.py output/NEW_MULTICELL
```

準備程式沿用`gelu-two-cell-minus4-plus2-remez-2026-11-02`與`gelu-three-cell-minus4-plus2-remez-2026-11-02`中已驗證的係數，逐檔核對來源指紋。來源用u=(x-left)/h，本程式用t=x-left，因此第k項係數除以h^k；沒有重新擬合。45組逐格值、導數、全部誤差極值、先前最大誤差與整數界再次核對。

維持相同16,384個輸入、參數檔、精度、最後一次取整、執行緒與暖機/正式次數。寬2、3與寬6共用相同範圍檢查結構；九、十次沿用相同模2^48檢查。

正式資料為`output/gelu-hermite-remez-width3-width2-proof-2026-11-02`。合併表仍在原proof-benchmark目錄；前15列封存至`previous_fifteen_case_report`，追加成33列，前值不改。`report_proof_benchmark.py`與`report_single_cell_proof.py`會依extensions.json保留目前完整合併表。

## 2026-11-02：Hermite六格與線性Φ乘x四十八格配對實測

獨立入口`src/bin/phi_pair_bench.rs`；原`main.rs`與歷史量測保留。資料與結果：`output/gelu-phi-linear-proof-pair-2026-11-02/RESULTS.md`。只比較[-4,2]的16,384筆相同輸入，不包含模型PPL或完整模型證明。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin phi_pair_bench
.venv/bin/python scripts/gelu_refine/prepare_phi_pair_proof.py output/NEW_PHI_PAIR
.venv/bin/python scripts/gelu_refine/run_phi_pair_proof.py output/NEW_PHI_PAIR
.venv/bin/python scripts/gelu_refine/report_phi_pair_proof.py output/NEW_PHI_PAIR
```

準備程式需要既有H1輸入、參數與初評精準度資料；輸出目錄必須不存在。兩組使用S=2^24、C=2^40，最後取整一次。PL48每格存[B=round(C*Φ(left)), A=round(C*割線斜率)]，證明`N=X*(A*T+B*S)=Y*S²+r`，`0<=r<S²`，不先將Φ取整。

六輪交替H1→PL48／PL48→H1；每個方法每輪獨立程序，暖機一次、正式一次。共24份proof，主表只計12次正式量測；時間用六次中位數，memory用六次證明時段最高抽樣RSS，也保留全部逐輪資料。原始係數192/768 bytes與證明RSS分開列出。

正式PL48最高局部座標byte直接查0..31短表，不能只將其乘8後查0..255：有限體中的255/8可通過舊式檢查。保存舊規則接受、新規則拒絕同一錯格證人的實際Mock檢查。修復成本包含於量測：H1為26 advice／8 fixed／19 lookup；PL48為21／7／16，兩者最高約束次數5。

歷史H05/H025使用同類縮放限制，需要另行修復與重測；不能將舊改錯檢查當成其範圍約束健全的證據。H1間距1不受此問題影響。本次獨立入口只允許H1與修復後PL48；未覆寫任何舊結果。

## 2026-11-02：共用單側18格Φ，與Hermite interval=1及0.5比較

獨立入口`src/bin/phi18_bench.rs`，結果與原始資料在`output/gelu-phi18-hermite-proof-2026-11-02`。沿用使用者確認的[-4,2]與相同16,384筆輸入；不改成[-64,64]，不新增模型PPL或正式模型雙總覽。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin phi18_bench
.venv/bin/python scripts/gelu_refine/prepare_phi18_proof.py output/NEW_PHI18
.venv/bin/python scripts/gelu_refine/run_phi18_proof.py output/NEW_PHI18
.venv/bin/python scripts/gelu_refine/report_phi18_proof.py output/NEW_PHI18
```

執行器在量測前要求`review.json`：`ready_for_measurement=true`、`blocking_issues_remaining=[]`以及已獨立審查的`rust_source_sha256`和`binary_sha256`。準備資料不可覆寫，重新量測使用新輸出目錄；新設定或程式須先完成獨立審查，不能只複製ready標記。

P18以u=|x|共用[0,1]四格(h=.25)、[1,2]八格(h=.125)、[2,3.5]六格(h=.25)。u>=3.5取Φ(u)=1，負側用Φ(-u)=1-Φ(u)，尾端正側GELU=x、負側0；本次證明範圍不含正側尾端。18是插值格數，另有尾端控制列與停用列，其約束成本全部計入。符號、絕對值、區段、格寬、尾端、整數取整與範圍均在電路內檢查。

H1共6格、H05共12格；本次H05最高局部byte直接查0..127，實際重現舊scaled-only規則接受而修正後拒絕的錯格攻擊。舊main.rs和phi_pair_bench.rs不改；本次三組重新實測，不與歷史H05秒數直接比較。

六輪使用三方法的全部六種排列。各方法每輪新程序，先一次暖機再一次正式；共36份proof、18次正式量測。時間用各六次中位數，memory用各六次證明期間最高抽樣RSS；原始資料、參數、來源指紋、全部失敗檢查證據與完整軌跡保留。三組誤差不相同，報告另列相同樣本精準度與理想曲線數值分析，不能將效能比較視為等精度比較。

## 2026-11-03：均勻192格Φ，與修復後Hermite interval=0.5比較

資料`output/gelu-phi192-hermite-proof-2026-11-03`。新獨立binary `src/bin/phi192_bench.rs`僅允許H05（12格，h=0.5）與PL192（192格，h=1/32）；所有既有Rust來源與實測資料保留。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin phi192_bench
.venv/bin/python scripts/gelu_refine/prepare_phi192_proof.py output/NEW_PHI192
.venv/bin/python scripts/gelu_refine/run_phi192_proof.py output/NEW_PHI192
.venv/bin/python scripts/gelu_refine/report_phi192_proof.py output/NEW_PHI192
```

沿用[-4,2]、同16,384筆輸入、同參數、S=2^24、C=2^40、4threads及k15。PL192直接用有正負號的x選均勻格，無絕對值還原或範圍內尾端切換；每格兩係數，合併證明`N=X*(A*T+B*S)=Y*S²+r`，最後只floor一次。H05/PL192最高局部byte直接查0..127/0..7；保留舊scaled-only錯格攻擊接受、新短表拒絕的對照。各37/577個邊界與16種錯誤拒絕、全部整數輸出核對通過。實際advice/fixed/lookup為26/9/19與21/7/16，兩者degree5。

六輪奇數H05→PL192、偶數反向；各方法每輪獨立程序1暖機+1正式，共24proof、12次正式，各6次。主值為時間中位與證明期間最高抽樣RSS，原始係數bytes另列。執行器要求已獨立審查並凍結的review.json gate（格式同phi18），不得省略或用舊SHA冒用。數值準備可接受只含本輪build_initial.log/build_final.log的預建目錄，會保存其指紋；其他已有資料一律拒絕，避免覆寫。詳細規則以準備程式為準。

本輪只測局部證明成本與曲線/樣本精準度，不新增PPL、不更動正式模型雙總覽或ZIP。proving time與memory必須以同次實測結果為準，不從192格或欄位數直接預填速度。

## 2026-11-03：只切細Hermite格寬的控制比較

資料`output/gelu-hermite-width-proof-2026-11-03`。新獨立`src/bin/hermite_width_bench.rs`只允許三次Hermite：H05 h=0.5共12格、H025 h=0.25共24格、H0125 h=0.125共48格，範圍皆[-4,2]。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin hermite_width_bench
.venv/bin/python scripts/gelu_refine/prepare_hermite_width_proof.py output/NEW_HERMITE_WIDTH
.venv/bin/python scripts/gelu_refine/run_hermite_width_proof.py output/NEW_HERMITE_WIDTH
.venv/bin/python scripts/gelu_refine/report_hermite_width_proof.py output/NEW_HERMITE_WIDTH
```

同16,384輸入、同k15參數、S2^24/C2^40、4threads與最後floor一次。三組均26 advice、9 fixed、19 lookup、degree5、extended domain131072；只改格寬常數、係數表內容/列數、最高局部byte短表內容（0..127/63/31）。沒有換近似類型、加誤差補償或對稱/尾端處理；三組皆使用修復後的直接短表限制。

六輪採三方法的全部六種排列，各方法在各執行位置各兩次，每組每輪獨立程序1暖機+1正式，共36proof/18正式。時間中位、最高抽樣RSS、RSS中位與全部逐輪比較均保存；三個對照為H05→H025、H05→H0125、H025→H0125。報告不預設切細會加速，也不把微小波動當成穩定改善。

沿用review.json獨立審查gate與完整指紋檢查；正式量測由單一runner循序執行。全部37/73/145邊界、各16種錯誤拒絕、全部整數輸出與no-wrap檢查包含在資料中。既有Rust/模型數據不改，不新增PPL、正式模型雙總覽或ZIP。

## 2026-11-03：相近平均誤差、四筆輸入、表格主導

資料 `output/gelu-equal-mae-small-proof-2026-11-03`。範圍 [-4,2]，Hermite 12/24/48 格配對線性 Phi×x 98/381/1526 格；曲線均勻平均絕對誤差差距不到1%，Phi略小，不是完全相等。`equal_mae_accuracy.py`獨立核對理想曲線與係數取整後的曲線；包含最後floor的誤差界。樣本平均誤差與模型PPL不是配對依據。

新 `src/bin/equal_mae_small_bench.rs` 共用精確有理均勻格點設計，`T=M*(X+4*S)-6*S*j`，係數基底為 `t=T/S`；節點不取到輸入刻度，兩組都保留完整輸入整數、局部座標及補數、選格、公開輸出與餘數檢查。範圍表採0..3四列，最小k分別5/5/6與7/9/11。Hermite110 advice/9 fixed/103 lookup；Phi96/7/91，degree5。這是共同通用設計，不代表各方法專用最佳化版本。

```sh
.venv/bin/python scripts/gelu_refine/equal_mae_small_proof.py prepare output/NEW_EQUAL_MAE
.venv/bin/python scripts/gelu_refine/equal_mae_accuracy.py output/NEW_EQUAL_MAE/accuracy.json
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin equal_mae_small_bench
.venv/bin/python scripts/gelu_refine/equal_mae_small_proof.py check output/NEW_EQUAL_MAE
# 獨立核對後保存 review.json，包含目前 source/binary SHA256 與 ready_for_measurement。
.venv/bin/python scripts/gelu_refine/equal_mae_small_proof.py run output/NEW_EQUAL_MAE
.venv/bin/python scripts/gelu_refine/equal_mae_small_proof.py report output/NEW_EQUAL_MAE
```

每份4筆、每程序1暖機與16正式、六種方法六輪順序平衡，共612份已驗證proof，576正式。時間為六輪各16份平均的中位數，memory為六輪最高抽樣程序RSS（另列中位）。preflight與參數縮小在別的程序；正式量測不載入k15大參數、不先跑大型Mock。原始16,384筆全量數值檢查，但實測每方法96份proof、384次輸入，不能宣稱完整資料分批證明耗時。原始資料、所有失敗紀錄如有、指紋與獨立審查均保留，不更新模型PPL或正式模型雙圖。


## 2026-11-03：同格數、完全相同均勻節點

資料 `output/gelu-equal-cells-small-proof-2026-11-03`。使用者明確選擇Hermite與線性Phi×x都均勻，配對12/24/48格（h0.5/0.25/0.125），每份4筆。新 `equal_cells_small_bench.rs` 的constraint/witness/measure程式與上一輪equal_mae版逐字相同，僅更改Phi派送為12/24/48、params清單為k6/k5及註解；舊版保留。使用同一通用normalized設計，非針對dyadic格寬另行最佳化。

重現：依序執行 `equal_cells_small_proof.py prepare NEW_OUTPUT`、`equal_cells_accuracy.py NEW_OUTPUT/accuracy.json`，編譯 `cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin equal_cells_small_bench`，再執行driver的 `check NEW_OUTPUT`；保存獨立review.json後執行 `run NEW_OUTPUT`、`report NEW_OUTPUT`。Python皆使用.venv/bin/python與scripts/gelu_refine/路徑。

同格數與節點為檢查門檻，不要求同誤差；獨立曲線積分、所有係數、16384×6筆輸出及邊界檢查通過。6輪×6方法，每新程序1暖機+16正式，612proof全部驗證；時間為每輪16筆平均後六輪中位、memory為六輪最高抽樣RSS（另列中位）。結果Phi約快11–13%、RSS少5–8%，六輪均一致，但平均絕對誤差約為Hermite的66/252/1011倍。不可宣稱同精度改善。報告保存全部原始軌跡、指紋與post-run獨立核對；未新增模型推論、PPL或正式模型雙圖。


## 2026-11-03：直接Hermite12格 vs Phi-Hermite10格

資料`output/gelu-phi-hermite-small-proof-2026-11-03`。新binary `phi_hermite_small_bench.rs`、driver `scripts/gelu_refine/phi_hermite_small_proof.py`、精度分析 `phi_hermite_accuracy.py`。重現依序prepare NEW_OUTPUT、accuracy腳本 NEW_OUTPUT/accuracy.json、cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin phi_hermite_small_bench、driver check NEW_OUTPUT、獨立review.json、run NEW_OUTPUT、report NEW_OUTPUT。輸出目錄不可含舊實驗。

兩組4係數、共用normalized選格與範圍檢查。PH10三次Phi numerator P以額外Z欄位綁定，再乘X，最後以S^4只floor一次；H05以S^3 floor。Z綁定以X=0竄改測試獨立檢查；完整X*P−Y*S^4−R上界小於模數，並不依賴Z有獨立range欄位。PH96bit餘數（48個base4digit），H72bit（36個）；兩組degree5，k5，domain32。全32768筆及邊界、係數與取整核對通過。

6輪AB/BA、各新程序1暖機+16正式，204proof全驗證，192正式。PH10平均誤差小10.83%但時間+12.61%、最高抽樣RSS+4.93%，各輪方向一致；同誤差上限，不是完全相同誤差。舊資料不變，不新增PPL或正式模型雙圖。
