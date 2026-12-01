# GELU / exp 尾部專用電路

入口：`benchmark_tail_specialized.py`。Rust：`../gelu_proof_bench/src/bin/tail_specialized_bench.rs`。

```sh
cargo build --release --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin tail_specialized_bench
.venv/bin/python scripts/thesis_comparison/benchmark_tail_specialized.py output/NEW_TAIL_SPECIALIZED
```

輸出目錄必須尚未存在。固定兩輪、每程序一份暖機與一份正式 proof，兩輪先後順序互換；計時程序依序執行，不並行。完整保留每次結果、proof、RSS 軌跡、編譯來源與跑前指紋。

## 公平比較範圍

原 `dual_table_repeat_bench.rs` 使用舊 2048/262144 補償三次式，與最新核准的共同精度不同。本實驗保留通用三次式／radix 範圍驗證的結構，移植到同一份新設定，與專用分支比較；不能標成原程式原封重跑，亦不是 YC 實測。

兩種電路使用完全相同的兩張表、input 與 output。精確重現舊 10,000 筆的原始抽樣索引，再從原浮點資料重新量化。interval 0.5 使用 A=2^18、GELU 邊界 ±5；interval 0.25 使用 A=2^22、邊界 ±6。設定直接讀取 `hermite_precision_bench/tail_boundaries.json` 與已驗證共同精度表，不另硬編近似邊界。

exp 保留左側 x<-8 輸出0；x=-8 屬於熱區，避免把原本非零的端點改成0。熱區使用同倍率端點與原始斜率的 Hermite，沒有向上平移常數。這裡不宣稱 exp 左尾在高精度下達到一刻度誤差；也不包含完整 softmax。

## 等價的整數公式

令 A 是共用倍率，w 是區間整數寬度，t=q-left；端點值 v0/v1、原始斜率 m0/m1 都已在 A 上取最近偶數。

將 Hermite 精確轉成四個整數係數，不做第二次係數量化：

- c0 = A*v0
- c1 = w*m0
- c2 = 3*A*(v1-v0)-w*(2*m0+m1)
- c3 = 2*A*(v0-v1)+w*(m0+m1)

N=c0*w³+c1*t*w²+c2*t²*w+c3*t³，D=A*w³，y=floor(N/D)。
通用版以同一公式表示零尾與恆等尾，仍驗證商餘數；專用版尾部直接驗證 y=0 或 y=q，尾部的餘數與補數均為0。熱區公式完全相同。

每一格都有固定的 inclusive 整數 lo/hi，分割互不重疊且無缺口。GELU 等號歸尾部。所有輸入仍須以兩個非負距離證明落在合法格內，不以 host 分類取代電路約束。

## 範圍與安全界

兩種電路都公開綁定 kind、q、y，兩種函數各自有一張固定 lookup table，共用 0..15 的 radix table。不能省略輸入或尾部列。

通用版保留位置32位、輸出48位、exp非負48位，商餘數容量按最大允許寬度256*A配置。專用版按輸入域縮短位置／輸出容量，並按熱區 w=A*h 縮短商餘數容量：

| interval | 通用餘數／補數位數 | 專用餘數／補數位數 | 通用 advice 欄 | 專用 advice 欄 |
|---|---:|---:|---:|---:|
| 0.5 | 96 / 96 | 72 / 72 | 103 | 77 |
| 0.25 | 112 / 112 | 84 / 84 | 111 | 87 |

因此實測是「直接尾部＋專用範圍容量」的合併效益，不能全部歸因於只少幾次乘法。欄數是整張電路共用，k仍為14、16,384列；不宣稱電路列數減半。

係數絕對值<2^56、寬度<2^30、輸出受48位帶偏移範圍限制。位置與兩側非負距離共同限制 t；餘數和補數限制 0<=r<D。最壞整數方程差<2^170，低於 BN254 scalar modulus，不能以有限域繞回冒充整數除法。

每設定核對全部輸入、全部邊界與鄰近刻度，使用獨立 Fraction 形式；涵蓋實際資料中沒有的 GELU 右尾。72項 witness（見證,提供給電路驗算的中間數字）竄改測試包含左右尾、熱區、輸出、區域、餘數與非法digit；每份真實proof另程序驗證，錯誤公開輸出和損壞proof拒絕。

時間只計 create_proof 到 finalize；不含 keygen、驗證、準備與寫檔。RSS是整個程序在證明期間的抽樣記憶體，不是純係數表容量，也不保證抓到瞬間峰值。兩輪僅供快速比較。
