# YC 同精度雙表版與上一輪尾部專用電路

入口：`benchmark_yc_vs_specialized.py`；Rust：`yc_uniform_shared_dual_bench.rs`。TH 原 `tail_specialized_bench` 二進位與 case 檔逐位保持不變。

```sh
cargo build --release --locked --manifest-path scripts/gelu_proof_bench/Cargo.toml --bin yc_uniform_shared_dual_bench
.venv/bin/python scripts/thesis_comparison/benchmark_yc_vs_specialized.py output/NEW_YC_COMPARISON
```

本輪重用同一批原始 GELU 5000／exp 5000 抽樣位置及上一輪已量化 input。每個 interval 的兩方法逐筆 input 整數相同；不混算上一輪時間。

## YC 來源與必要移植

來源為 `YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src/hermite.rs` 的 `compute_hermite_with_remainder`，以及 `circuits/full_circuit_public.rs` 的固定寬度端點／斜率 Hermite、lookup 與範圍驗證方法。來源指紋凍結在 plan.json，原檔複本保存於 source/。

原程式硬編碼 input/output A=2048、interval整數寬度S=512、斜率C=S²，且單一GELU表，不能原封執行使用者要求的共同精度與GELU/exp雙表。此版本調整為：

- h=0.5，input/output/端點/原始斜率全部 A=2^18。
- h=0.25，全部 A=2^22。
- GELU完整[-64,64]、exp完整[-111,0]，均勻interval，不使用TH的0/x分支。
- 同一proof兩張函數表，公開綁定kind/input/output；range table與TH同為16列、4-bit digits。
- 精確整數商餘數使用BigInt，避免原固定u64餘數在新精度溢位。
- 限制有號輸出範圍及exp非負；保留固定資料與空witness電路形狀。

這是YC方法的同精度移植版，不是原YC可執行檔的原封性能重現。與之前共用四係數、寬範圍的YC-style控制版也不同。

## 相同精度的公式

A=2^P，h=2^-H，w=A*h，d=q-left，所有V/M在A上量化。令：

H00=2d³-3d²w+w³；H01=-2d³+3d²w；
H10=d³-2d²w+dw²；H11=d³-d²w。

正確共同精度公式是：

N=2^H*(V_l*H00+V_r*H01)+M_l*H10+M_r*H11；
D=2^H*w³=2^(3P-2H)；y=floor(N/D)。

它與TH熱區的四係數整數公式完全等價：TH的分子、分母比這裡都多一個共同因子w，約去不改變商與取整。每筆及全表邊界鄰近刻度，以獨立Fraction Hermite基底和TH四係數公式交叉核對。

因此YC的餘數精確需要52位／62位。62位以16個4-bit欄保存時，最後一欄只允許0..3：修正後同時將該欄本身及乘 4 的結果查 0..15 表，兩個條件一起將該欄限制為 0、1、2、3。11 月 18 日初版漏了前一項。固定D是2次方，無需另設D-1-r的補數欄。

有兩個非負距離限制0<=d<=w，端點在相鄰兩格均得到完全相同的整數值。輸出有偏移範圍，且exp另受非負範圍限制。固定表限制|V|<=64A、|M|<2A；所有整數等式差<2^130，低於BN254 scalar modulus。

## 實作差異與解讀

| interval | YC advice欄數 | TH advice欄數 | YC餘數位數 | TH餘數／補數配置位數 |
|---|---:|---:|---:|---:|
| 0.5 | 45 | 77 | 52 | 72 / 72 |
| 0.25 | 52 | 87 | 62 | 84 / 84 |

YC有固定interval、直接端點／斜率形式，省去分支及多餘共同因子／補數。TH本輪依使用者要求保持上一版專用電路不變，仍有通用區域上下界、寬度、分支與餘數補數欄。此比較反映這兩份實作，不能單憑表格變小推論proof較快，也不能推論頭尾法本身無法再改進。

同精度不表示同誤差。兩方法熱區數值完全相同；GELU尾部與exp左側算法不同，output差異及同一批原始實數input上的誤差寫在preparation_validation.json。TH的exp左零區在高精度下未承諾一刻度誤差；本輪沒有改其-8邊界。

兩輪AB/BA；每程序一份暖機、一份正式，固定4 threads，所有程序依序量測。16份proof另程序驗證，時間排除keygen、驗證、準備與寫檔；memory是整個程序在證明期間的RSS抽樣峰值。兩輪為快速比較，不宣稱穩定通用比例或完整模型速度。
