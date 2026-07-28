# Hermite-LUT 從 GELU 移植到 SiLU／SwiGLU

> 用途：向老師報告目前研究進度與實作後的發現。每個 `##` 代表一頁投影片。
>
> 報告狀態：activation-level port 已完成；all-layer LLaMA／SwiGLU model-level evaluation 尚在進行。

## 第 1 頁｜這次進度的核心結論

### 我們不是只把 GELU 改名成 SiLU

我們已經把原本的 Hermite-LUT／Halo2 流程接到 LLaMA 的 SiLU 上，完成了：

- SiLU activation 的近似
- 原生 LLaMA 輸入的取得
- LUT 與 proof 流程
- standalone SiLU 的驗證

目前正在確認：這個近似放回完整 SwiGLU／LLaMA 後，對模型輸出有什麼影響。

## 第 2 頁｜從 GELU 移植到 SiLU，真正多了什麼問題？

### 這不是只換一條 activation 公式

原本 GELU 實驗的輸入、範圍與模型架構，都不能直接假設適用於 SiLU。

這次新增的問題主要有四個：

1. SiLU 的真實輸入要從原生 LLaMA 重新取得
2. LUT 的範圍要根據新的輸入分布重新決定
3. SiLU 誤差會經過 SwiGLU 的乘法繼續傳遞
4. standalone proof 的結果，不能直接當成完整模型效果

## 第 3 頁｜問題一：SiLU 的輸入和 GELU 不一樣

### LUT 必須建立在正確的模型輸入上

這次我們觀察的不是任意 activation input，而是：

```text
LLaMA 的 gate projection
        ↓
      SiLU
```

所以我們重新掃描原生 LLaMA 的 32 個 layers，取得真正進入 SiLU 前的數值範圍。

**發現：**移植的第一步不是產生 LUT，而是先確認 LUT 要服務哪一批真實輸入。

## 第 4 頁｜問題二：SiLU 的誤差會進入 SwiGLU

### activation 的小誤差，不一定只停留在 activation

LLaMA 的 gated MLP 會把 SiLU 結果和另一條 projection 相乘：

```text
SiLU(gate) × up branch
```

因此我們需要分開看：

- SiLU 本身差多少
- 乘法後差多少
- 經過 MLP 後差多少
- 最後模型輸出差多少

**目前的研究問題：**activation-level 的小誤差，經過 32 層傳遞後還會不會影響模型行為？

## 第 5 頁｜問題三：Proof 能證明到哪裡？

### proof 和 model evaluation 是兩件事

目前的 proof 可以驗證：

```text
輸入 → LUT → Hermite interpolation → 輸出
```

但它沒有直接證明：

- SwiGLU multiplication
- LLaMA 的 projection
- attention
- 完整模型 inference

所以這次必須把兩條證據分開：

```text
proof：這個 SiLU 近似計算是正確的
evaluation：這個近似對模型行為有沒有影響
```

## 第 6 頁｜為什麼原本的方法可以移植？

### Hermite-LUT 的核心不是 GELU 公式

原本的 proof 電路主要處理的是：

- LUT 裡的端點資料
- 區間內的 Hermite interpolation
- 整數運算的 quotient 與 remainder
- 輸入與輸出的對應關係

它不需要在 circuit 裡重新計算 GELU 或 SiLU 的複雜非線性函數。

因此只要替換：

1. activation 的函數值與導數
2. 原生模型的輸入資料
3. 對應的量化範圍與 LUT

核心 proof 架構仍然可以共用。

## 第 7 頁｜目前已完成的部分

### 第一階段：activation-level port 已完成

我們已經完成：

- 用原生 LLaMA 取得 SiLU 前的輸入
- 根據實際輸入建立 SiLU 的 LUT domain
- 產生 Hermite-LUT 與 witness
- 讓原本的 Halo2 circuit 接受 SiLU artifact
- 產生 standalone SiLU proof
- 用獨立 verifier 驗證 proof

這代表「Hermite-LUT 可以移植到 SiLU」這件事，在 activation level 已經被驗證。

## 第 8 頁｜目前看到的第一個發現

### 在 activation level，Hermite-LUT 很接近 exact SiLU

在目前的 canonical SiLU input 上：

- 最大絕對誤差約為 `4.66 × 10⁻⁷`

這個結果支持一個暫時性判斷：

> Hermite-LUT 在 SiLU 本身的數值近似是可行的。

但這只回答了 activation-level 問題，還沒有回答完整 SwiGLU／LLaMA 的模型問題。

## 第 9 頁｜效果要怎麼公平比較？

### 不能只看 Hermite-LUT 自己跑了幾秒

我們使用的比較基準是：

```text
Native SwiGLU Baseline（exact SiLU）
        vs
Hermite-LUT Patched Model
```

比較時要固定：

- 同一個模型
- 同一組輸入 token
- 同一個模型精度
- 同樣介入所有 layers

接著再觀察：

- approximation error
- model output drift
- perplexity／Top-1
- proof cost

proof time 只有放在不同 Hermite budget 或 layout 的 cost comparison 裡才有意義；目前不把單獨的秒數說成優勢。

## 第 10 頁｜目前進度與下一步

### 已完成與進行中

| 階段 | 狀態 |
|---|---|
| GELU → SiLU activation-level port | 已完成 |
| SiLU LUT、witness、standalone proof | 已完成 |
| independent verification | 已完成 |
| Native SwiGLU Baseline（exact SiLU）建立 | 進行中 |
| all-layer SwiGLU／LLaMA evaluation | 進行中 |
| model-level quality 與 cost comparison | 尚未定稿 |

下一步要回答的是：

> SiLU 的局部近似誤差，經過 SwiGLU 和多層模型傳遞後，是否仍然不會造成明顯的模型輸出差異？

## 第 11 頁｜目前可以下的結論

### 目前已經證明的是「方法可行」，不是「模型沒有影響」

目前可以說：

- Hermite-LUT 的核心 proof 架構可以沿用到 SiLU
- SiLU 的 LUT 與 witness 流程已經接通
- standalone SiLU proof 可以產生並獨立驗證
- activation-level approximation error 很小

目前還不能說：

- 完整 LLaMA／SwiGLU evaluation 已經完成
- 某一個 LUT budget 是普遍最佳
- 完整 SwiGLU 或 LLaMA inference 已被 proof 覆蓋

## 第 12 頁｜收尾

### 這次工作的研究價值

我們把問題從：

```text
GELU 的 Hermite-LUT 能不能運作？
```

推進到：

```text
同一種可驗證近似方法，能不能服務原生 SiLU／SwiGLU 模型？
```

目前第一階段已經完成。接下來的 model-level evaluation，會決定這個方法不只「能不能 proof」，也能不能在模型行為上保留足夠好的效果。
