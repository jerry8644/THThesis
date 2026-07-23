ㄔ基於 Piecewise Parametric Lookup Table 的神經網路非線性層零知識驗證方法：以 Hermite-LUT GELU 驗證為例

# Abstract

Zero-Knowledge Machine Learning（ZKML）旨在不揭露輸入資料、模型參數或中間推論過程的情況下，驗證機器學習模型推論結果的正確性。然而，現代神經網路中的非線性 activation functions 往往難以直接表示為有限域上的低成本算術約束。以 Transformer 類模型常用的 Gaussian Error Linear Unit（GELU）為例，其中的運算涉及超越函數，若直接在零知識電路中計算，將造成大量 constraints 與較高的 proving cost。

本研究提出 Hermite-LUT，一種基於 cubic Hermite interpolation 的 piecewise parametric lookup table，用於 GELU activation 的零知識驗證。與直接儲存所有量化 input-output pairs 的 lookup 方法不同，Hermite-LUT 將 GELU 輸入範圍切分為多個區間，並在每個區間中儲存端點函數值與一階導數。Prover 在電路外計算 approximation output，而 Halo2 電路則驗證輸入是否被分解到正確區間、Hermite 參數是否來自 fixed lookup table，以及輸出是否符合 fixed-point Hermite interpolation relation。

本研究的目標是在 approximation accuracy、lookup table rows 與 ZK proving cost 之間取得較佳平衡。實驗規劃包含三個方向：首先，觀察將 approximation GELU 替換至 GPT-2 後，是否會對推論結果造成明顯影響；其次，比較 Hermite-LUT 與 ZKTorch-style approximation 在相同或相近 table rows 下的 approximation error 與 proving cost；最後，討論若要求不同方法達到相近 approximation accuracy，所需 table rows 與 proving cost 的差異。

# 第 1 章 Introduction

## 1.1 研究背景

近年來，深度神經網路已廣泛應用於自然語言處理、影像辨識、語音處理與推薦系統等領域。隨著模型規模與應用場景逐漸擴大，模型推論結果的可信度與資料隱私也成為重要議題。在某些應用情境中，使用者可能希望確認某個推論結果確實由指定模型產生，但同時不希望公開輸入資料、模型參數或完整推論過程。Zero-Knowledge Machine Learning（ZKML）因此成為近年受到關注的研究方向，其目標是在不洩漏隱私資訊的前提下，透過零知識證明驗證機器學習模型的推論或訓練結果。

在 ZKML 推論驗證中，神經網路模型通常需要被轉換為零知識證明系統可驗證的算術電路。對於線性層而言，例如矩陣乘法、向量加法或卷積，其運算主要由加法與乘法組成，因此相對容易表示為有限域上的算術約束。然而，現代神經網路也包含許多非線性 activation functions，例如 ReLU、Sigmoid、Tanh、Softmax 與 Gaussian Error Linear Unit（GELU）。這些非線性函數在一般浮點運算環境中容易計算，但在有限域電路中往往難以直接且高效地表示。

本研究聚焦於 Transformer 類模型中常見的 GELU activation function。以 GPT-2 為例，其使用 GELU 作為非線性層。GELU 的數學定義與 Gaussian cumulative distribution function 有關，常見實作包含 exact-erf GELU 與 tanh-approx GELU。這類函數涉及 erf 或 tanh 等超越函數，若直接在零知識電路中精確計算，將導致大量 constraints 與較高的 proving cost。因此，如何在近似精度、lookup table size 與證明成本之間取得平衡，是 ZKML 處理非線性層時的重要問題。

## 1.2 研究問題

處理神經網路非線性 activation 的常見方法包括量化查表、分段近似、低階多項式近似，或將原始函數替換為較容易在電路中表示的函數。其中，lookup table 是一種直觀方法：將可能的輸入與對應輸出預先存入表格，電路中只需驗證 prover 提供的輸入與輸出是否存在於固定表格中。

然而，若採用直接 input-output lookup，表格大小會受到輸入範圍與量化精度影響。當 activation input range 較大，或需要較高量化精度時，所有可能的量化 input-output pairs 會快速增加，使 lookup table rows 與 range check table rows 成為電路成本的重要來源。另一方面，若使用過於粗略的低精度近似，雖然可以降低表格與電路成本，卻可能對模型推論結果造成不可忽略的影響。

因此，非線性層驗證需要同時考量兩個面向。第一，近似函數本身是否足夠接近目標 activation function。第二，該近似方法是否能在零知識電路中以相對低成本被驗證。本研究以 GELU 為主要案例，關注如何在不直接於電路中計算 erf 或 tanh 等超越函數的情況下，設計一種可驗證且具備較佳表格使用效率的 GELU approximation method。

具體而言，本研究希望回答以下問題：

1. 如何將 GELU activation 的近似結果轉換為 Halo2 電路可驗證的 lookup 與 arithmetic constraints？
2. 如何避免 lookup table 儲存所有可能的量化 input-output pairs，使表格大小主要由區間數量而非量化輸入空間決定？
3. 在 approximation error、lookup table rows、circuit rows 與 proving time 之間，本方法能否提供合理的 trade-off？
4. 將此類 GELU approximation method 替換至 GPT-2 後，是否會對模型推論結果造成明顯影響？

## 1.3 GELU Baseline 設定與比較原則

GPT-2 原生實作通常採用 tanh-approx GELU，而本研究主要對照組 ZKTorch-style GELU approximation 則以 exact-erf GELU 為基準。由於 tanh-approx GELU 與 exact-erf GELU 本身存在微小但非零的函數差異，若直接將 GPT-2 原生 tanh GELU 與 erf-based approximation method 比較，實驗結果中將同時包含 activation form difference 與 approximation method difference，進而影響比較公平性。

因此，為了使後續比較聚焦於 approximation method 本身，本研究主要實驗統一採用 exact-erf GELU 作為 baseline activation。GPT-2 原生 tanh-approx GELU 則作為背景與前置分析，用以說明 baseline 統一的必要性。換言之，本研究並非主張 GPT-2 原生 GELU 應改為 erf 版本，而是在比較不同 ZK-friendly GELU approximation 方法時，將所有方法置於相同 exact-erf baseline 下，以避免混入 GELU 版本差異。

在此設定下，後續實驗將從三個角度評估本研究方法。首先，本文觀察將 GELU approximation method 替換至 GPT-2 後，是否會對模型推論結果造成明顯影響。其次，本文在相同或相近 lookup table rows 下，比較 Hermite-LUT 與 ZKTorch-style approximation 的 approximation error 與 proving cost。最後，本文進一步討論若要求方法達到相近 approximation accuracy，不同方法可能需要付出的 table rows 與 proving cost 差異。上述比較方式的詳細設定與指標將於第四章說明。

## 1.4 研究目標

本研究提出 Hermite-LUT，一種基於 cubic Hermite interpolation 的 piecewise parametric lookup table，用於 GELU activation 的零知識驗證。與直接儲存所有量化輸入與輸出對應關係的查表方法不同，Hermite-LUT 將 GELU 函數切分為多個區間，並在每個區間中儲存端點函數值與一階導數。Prover 對每個 GELU input 進行量化與區間分解後，在電路外計算對應的 Hermite interpolation output；Halo2 電路則負責驗證該 output 是否符合固定 lookup table 中的區間參數與插值約束。

換言之，本研究的目標不是在零知識電路內精確重建 GELU 的計算，而是在可接受誤差範圍內，提供一個可被電路驗證的 GELU 近似方法。此設計的關鍵在於將複雜的超越函數計算移至電路外，並在電路中只保留可由 lookup argument、range check、加法、乘法與 quotient-remainder relation 表示的驗證條件。

本研究希望透過此方法說明：在相同或相近 table budget 下，Hermite-LUT 是否能取得較低的 function-level approximation error；在模型層級上，Hermite-LUT approximation 是否能維持 GPT-2 推論結果的穩定性；在 Halo2 電路實作中，table budget 與 circuit layout 又如何影響 proving cost。

## 1.5 研究貢獻

本研究的主要貢獻可整理如下。

第一，本研究提出一種適用於 GELU activation 的 Hermite-LUT 近似驗證方法。Hermite-LUT 可視為一種 piecewise parametric lookup table：與直接儲存所有量化 input-output pairs 的 lookup 方法不同，本方法將 GELU 輸入範圍切分為多個區間，並在每個區間中儲存 cubic Hermite interpolation 所需的端點函數值與一階導數。透過此設計，lookup table 儲存的是區間參數，而非每個可能輸入的輸出，使表格 rows 主要由區間數量決定。

第二，本研究設計並實作對應的 Halo2 驗證電路。此電路不直接計算 GELU 函數，而是驗證 prover 使用的區間參數是否來自固定的 lookup table，輸入是否被分解到正確區間，以及輸出是否符合該區間的 fixed-point Hermite interpolation relation。透過此設計，GELU approximation 的驗證可被轉換為 lookup、range check 與有限域算術約束。

第三，本研究從 approximation quality、GPT-2 推論結果與 ZK proving cost 三個層面評估 Hermite-LUT 方法。Function-level 實驗分析不同 table budget 下的 GELU approximation error；GPT-2 實驗觀察將模型中的 GELU 替換為 approximation GELU 後，推論結果是否仍能維持穩定；proving cost 實驗則分析不同 table budget 與 circuit layout 設定對 circuit rows、proving time 與 proof size 的影響。此外，本文以 ZKTorch-style approximation 作為主要參考對照，初步討論 Hermite-LUT 在相近 table rows 下的 accuracy-cost trade-off。

## 1.6 論文架構

本論文後續章節安排如下。第二章介紹本研究所需背景知識，包含 zero-knowledge proof、ZKML、Halo2、lookup argument、fixed-point quantization、GELU activation function、cubic Hermite interpolation 與 quotient-remainder relation。

第三章說明本研究提出的 Hermite-LUT GELU 驗證方法。Hermite-LUT 可視為一種基於 cubic Hermite interpolation 的 piecewise parametric lookup table design。與直接儲存所有 input-output pairs 的 lookup table 不同，本方法在每個區間中儲存 Hermite interpolation 所需的端點函數值與一階導數，並透過 Halo2 電路驗證 input quantization、interval decomposition、fixed-point interpolation relation 與 lookup constraints。本章也說明 witness generation 與 row packing design。

第四章呈現實驗設計與結果，包含 exact-erf GELU baseline 設定、GELU approximation error、替換 GPT-2 中 GELU 後對推論結果的影響、與 ZKTorch-style approximation 的比較、不同 Hermite-LUT table budget 的精度分析，以及 Halo2 circuit layout 對 proving performance 的影響。

第五章討論本方法的特性與限制，包含 approximation accuracy、table size 定義、Halo2 circuit cost、row packing trade-off、與 ZKTorch-style 方法比較時的限制，以及擴展到完整模型驗證時可能遇到的挑戰。

第六章總結本研究成果，並提出未來可能的延伸方向，包含完整模型推論驗證、其他 activation functions 的應用、adaptive interval design、bit-level table size 分析，以及更完整的 accuracy-cost comparison。

# 第 2 章 Preliminaries

本章介紹本研究所需的背景知識。由於本文提出的 Hermite-LUT 方法結合 Zero-Knowledge Machine Learning（ZKML）、Halo2 電路設計、lookup argument、fixed-point quantization、GELU activation function、cubic Hermite interpolation 與 quotient-remainder relation，因此本章將依序說明這些概念，作為第三章方法設計的基礎。

本章的目標不是完整介紹所有零知識證明或神經網路理論，而是聚焦於後續章節會直接使用到的概念：為什麼 ZKML 中的非線性層較難處理、lookup table 如何用於非線性函數驗證、fixed-point arithmetic 如何將實數運算轉成電路可檢查的整數關係，以及 cubic Hermite interpolation 如何用較少的區間參數近似平滑函數。

## 2.1 Zero-Knowledge Machine Learning

Zero-Knowledge Proof（ZKP）是一種密碼學技術，使 prover 可以向 verifier 證明某個敘述為真，同時不揭露該敘述背後的私密資訊。一般而言，一個零知識證明系統需要滿足 completeness、soundness 與 zero-knowledge。Completeness 表示若 prover 確實擁有正確 witness，verifier 應接受該證明；soundness 表示若敘述為假，惡意 prover 難以產生可被接受的證明；zero-knowledge 則表示 verifier 除了知道敘述為真之外，不會獲得 witness 的額外資訊。

Zero-Knowledge Machine Learning（ZKML）是將零知識證明應用於機器學習模型的研究方向。在推論驗證的情境中，prover 需要證明某個模型推論過程被正確執行，而 verifier 只需驗證 proof，不必重新執行完整模型，也不一定需要知道模型參數、輸入資料或中間運算值。

一個神經網路模型通常可視為多層函數組合。若以簡化形式表示，模型推論可寫為：

$$
y = f_L(f_{L-1}(\cdots f_1(x))).
$$

其中，$x$ 為模型輸入，$y$ 為模型輸出，$f_i$ 表示第 $i$ 層的運算。若要在零知識證明系統中驗證此推論過程，需要將每一層運算轉換為電路約束，使 verifier 能確認 prover 提供的中間值與輸出值符合模型計算規則。

對於線性層，例如 fully connected layer 或 convolution layer，其核心運算主要由乘法與加法組成，因此較容易表示為有限域上的 arithmetic constraints。相比之下，非線性 activation function 可能涉及比較、指數函數、雙曲函數或其他超越函數。這些運算並非有限域中的原生運算，若直接在電路中表示，可能造成大量 constraints 與較高的 proving cost。因此，非線性層通常需要透過近似、lookup table 或其他 ZK-friendly 的表示方式處理。

本研究聚焦於 ZKML 推論驗證中的 GELU activation function，目標是將其轉換為可由 Halo2 電路驗證的 lookup 與 fixed-point interpolation relation。

## 2.2 Halo2 與 Lookup Argument

Halo2 是一種基於 Plonkish arithmetization 的零知識證明框架。在 Halo2 中，計算過程會被表示為由 rows 與 columns 組成的表格。每個 cell 儲存有限域中的一個值，電路設計者透過設定 constraints 來限制這些 values 之間必須滿足的關係。

Halo2 電路中的 columns 通常可分為三類：advice columns、fixed columns 與 instance columns。Advice columns 用於放置 prover 提供的 witness，例如本研究中的 activation input、interval index、offset、Hermite 參數、approximation output 與 remainder 等。Fixed columns 用於放置電路中固定不變的資料，例如 selector、fixed lookup table 或 range table。Instance columns 則用於放置 public input 或 public output，使 verifier 可以確認 proof 與特定公開值相符。

在 Halo2 電路中，rows 數量與 proving domain size 密切相關。通常以參數 $k$ 表示 domain size，其可用 rows 數量約為 $2^k$。若 witness rows、lookup table rows 或 range table rows 增加，可能需要提高 $k$，進而增加 proving time 或 memory usage。因此，本研究在後續實驗中會觀察 table rows、witness rows、required rows、$k$、proof size、proving time 與 verification time 等指標。

Lookup argument 是 Halo2 中常用的技術之一，其目標是驗證某個值或一組 values 是否存在於預先定義的表格中。對於難以直接在電路中計算的函數，可以先將合法輸入與輸出關係預先存入 lookup table，電路中再檢查 prover 提供的 witness 是否存在於該表格中。

最直接的 activation lookup 方法是建立 input-output table：

$$
(x_q, y_q),
$$

其中，$x_q$ 是量化後 input，$y_q$ 是量化後 output。電路只需檢查 prover 提供的 $(x_q, y_q)$ 是否存在於固定表格中，即可驗證 output 的合法性。此方法概念簡單，但其 table rows 會隨著量化輸入空間增加。當輸入範圍較大或量化精度提高時，所有可能的 $x_q$ 數量可能快速成長，造成 lookup table 過大。

除了函數查表之外，lookup table 也常用於 range check。例如，若某個值必須落在 $0$ 到 $s-1$ 之間，則可以建立一張 range table，包含所有合法值：

$$
0,1,2,\ldots,s-1.
$$

電路透過 lookup 檢查該值是否存在於 range table 中，即可驗證其範圍合法性。

在本研究中，lookup argument 主要有兩種用途。第一種是 Hermite parameter lookup，用於驗證 prover 提供的 interval index 與 Hermite 參數是否存在於 fixed Hermite table 中。第二種是 range check lookup，用於驗證 offset 與 remainder decomposition digits 是否位於合法範圍內。

## 2.3 Fixed-Point Quantization

神經網路推論通常使用浮點數運算，例如 FP32 或 FP16。然而，零知識電路通常運作於有限域中，其原生運算為有限域元素上的加法與乘法。有限域中沒有一般意義下的小數點或浮點數格式，因此若要在電路中驗證神經網路推論，需要先將浮點數轉換為整數或 fixed-point representation。

Fixed-point quantization 的基本想法是使用 scale factor 將實數轉換為整數。給定實數 $x$ 與 scale factor $S$，可將其量化為：

$$
x_q = \mathrm{round}(x \cdot S).
$$

其中，$x_q$ 為整數表示。若需要近似還原實數，則可使用：

$$
x \approx \frac{x_q}{S}.
$$

Scale factor 的大小會影響 fixed-point 表示的精度。較大的 scale factor 可以保留更多小數資訊，降低 rounding error；但同時也會使整數值變大，增加 range check、overflow control 或除法縮放處理的複雜度。因此，fixed-point scale 的選擇需要在精度與電路成本之間取得平衡。

Fixed-point multiplication 也需要特別處理 scale。若有兩個實數 $a$ 與 $b$，分別量化為：

$$
a_q = \mathrm{round}(aS), \quad b_q = \mathrm{round}(bS),
$$

則兩者相乘後會得到：

$$
a_q b_q \approx abS^2.
$$

若希望結果仍以 scale $S$ 表示，通常需要除以 $S$：

$$
(ab)_q \approx \frac{a_q b_q}{S}.
$$

在一般程式中，這可以透過整數除法完成；但在零知識電路中，整數除法需要被轉換為可驗證的加法、乘法與 range check。本研究的 Hermite interpolation 也涉及 polynomial evaluation 與 fixed-point scaling，因此需要使用 quotient-remainder relation 驗證整數化除法結果。

在本研究中，fixed-point quantization 會用於三個層面。第一，GELU input 會先被量化並加上 bias，使其落在非負整數範圍，方便 interval decomposition 與 range check。第二，Hermite table 中的端點函數值與一階導數會被轉換為 fixed-point integers。第三，Hermite interpolation 的整數化結果會透過 quotient-remainder relation 驗證其除法與縮放結果。

## 2.4 GELU Activation Function

Gaussian Error Linear Unit（GELU）是 Transformer 模型中常見的 activation function。GELU 的直觀概念是根據輸入值與 Gaussian distribution 的關係，對輸入進行平滑的非線性調整。與 ReLU 直接將負值截斷為零不同，GELU 對負值區域採用較平滑的衰減，因此常被用於 Transformer-based models。

GELU 的標準形式可寫為：

$$
\mathrm{GELU}(x) = x \Phi(x),
$$

其中，$\Phi(x)$ 為 standard normal distribution 的 cumulative distribution function。由於 $\Phi(x)$ 可透過 error function 表示，因此 GELU 也常寫成 exact-erf 形式：

$$
\mathrm{GELU}_{erf}(x)=
\frac{1}{2}x
\left(
1 + \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right)
\right).
$$

實務上，許多模型或深度學習框架也會使用 tanh-based approximation 來計算 GELU。tanh-approx GELU 常見形式為：

$$
\mathrm{GELU}_{tanh}(x)=
\frac{1}{2}x
\left(
1 +
\tanh\left(
\sqrt{\frac{2}{\pi}}
\left(
x + 0.044715x^3
\right)
\right)
\right).
$$

GPT-2 原生實作通常採用 tanh-approx GELU。然而，本研究主要比較對象 ZKTorch-style GELU approximation 以 exact-erf GELU 為基準。為避免實驗結果同時混入 GELU 版本差異與 approximation method 差異，本文後續主要比較統一採用 exact-erf GELU 作為 baseline activation。GPT-2 原生 tanh-approx GELU 與 exact-erf GELU 的差異則作為前置分析，用於說明 baseline 設定的必要性。

在 ZKML 中，GELU 的困難點在於 erf 或 tanh 皆不是有限域中的原生運算。若直接在電路中精確計算，會造成大量 constraints。本研究因此不在電路中直接計算 GELU，而是以 cubic Hermite interpolation 建立 approximation，並由 Halo2 電路驗證該 approximation output 是否符合 fixed lookup table 與 interpolation relation。

## 2.5 Cubic Hermite Interpolation

分段近似是一種常見的函數近似方法。其基本想法是將輸入範圍切分為多個較小區間，並在每個區間內使用較簡單的函數近似原始函數。例如，可以使用分段常數、分段線性、多項式或 spline 類方法近似複雜函數。

Cubic Hermite interpolation 是一種使用端點函數值與端點一階導數進行插值的方法。對於某個區間 $[x_i, x_{i+1}]$，令：

$$
v_l = f(x_i), \quad m_l = f'(x_i),
$$

$$
v_r = f(x_{i+1}), \quad m_r = f'(x_{i+1}).
$$

對於區間內任一點 $x$，可先將其正規化為：

$$
t = \frac{x - x_i}{x_{i+1} - x_i},
$$

其中 $t \in [0,1]$。Cubic Hermite interpolation 可表示為：

$$
H(t)=
h_{00}(t)v_l
+
h_{10}(t)(x_{i+1}-x_i)m_l
+
h_{01}(t)v_r
+
h_{11}(t)(x_{i+1}-x_i)m_r
$$

其中，四個 Hermite basis functions 為：

$$
h_{00}(t) = 2t^3 - 3t^2 + 1,
$$

$$
h_{10}(t) = t^3 - 2t^2 + t,
$$

$$
h_{01}(t) = -2t^3 + 3t^2,
$$

$$
h_{11}(t) = t^3 - t^2.
$$

導數項乘上區間長度 $(x_{i+1}-x_i)$，是為了將端點導數轉換為該區間尺度下的變化量。此點對本研究的 fixed-point 實作相當重要，因為電路中的整數化公式必須與標準 Hermite interpolation 的尺度一致。後續第三章將說明本研究如何透過 fixed-point scale 設計，使導數項與區間長度的效果被正確反映在整數化 interpolation relation 中。

Hermite interpolation 適合本研究的原因在於 GELU 是平滑函數，且具有連續的一階導數。相較於只使用端點函數值的分段線性插值，Hermite interpolation 也使用端點斜率資訊，因此能更好地描述區間內的局部函數變化。對 lookup table 設計而言，這代表每個區間只需儲存：

$$
(\mathrm{index}, v_l, m_l, v_r, m_r),
$$

而不需要儲存區間內所有可能 input-output pairs。此設計即為本文 Hermite-LUT 方法的基礎。

## 2.6 Quotient-Remainder Relation

在 fixed-point arithmetic 中，乘法與 polynomial evaluation 經常會使 scale factor 增加。若要將結果縮放回指定 scale，通常需要進行整數除法。然而，零知識電路不適合直接執行一般程式語意下的整數除法，因此需要將除法轉換為可驗證的等式與 range check。

給定 numerator $n$ 與 divisor $d$，整數除法可表示為：

$$
n = qd + r,
$$

其中，$q$ 為 quotient，$r$ 為 remainder。為了使 $q$ 與 $r$ 對應到合法的整數除法結果，還需要限制：

$$
0 \leq r < d.
$$

僅檢查 $n = qd + r$ 並不足夠，因為若不限制 remainder 範圍，prover 可能使用不同的 $q$ 與 $r$ 組合滿足同一個等式。透過額外檢查 $0 \leq r < d$，電路才能確保 quotient-remainder relation 具有整數除法的語意。

在 Halo2 中，remainder 的範圍檢查通常可透過 lookup-based range check 完成。例如，若 divisor 為 $d$，則可建立包含 $0$ 到 $d-1$ 的 range table，並透過 lookup 檢查 remainder 是否存在於該表中。

在本研究的 Hermite-LUT 電路中，fixed-point Hermite interpolation 會產生整數化 numerator $N$。電路需要驗證 approximation output $y_q$ 與 remainder $r$ 是否滿足：

$$
N = y_q \cdot s^4 + r,
$$

其中 $s$ 表示量化後的 interval size。此式可視為本研究中的 quotient-remainder relation，$y_q$ 對應到整數除法的 quotient，也就是量化後的 approximation output；$r$ 則為 remainder。Remainder 的合法範圍與 range check 細節將於第三章說明。

## 2.7 小結

本章介紹了本研究所需的背景知識。ZKML 的目標是在不洩漏隱私資訊的情況下驗證機器學習推論結果，而 Halo2 提供了以 rows、columns、custom constraints 與 lookup argument 表示計算約束的方式。由於神經網路中的非線性 activation function 難以直接在有限域電路中計算，因此常需要使用 fixed-point quantization、lookup table 或分段近似方法。

本研究聚焦於 GELU activation，並以 exact-erf GELU 作為主要 baseline activation。由於 GPT-2 原生 tanh-approx GELU 與 exact-erf GELU 本身存在函數差異，本文後續主要比較統一使用 exact-erf GELU，以避免 baseline 混淆。另一方面，cubic Hermite interpolation 能利用端點函數值與一階導數，在較少區間下近似平滑函數，因此適合用於建立 Hermite-LUT。最後，quotient-remainder relation 提供了一種在有限域電路中驗證 fixed-point scaling 與整數除法結果的方式。

下一章將基於本章介紹的概念，說明本研究提出的 Hermite-LUT GELU 驗證方法，包含 lookup table 建構、input quantization、interval decomposition、fixed-point interpolation verification、Halo2 circuit constraints、witness generation 與 row packing design。

# 第 3 章 Proposed Method
<!-- TODO: 第三章補充 Hermite-LUT 參數定義：
- budget = interval 數 = Hermite parameter table rows
- step size = 實數 input range / budget
- quantized interval size s 的定義
- input scale S_in 與 s 的關係
- input range [-64,64] 為何需要預先固定
- range table rows 與 offset / remainder range check 的關係 -->
## 3.1 方法總覽

本章介紹本研究提出的 Hermite-LUT GELU 驗證方法。此方法的核心想法是：不在零知識電路中直接計算 GELU 函數，而是將其分段，並在每個區間中以 cubic Hermite interpolation 近似該函數。Prover 在電路外計算近似結果，Halo2 電路則驗證該結果是否由固定 lookup table 中的合法區間參數與正確插值關係產生。

傳統 lookup-based activation verification 可能需要儲存大量 input-output pairs。當輸入範圍較大或量化精度提高時，所有可能的量化輸入數量會增加，使 lookup table rows 快速成長。相比之下，本研究的 lookup table 不儲存每個可能輸入的輸出，而是對每個區間儲存 Hermite interpolation 所需的參數，包括區間 index、左端點函數值、左端點一階導數、右端點函數值與右端點一階導數。對於落在該區間內的任意 input，電路利用 prover 提供的 offset 與 lookup 得到的 Hermite 參數，驗證其近似 output 是否符合 interpolation relation。

本研究主要以 exact-erf GELU 作為 target activation function。雖然 GPT-2 原生實作通常採用 tanh-approx GELU，但本研究的主要比較對象採用 exact-erf GELU，因此後續方法與實驗主要使用 exact-erf GELU 作為共同 baseline，以避免 GELU 版本差異影響方法比較。

整體流程可分為三個階段。第一階段為 preprocessing，系統根據指定的 GELU 形式、輸入範圍、interval size 與 fixed-point scale 建立 Hermite lookup table。第二階段為 witness generation，prover 將每個 GELU input 量化後分解為 interval index 與 offset，並依據 Hermite interpolation 計算 approximation output 與 remainder。第三階段為 circuit verification，Halo2 電路透過 lookup argument、range check 與算術約束驗證 witness 的合法性。

## 3.2 驗證目標與系統設定

本研究的目標是在零知識電路中驗證 GELU approximation output 的正確性。給定量化後的 GELU input $x_q$，prover 宣稱其對應的近似輸出為 $y_q$。電路需要驗證 $y_q$ 並非任意值，而是由固定 Hermite lookup table 中的合法區間參數，以及該區間內的 Hermite interpolation relation 所產生。

本研究假設 Hermite lookup table 為公開且固定的表格，可在 circuit setup 階段作為 fixed table 載入。此表格由 target GELU function、輸入範圍、interval size 與 fixed-point scale 預先產生，不由 prover 任意決定。Prover 的 witness 包含每個 activation input 的量化值、區間 index、offset、查表後的 Hermite 參數、近似輸出，以及用於整數除法檢查的 remainder 相關值。Verifier 不需要重新計算 GELU 函數，只需驗證 proof，即可確認 prover 提供的 approximation output 符合電路約束。

目前本研究聚焦於單一 GELU activation layer 的驗證，因此在實驗設定中，activation input 與 output 可以作為 public input / output 進行檢查。若未來擴展至完整模型推論驗證，這些中間 activation values 可以作為 witness，不一定需要公開。

## 3.3 Running Example

為了說明本研究方法的整體流程，本節使用一個簡化的 running example。此例僅用於說明方法概念，實際實驗中使用的 input range、interval size、fixed-point scale 與 table budget 將於第四章說明。

假設量化後的 interval size 為 10，且某個  input 經過量化與 bias 平移後得到：

$$
x_q = 37 .
$$

此時 prover 可將 $x_q$ 分解為：

$$
37 = 3 \times 10 + 7 .
$$

因此，該 input 對應的 interval index 為 3，offset 為 7。電路需檢查 offset 是否位於合法範圍內：

$$
0 \leq 7 < 10 .
$$

接著，prover 需提供 index = 3 對應的 Hermite 參數 $(v_l, m_l, v_r, m_r)$。Halo2 電路會透過 lookup membership check 驗證：

$$
(3, v_l, m_l, v_r, m_r)
$$

是否存在於 fixed Hermite lookup table 中。若該 tuple 不存在，或 index 與參數不匹配，則驗證無法通過。

最後，prover 依據 offset 與 Hermite 參數計算 approximation output $y_q$，並提供 remainder $r$。電路不直接計算 exact-erf GELU，而是檢查整數化後的 Hermite interpolation relation 是否成立。透過此例可以看出，本研究方法將 GELU 驗證拆成「區間定位」、「參數查表」與「插值關係驗證」三個主要步驟。

## 3.4 Hermite Lookup Table 建構

本研究首先在電路外建立 Hermite lookup table。給定目標 activation function $f(x)$，本文主要設定為 exact-erf GELU。系統將輸入範圍切分為多個等長區間，每個區間以 index 標記，並儲存該區間左右端點的函數值與一階導數。

對於第 $i$ 個區間，其左端點與右端點分別為 $x_i$ 與 $x_{i+1}$。lookup table 中儲存的資料可表示為：

$$
(i, v_l, m_l, v_r, m_r)
$$

其中，$v_l = f(x_i)$ 為左端點函數值，$m_l = f'(x_i)$ 為左端點一階導數，$v_r = f(x_{i+1})$ 為右端點函數值，$m_r = f'(x_{i+1})$ 為右端點一階導數。這些值會先在電路外以浮點數計算，再依據指定 scale 轉換為 fixed-point integer，供 Halo2 電路使用。

此設計與直接儲存 input-output pair 的 lookup table 差異在於，表格大小主要由區間數量決定，而非由所有可能的量化輸入數量決定。當區間內有許多可能 offset 時，這些 offset 不需要各自佔用 lookup table row，而是共用同一組 Hermite 參數，並由電路中的 interpolation constraint 驗證對應 output。

## 3.5 Input Quantization 與 Interval Decomposition

本節說明如何將浮點數 GELU input 轉換為電路可處理的 fixed-point integer，並進一步分解為 interval index 與 offset。此步驟是連結  input、Hermite lookup table 與 interpolation constraint 的關鍵。

在 witness generation 階段，prover 首先將浮點數輸入 $x$ 量化為整數。設輸入量化倍率為 $S_{in}$，並使用 bias $B$ 將可能包含負值的輸入範圍平移到非負整數區間，則量化後的輸入可表示為：

$$
x_q = \mathrm{round}(x \cdot S_{in}) + B .
$$

其中，$x_q$ 為電路中使用的量化輸入值。由於 GELU input 可能包含負值，若直接對量化後的輸入進行區間分解，可能會遇到負的 index 或負的 offset，使電路設計變得較複雜。因此，本研究加入 bias $B$，將原本可能包含負值的輸入範圍整體平移到非負整數範圍。

接著，系統依據量化後的 interval size 將 $x_q$ 分解為 index 與 offset。其關係可表示為：

$$
x_q = \mathrm{index} \cdot \mathrm{interval\_size} + \mathrm{offset}.
$$

其中，index 表示輸入落在哪一個 Hermite 區間，offset 表示輸入在該區間內的偏移量。為了確保 offset 位於區間內，電路需要驗證：

$$
0 \leq \mathrm{offset} < \mathrm{interval\_size}.
$$

Index 的合法性由 Hermite lookup table membership check 保證。對於每個合法區間，fixed Hermite lookup table 中會儲存：

$$
(\mathrm{index}, v_l, m_l, v_r, m_r).
$$

Halo2 電路會檢查 prover 提供的 $(\mathrm{index}, v_l, m_l, v_r, m_r)$ 是否存在於 fixed lookup table 中。若 index 不存在於表格中，或參數與該 index 不匹配，則 lookup membership check 將無法通過。

綜合而言，本節的 interval decomposition 包含三個主要檢查。第一，量化輸入 $x_q$ 必須能被正確分解為 $\mathrm{index} \cdot \mathrm{interval\_size} + \mathrm{offset}$。第二，offset 必須滿足 $0 \leq \mathrm{offset} < \mathrm{interval\_size}$。第三，index 與其對應的 Hermite 參數必須存在於 fixed lookup table 中。透過這些約束，電路可以確認 prover 使用的區間確實對應到該 input，避免 prover 對某個輸入套用錯誤區間的 Hermite 參數。

## 3.6 Fixed-Point Hermite Interpolation Verification

本節說明本研究如何將 cubic Hermite interpolation 轉換為 Halo2 電路可驗證的 fixed-point integer relation。此步驟的目標是讓電路不需要直接處理浮點數、實數除法或 GELU 中的 erf 函數，而是透過整數多項式關係驗證 prover 提供的 approximation output 是否正確。

在實數域中，cubic Hermite interpolation 會使用區間左右端點的函數值與一階導數來近似區間內的函數值。對於區間 $[x_i, x_{i+1}]$，令左右端點函數值與導數分別為 $v_l, m_l, v_r, m_r$。若該輸入在量化後區間中的 offset 為 $\mathrm{offset}$，且量化後的 interval size 為 $s$，則可令：

$$
t = \frac{\mathrm{offset}}{s}.
$$

標準 Hermite interpolation 的 basis functions 已於第二章介紹；本章重點在於如何將其轉換為 fixed-point integer relation。由於 $t$ 包含除法，而 Halo2 電路不適合直接處理實數除法，本研究將 Hermite interpolation 展開後清除分母，得到整數化 numerator，記為 $N$。此 $N$ 由 $\mathrm{offset}$、$s$ 與 lookup 得到的 Hermite 參數共同決定。電路會根據 witness 中的 offset 與查表得到的 Hermite 參數約束 $N$，因此 $N$ 不能由 prover 任意指定。

在本研究實作中，整數化後的除法關係可表示為：

$$
N = y_q \cdot s^4 + r .
$$

其中，$y_q$ 為量化後的 approximation output，也可視為整數除法關係中的 quotient；$r$ 為對應的 remainder。也就是說，電路不直接驗證浮點形式的 $H(t)$，而是驗證 prover 提供的 $y_q$ 與 $r$ 是否能和整數化 Hermite numerator $N$ 滿足上述 quotient-remainder relation。

需要注意的是，Hermite lookup table 中的函數值與導數皆會轉換為 fixed-point integer。標準 Hermite 公式中的導數項需要乘上實數區間長度；本研究在 fixed-point 實作中透過導數項的 scale factor 設計，使整數化公式與標準 Hermite 形式保持一致。此部分的完整 scaling 推導將於後續版本補充。

為了使 quotient-remainder relation 合法，remainder 需滿足：

$$
0 \leq r < s^4 .
$$

Remainder 的範圍檢查可透過 range check 完成。若 $N = y_q \cdot s^4 + r$ 成立，且 $r$ 位於合法範圍內，則可確認 $y_q$ 是由該區間的 fixed-point Hermite interpolation 所得到的合法 approximation output。

## 3.7 Halo2 Circuit Constraints

本研究在 Halo2 中實作對應的驗證電路。對每個 GELU activation input，電路主要檢查以下約束。

| 檢查項目 | 電路檢查內容 | 目的 |
|---|---|---|
| Hermite parameter lookup | 檢查 $(\mathrm{index}, v_l, m_l, v_r, m_r)$ 是否存在於 fixed Hermite lookup table | 防止 prover 任意指定區間參數 |
| Input decomposition | 檢查 $x_q = \mathrm{index} \cdot \mathrm{interval\_size} + \mathrm{offset}$ | 確認 input 與 index / offset 一致 |
| Offset range check | 檢查 $0 \leq \mathrm{offset} < \mathrm{interval\_size}$ | 確認 input 確實落在該區間內 |
| Hermite relation | 檢查 $N = y_q \cdot s^4 + r$ | 確認 output 由整數化 Hermite relation 產生 |
| Remainder range check | 檢查 $0 \leq r < s^4$ | 確認 quotient-remainder relation 合法 |
| Public input / output binding | 在單層驗證設定中綁定指定的 $x_q$ 與 $y_q$ | 使 verifier 能確認 proof 對應到指定輸入與輸出 |

其中，remainder range check 的實作可將 $r$ 拆解為多個較小的 digits，並使用 range table 檢查每個 digit 是否位於合法範圍內。本文目前先說明此設計概念；更完整的 remainder decomposition constraint 將於後續版本補充。

透過上述約束，電路不需要直接計算 exact-erf GELU，而是驗證 prover 提供的 output 是否符合固定 Hermite lookup table 與 fixed-point interpolation relation。因此，verifier 接受 proof 時，代表該 activation output 符合本研究定義的 Hermite-LUT approximation。

## 3.8 Witness Generation

對於每個 GELU activation input，prover 需產生一組 witness 供電路驗證。該 witness 至少包含以下資訊：

$$
(x_q, \mathrm{index}, \mathrm{offset}, v_l, m_l, v_r, m_r, y_q, r)
$$

其中，$x_q$ 為量化後的 input，index 為區間索引，offset 為區間內偏移量，$(v_l, m_l, v_r, m_r)$ 為對應區間的 Hermite 參數，$y_q$ 為量化後的 approximation output，$r$ 則為整數化除法關係中的 remainder。實作中亦會提供 remainder decomposition 所需的 digits，用於 range check。此部分將於後續版本補充更完整的 constraint 說明。

需要注意的是，Hermite 參數雖然出現在 witness 中，但 prover 不能任意指定其值。電路會透過 lookup argument 檢查 $(\mathrm{index}, v_l, m_l, v_r, m_r)$ 是否存在於 fixed table 中。因此，這些 witness 的作用是讓 prover 指出使用哪一列 lookup table，而不是讓 prover 自行決定該區間的函數形狀。

Witness generation 的流程可整理如下。首先，prover 將浮點 activation input 量化為 fixed-point integer。接著，依據輸入所在位置計算 interval index 與 offset。然後，prover 在 witness 中填入對應的 Hermite 參數，並由 lookup check 確認其合法性。最後，prover 計算整數化 Hermite interpolation output 與 remainder，使電路能以乘法與加法約束驗證除法結果。

## 3.9 Row Packing 與成本分析

若每個 GELU activation input 都使用一列 witness row，則大量 activation inputs 會使 Halo2 circuit rows 快速增加。為降低 witness rows，本研究進一步設計 row packing 策略，將多個 activation witness packing 到同一列中的不同欄位組。

Row packing 的基本想法是以增加 circuit width 換取 rows 的下降。例如，packed2 表示每列處理兩個 activation witness，packed4 表示每列處理四個 activation witness。透過此方式，witness rows 可隨 packing factor 提高而下降，進而可能降低 Halo2 的 $k$ 值與 proving domain size。

然而，row packing 並非越大越好。當 packing factor 增加時，電路通常需要更多 advice columns、lookup expressions 或 commitments。雖然 rows 可能下降，但 proof size 或 proving time 可能回升。此外，若 lookup table rows 或 range table rows 本身已經大於 packed witness rows，則 circuit $k$ 可能被 table size 卡住，進一步提高 packing factor 也無法繼續降低 $k$。

本研究方法的主要優勢在於將 GELU 的複雜非線性計算轉換為 fixed table lookup、interval decomposition、range check 與 fixed-point interpolation relation。由於 lookup table 只需儲存每個區間的 Hermite 參數，而非所有可能的 input-output pairs，因此在相同輸入範圍下，Hermite parameter table rows 主要由區間數量決定，而不是由所有量化輸入數量決定。

不過，本方法也有其限制。首先，Hermite-LUT approximation 仍然是近似方法，因此需要透過 approximation error 與模型層級推論結果 評估其對模型輸出的影響。其次，本研究目前的 table size 主要以 lookup table rows 作為比較單位，尚未納入欄位 bit-width 或實際 memory bytes 的完整分析。第三，本研究目前主要針對 GELU activation 進行單層驗證；若要擴展到完整 GPT-2 推論電路，仍需進一步整合線性層、模型參數承諾、資料流檢查與多層 activation 的 proof composition。

# 第 4 章 Experiments

本章評估本研究提出的 Hermite-LUT GELU 驗證方法，並聚焦於此方法在 ZKML 非線性層驗證中的 accuracy-cost trade-off。為了使 Hermite-LUT 與 ZKTorch-style approximation 的比較基準一致，本章所有主要實驗皆採用 exact-erf GELU 作為 baseline activation。

本章主要回答三個問題。第一，若要求 approximation GELU 替換 GPT-2 中的 GELU 後不明顯影響模型推論結果，Hermite-LUT 與 ZKTorch-style approximation 各自需要多少 table rows 與 proving cost。第二，在 worst-case GELU input range 下，Hermite-LUT 與 ZKTorch-style approximation 的 approximation error 與 cost 有何差異。第三，若以 ZKTorch-style 在 worst-case setting 下所需的 32768 rows 作為共同基準，Hermite-LUT 在相同 table rows 下可達到多少 approximation accuracy，而 ZKTorch-style 若要匹配此 accuracy 又需要多大的量化設定與 cost。

<!-- REVIEW: 感覺還要加上我跑實驗的環境設定 -->
## 4.1 實驗目標與章節安排

本章實驗分為三個主要部分。模型推論實驗使用 WikiText-2 與 LAMBADA 作為 evaluation datasets；其中，WikiText-2 也用於觀察 GPT-2 在實際推論過程中，各 GELU layers 可能出現的 activation input range。

第一個實驗比較 Hermite-LUT 與 ZKTorch-style approximation 達到 GPT-2 推論穩定標準時所需的 table rows 與 proving cost。此實驗的目的不是證明 approximation GELU 能改善 GPT-2，而是確認在模型推論結果沒有明顯退化的前提下，不同 approximation methods 所需的表格大小與驗證成本差異。

第二個實驗使用 WikiText-2 中觀察到的 worst-case GELU input 作為測試資料，並在此 setting 下比較 Hermite-LUT 與 ZKTorch-style approximation 的 approximation error 與 cost。由於 ZK lookup table 通常需要在 proving 前預先建立，因此 table size 需要能涵蓋實際推論中可能出現的 activation input range。Worst-case input 的選取方式將於 4.2.3 節進一步說明。

第三個實驗以 32768 table rows 作為共同基準。此基準來自 ZKTorch-style 在 worst-case input range 下需要約 32768 rows 才能涵蓋該 range 的設定。本文將先測量 Hermite-LUT 在 32768 rows 下的 approximation accuracy，再進一步討論 ZKTorch-style 若要匹配此 accuracy，可能需要將量化參數提高到何種設定，以及對 table rows 與 proving cost 造成什麼影響。

最後，本章補充分析 Halo2 circuit layout 對 proving cost 的影響，用於說明 witness rows、$k$、proof size 與 proving time 之間的 trade-off。

## 4.2 實驗設定

### 4.2.1 Baseline Activation Function

GPT-2 原生實作通常採用 tanh-approx GELU。然而，本文主要比較對象 ZKTorch-style approximation 以 exact-erf GELU 為基準。若直接使用 GPT-2 原生 tanh-approx GELU 作為 baseline，實驗結果會同時包含 GELU 版本差異與 approximation method 差異，進而影響比較公平性。

因此，本文在主要實驗中將 GPT-2 的 GELU baseline 統一改為 exact-erf GELU，並將 Hermite-LUT 與 ZKTorch-style approximation 都與此 exact-erf baseline 進行比較。換言之，本文比較的重點是不同 approximation methods 相對於同一個 exact-erf GELU baseline 的差異，而不是 tanh-approx GELU 與 exact-erf GELU 本身的差異。

### 4.2.2 Model and Datasets

本文使用 GPT-2 作為主要模型，並將模型中的 GELU activation function 替換為不同 approximation methods 進行分析。模型推論實驗使用 WikiText-2 與 LAMBADA 兩個資料集。

WikiText-2 實驗使用 WikiText-2 raw test split，最大序列長度設定為 64。此設定下共產生 2185 筆 evaluation samples，其中 2179 筆 samples 可用於 NLL 與 perplexity 計算，總 next-token count 為 113711。

LAMBADA 實驗使用 validation split 中的 1000 筆資料，最大序列長度同樣設定為 64。此設定下共產生 1000 筆 evaluation samples，總 next-token count 為 62985。

表 4.1 為本章主要 GPT-2 推論實驗設定。

| Method        | Dataset    | Baseline Activation | Patched Activation           | Sample Count | Max Length |
| ------------- | ---------- | ------------------- | ---------------------------- | -----------: | ---------: |
| Hermite-LUT   | WikiText-2 | exact-erf GELU      | Hermite-LUT                  |         2185 |         64 |
| Hermite-LUT   | LAMBADA    | exact-erf GELU      | Hermite-LUT                  |         1000 |         64 |
| ZKTorch-style | WikiText-2 | exact-erf GELU      | ZKTorch-style quantized GELU |         2185 |         64 |
| ZKTorch-style | LAMBADA    | exact-erf GELU      | ZKTorch-style quantized GELU |         1000 |         64 |

### 4.2.3 Worst-Case GELU Input

除了完整 GPT-2 evaluation，本研究也從 WikiText-2 中選取 observed GELU input range 最大的 sample/layer 作為 worst-case input。選取流程如下：首先，本文將 WikiText-2 中的 prompts 輸入 GPT-2 進行推論，並記錄推論過程中所有 GELU layers 的 input values。接著，對每一個 sample 與每一個 GELU layer，計算該 layer input 的 observed range，也就是該 tensor 中最大值與最小值的差。最後，本文選出 observed input range 最大的 sample/layer 作為 worst-case GELU input。

本文選用 WikiText-2 raw test 中 sample index 120、GPT-2 GELU layer 2 作為 worst-case input。該 layer 的 GELU input tensor shape 為 [1, 64, 3072]，witness count 為 196608，observed input range 約為 [-36.8805, 62.8844]。

表 4.2 顯示 worst-case GELU input 的基本資訊。

| Field | Value |
|---|---:|
| Dataset | WikiText-2 raw test |
| Sample index | 120 |
| GPT-2 GELU layer | 2 |
| Token count | 64 |
| GELU input tensor shape | [1, 64, 3072] |
| Witness count | 196608 |
| Min input | -36.8805 |
| Max input | 62.8844 |
| Observed range | 99.7649 |

使用 worst-case input 的理由在於，ZK lookup table 通常需要在 proving 前預先建立，因此 table size 必須能涵蓋實際推論中可能出現的 activation input range。若 lookup table 只根據較小的 input range 建立，當模型推論中出現更大的 GELU input 時，該表格將無法完成驗證。因此，以 observed worst-case GELU input 進行比較，較能反映實際 ZK verification 中 table range 與 table rows 的需求。

### 4.2.4 不明顯影響 GPT-2 推論的定義

本文將「不明顯影響 GPT-2 推論結果」定義為 approximation GELU 替換後，模型輸出相較 exact-erf baseline 未出現明顯退化。此處的 exact-erf baseline 指的是將 GPT-2 原生 tanh-approx GELU 替換為 exact-erf GELU 後的模型；而 evaluated model 則是進一步將 GELU 替換為 Hermite-LUT 或 ZKTorch-style approximation 後的模型。

本文使用以下兩個指標作為主要判斷標準：

1. Perplexity 相較 exact-erf baseline 的相對變化率不超過 0.1%。
2. Last-token top-1 match rate 大於或等於 0.99。

Perplexity 用於觀察語言模型整體預測品質是否退化。若 approximation GELU 替換後的 perplexity 相較 exact-erf baseline 明顯上升，代表該 approximation 可能影響模型推論品質。Last-token top-1 match rate 則用於確認 approximation 後的模型與 exact-erf baseline 在最後一個 token 的主要預測是否一致。若一個 approximation method 同時滿足上述兩項條件，本文即視為該方法在 GPT-2 推論上未造成明顯影響。

此外，本文也輔助觀察 mean KL divergence、last-token KL divergence 與 top-k overlap。這些指標不作為主要通過標準，而是用於補充分析 approximation 後的模型輸出分佈是否接近 exact-erf baseline。

<!-- TODO: 之後要回去改第三章，很多參數定義沒講到 -->
### 4.2.5 Hermite-LUT 實驗設定

本文使用 budget 表示 Hermite-LUT 的主要 table scale。具體而言，budget 對應 Hermite parameter table 的 rows 數，也就是 GELU input range 被切分成多少個 intervals。例如，budget512 表示將指定 input range 切分為 512 個 intervals，並建立 512 rows 的 Hermite parameter table；budget8192 與 budget32768 則分別表示 8192 與 32768 個 intervals。在本文目前實驗設定中，range check table rows 也不超過該 budget，且三組設定皆與 budget 相同，因此 budget 可作為本章比較 Hermite-LUT table size 的主要指標。

本章實驗中的 Hermite-LUT input range 統一設定為 `[-64, 64]`。本文已對 WikiText-2 raw test split 與 LAMBADA validation split 中使用的 1000 筆 evaluation samples 執行 GPT-2 推論，並記錄各 GELU layers 的 input values。結果顯示，本章實驗所使用的 GELU input values 皆落在 `[-64, 64]` 範圍內；其中 4.2.3 節所述的 WikiText-2 sample 120、layer 2 為 observed input range 最大的 case，其 input range 約為 `[-36.8805, 62.8844]`。因此，`[-64, 64]` 可涵蓋本章 evaluation 中所有觀察到的 GELU input values，並保留整數邊界以方便 table construction。由於 ZK lookup table 通常需要在 proving 前預先建立，因此 input range 必須在實驗前固定。

Step size 表示實數 input range 中每個 interval 的寬度。若 input range 為 $[a,b]$，且 budget 為 $B$，則：

$$
\mathrm{step\ size} = \frac{b-a}{B}.
$$

在本文設定中，input range 固定為 $[-64,64]$，因此 $b-a=128$。例如，當 $B=512$ 時，step size 為 $128/512=0.25$。Budget 越大，step size 越小，Hermite-LUT 對 GELU 的分段近似越細；相對地，Hermite parameter table rows 也會增加。

在 fixed-point 電路中，每個實數 interval 會對應到量化後的 interval size，記為 $s$。Range table 用於檢查 offset 是否落在合法區間內，因此需包含 $0$ 到 $s-1$ 的所有可能 offset values。故在本文實驗設定中，range table rows 等於量化後的 interval size $s$。

表 4.3 顯示本文使用的 Hermite-LUT 實驗設定。

| Budget | Step Size | Input Scale $S_{in}$ | Quantized Interval Size $s$ | Input Range | Hermite Parameter Rows | Range Table Rows | Target Activation |
|---:|---:|---:|---:|---|---:|---:|---|
| 512 | 0.25 | 2048 | 512 | [-64, 64] | 512 | 512 | exact-erf GELU |
| 8192 | 0.015625 | 524288 | 8192 | [-64, 64] | 8192 | 8192 | exact-erf GELU |
| 32768 | 0.00390625 | 8388608 | 32768 | [-64, 64] | 32768 | 32768 | exact-erf GELU |

Budget512 主要用於實驗一，觀察在較小 table rows 下是否仍能維持 GPT-2 推論穩定。Budget8192 與 budget32768 則用於 worst-case input 與 same-accuracy comparison，分析 table budget 增加後 approximation error 與 proving cost 的變化。

<!-- TODO: 要在前面講到 zktorch 是甚麼東西，並且 cite -->
### 4.2.6 ZKTorch-style Baseline 與實驗資料產生方式

本文以 ZKTorch-style GELU approximation 作為主要比較對象，用於代表一類 quantized lookup-based GELU approximation 方法。由於本文同時分析 approximation method 對 GPT-2 推論結果的影響，以及其在 worst-case GELU input 下的 proving cost，因此本文分別使用兩種方式產生 ZKTorch-style baseline 數據。

首先，在 GPT-2 推論實驗中，本文先將 GPT-2 的 baseline activation 統一為 exact-erf GELU，再將模型中的 GELU activation function 替換為 ZKTorch-style quantized GELU。本文中的 `sf8` 表示 ZKTorch-style approximation 使用 scale factor (2^8) 的 fixed-point quantization setting。此設定會將 GELU input 與 output 量化，並以 exact-erf GELU 作為目標函數產生對應的 quantized GELU output。本文使用 `sf8` 作為主要 ZKTorch-style 設定，並將其與 Hermite-LUT budget512 進行 GPT-2 推論穩定性比較。

其次，在 worst-case GELU input 的 proving cost 分析中，本文使用 4.2.3 節取得的 worst-case GELU input 作為輸入資料。此 input 來自 WikiText-2 sample 120、GPT-2 layer 2，其 shape 為 `[1, 64, 3072]`，共包含 196608 個 GELU input values。本文將此 worst-case GELU input 與對應的 GELU ONNX model 輸入至 ZKTorch 原始碼，以產生 ZKTorch-style 在該 input setting 下的 proving time、verification time、proof size 與 table rows 等數據。

<!-- QUESTION: 這段真的需要嗎? -->
需要注意的是，ZKTorch-style 與本文的 Hermite-LUT Halo2 prototype 使用不同 proving architecture。因此，本章中的 proving cost 數據主要用於觀察不同 GELU approximation 方法在實際 worst-case input 下的 cost scale，而非作為完全相同 proving system 中的一對一比較。

<!-- TODO: 待補 -->
目前本文使用的 ZKTorch-style 主要設定如表 4.4 所示。尚未完成的設定以 TBD 標記。

| Setting               | Usage                                     | Table Rows | Notes                                      |
| --------------------- | ----------------------------------------- | ---------- | ------------------------------------------ |
| sf8                   | GPT-2 推論穩定性比較                             | 約 8192     | 用於與 Hermite-LUT budget512 比較               |
| sf8, worst-case range | worst-case input coverage                 | 約 32768    | 用於 worst-case input range 下的 table rows 比較 |
| sf?                   | matching Hermite-LUT budget32768 accuracy | TBD        | 用於 same-accuracy comparison，待補             |

### 4.2.7 Table Rows 與 Cost 定義

本章主要以 table rows 作為 table size 的比較單位。對 Hermite-LUT 而言，table rows 分為 Hermite parameter table rows 與 range table rows。Hermite parameter table 儲存每個 interval 的 index、端點函數值與一階導數；range table 則用於 offset 或 remainder decomposition 的 range check。

<!-- REVIEW: 不確定要不要講，(不應被視為完全等價的資源指標)這邊-->
對 ZKTorch-style approximation 而言，table rows 主要對應其 quantized lookup / CQ table 設定。需要注意的是，Hermite-LUT 與 ZKTorch-style 使用不同 proving architecture，因此 table rows、proof size 與 proving time 不應被視為完全等價的資源指標。本章比較的重點在於：在相同任務與相似 input range 下，不同方法達到推論穩定或 approximation accuracy 所需的 table rows 與 cost scale。

本章使用的 proving cost 指標包含 proving time、verification time、proof size、witness rows、actual rows 與 Halo2 參數 $k$。其中，$k$ 對應 Halo2 proving domain size，約可容納 $2^k$ rows。由於不同 proving systems 的 architecture 不同，本章在比較 Hermite-LUT 與 ZKTorch-style cost 時，會將 proof/resource 數據作為輔助分析，而不將其解讀為完全相同條件下的一對一比較。

<!-- REVIEW: 這裡會需要這別說嗎? -->

本章目前未將欄位 bit-width 或實際 memory bytes 納入 table size 計算。此限制將於後續 Discussion 章節說明。

## 4.3 實驗一：達到 GPT-2 推論穩定所需的 Table Rows 與 Cost

本實驗比較 Hermite-LUT 與 ZKTorch-style approximation 在替換 GPT-2 中 GELU activation 後，若要達到本文定義的 GPT-2 推論穩定標準，各自需要多少 table rows 與 proving cost。

### 4.3.1 GPT-2 推論結果

<!-- FIXME: 這裡沒有先提到 zktorch 的 sf8 是甚麼就直接跑出來了  -->

表 4.3 顯示 Hermite-LUT budget512 與 ZKTorch-style sf8 在 WikiText-2 上的 GPT-2 推論結果。

| Method                | Dataset    | Sample Count |     Mean KL | Top-1 Match | PPL                   |
| --------------------- | ---------- | -----------: | ----------: | ----------: | --------------------- |
| Hermite-LUT budget512 | WikiText-2 |         2185 | 1.293047e-5 |    0.996796 | 72.344783 → 72.314181 |
| ZKTorch-style sf8     | WikiText-2 |         2185 | 7.221115e-5 |    0.992677 | 72.344783 → 72.362158 |

表 4.4 顯示 Hermite-LUT budget512 與 ZKTorch-style sf8 在 LAMBADA 1000 samples 上的 GPT-2 推論結果。

| Method                | Dataset | Sample Count |     Mean KL | Top-1 Match | PPL                   |
| --------------------- | ------- | -----------: | ----------: | ----------: | --------------------- |
| Hermite-LUT budget512 | LAMBADA |         1000 | 1.828882e-5 |    0.999000 | 90.003613 → 89.922286 |
| ZKTorch-style sf8     | LAMBADA |         1000 | 6.718681e-5 |    0.995000 | 90.003609 → 90.045804 |

由表 4.3 與表 4.4 可知，Hermite-LUT budget512 與 ZKTorch-style sf8 皆達到本文定義的 GPT-2 推論穩定標準。兩者在 WikiText-2 與 LAMBADA 上的 Top-1 Match 皆高於 0.99，且 PPL 相較 exact-erf baseline 的變化皆小於 0.1%。因此，在本章 evaluation setting 下，兩種 approximation methods 皆未造成明顯 GPT-2 推論退化。

需要注意的是，Hermite-LUT budget512 在兩個資料集上的 PPL 皆略低於 exact-erf baseline；本文不將此解讀為 approximation 改善模型能力，而是視為極小數值擾動下的結果。本文較保守的結論是：Hermite-LUT budget512 在此設定下未造成明顯 GPT-2 推論退化。

### 4.3.2 達標所需 Table Rows

表 4.5 整理 Hermite-LUT 與 ZKTorch-style approximation 在 GPT-2 推論穩定性與 observed worst-case input range coverage 下所需的 table rows。本文在此同時考量兩個條件：第一，approximation GELU 替換後不能明顯影響 GPT-2 推論結果；第二，lookup table 需要涵蓋本章 evaluation 中觀察到的 GELU input range。

| Method        | Setting                   | GPT-2 推論穩定結果             | Input Range Coverage                    | Table Rows                                              |
| ------------- | ------------------------- | ------------------------ | --------------------------------------- | ------------------------------------------------------- |
| Hermite-LUT   | budget512                 | WikiText-2 / LAMBADA 均達標 | 覆蓋 `[-64, 64]`                          | 512 rows Hermite parameter table + 512 rows range table |
| ZKTorch-style | sf8 with worst-case range | WikiText-2 / LAMBADA 均達標 | 覆蓋 observed worst-case activation range | 約 32768 rows                                            |

由表 4.5 可知，若同時要求 GPT-2 推論穩定性與 observed worst-case input range coverage，Hermite-LUT budget512 與 ZKTorch-style sf8 皆可達到本文定義的推論穩定標準。然而，兩者所需的 table rows 不同。本文在 4.2.3 節觀察到的 worst-case GELU input range 約為 `[-36.8805, 62.8844]`。Hermite-LUT budget512 的 input range 設定為 `[-64, 64]`，因此可涵蓋此 observed worst-case activation range，並僅需要 512 rows Hermite parameter table 與 512 rows range table。相較之下，ZKTorch-style sf8 若要涵蓋相同 observed worst-case activation range，則約需要 32768 rows。

此差異來自兩種 lookup table 設計方式不同。ZKTorch-style quantized lookup table 需要根據 fixed-point scale 與 input range 建立 quantized input-output pairs。當 fixed-point scale 提高，或是需要涵蓋的 input range 變大時，量化後可能出現的 input values 數量也會增加，因此 table rows 會隨之增加。相較之下，Hermite-LUT 並不直接列舉所有量化後的 input-output pairs，而是將 input range 切分為 intervals，並在每個 interval 中儲存 cubic Hermite interpolation 所需的參數。因此，Hermite-LUT 的 table rows 主要由 interval budget 決定。

因此，在本文設定下，Hermite-LUT 能以較小的 table rows 覆蓋本章 observed GELU input range，並同時維持 GPT-2 推論穩定。此結果顯示，Hermite-LUT 在 table rows 使用上具有較佳的彈性。

### 4.3.3 達標所需 Proving Cost

<!-- TODO: 要回去檢查數據是否正確，並且 zktorch 只留 worst case -->

表 4.6 整理 Hermite-LUT budget512 與 ZKTorch-style sf8 的 proof/resource 結果。由於兩者使用不同 proving architecture，本表主要用於觀察達到推論穩定標準時的 cost scale，而非宣稱兩者 proof time 可直接一對一比較。

| Method | Setting | Table Rows | Proving Architecture | Prove Time | Verify Time | Proof Size | Notes |
|---|---|---|---|---:|---:|---:|---|
| Hermite-LUT | budget512, packed8, worst-case layer | 512 Hermite table + 512 range table | Halo2 prototype | 20.185 s | 0.143 s | 22816 bytes | Total time 25.684 s |
| ZKTorch-style | sf8 warm | CQ table rows 約 8192 | ZKTorch-style vectorized proving | 26.1786 s | 0.2886 s | 2.13 KB final proof | Raw proofs size 328.05 KB |
| ZKTorch-style | sf8 worst-case range | 約 32768 rows | ZKTorch-style vectorized proving | TBD | TBD | TBD | 待補 worst-case range proof/resource |

<!-- REVIEW: 如果只放 worst case 的話，這邊也要改 -->
由表 4.6 可知，在達到 GPT-2 推論穩定標準的前提下，Hermite-LUT budget512 所需 table rows 較小。ZKTorch-style sf8 在一般 CQ table setting 下可達到推論穩定，但若進一步考量 worst-case activation range，其 table rows 會增加至約 32768。對應的 proof/resource 結果仍待後續補齊。

## 4.4 實驗二：Worst-Case Input 下的 Approximation Error 與 Cost

本實驗使用 WikiText-2 裡面觀察到 GELU input range 較大的 layer 作為 worst-case input，並在此 setting 下比較 Hermite-LUT 與 ZKTorch-style approximation 的 function-level approximation error 與 cost。

<!-- REVIEW: 這裡是不是重複了 -->
選擇 worst-case input 的理由在於，ZK lookup table 通常需要在 proving 前預先建立。若表格無法涵蓋實際推論中可能出現的 activation input range，則該驗證方法無法完整支援模型推論。因此，使用 worst-case GELU input 進行比較，比只使用一般較小 input range 更能反映實際 table size requirement。
<!-- REVIEW: 沒有定義甚麼是 approximation error -->
<!-- TODO: 把整張的 worst case 都改成 largest-range -->
### 4.4.1 Approximation Error under the Observed Largest-Range GELU Input
<!-- REVIEW: 如果在 4.2.3 就先定義好 largest-range 的話這邊就可以不用再解釋一次 -->
表 4.7 顯示 Hermite-LUT 在 observed largest-range GELU input 下，不同 budget 的 approximation error。此 input 來自 4.2.3 節所述的 WikiText-2 sample 120、GPT-2 layer 2，其 input range 約為 `[-36.8805, 62.8844]`，是本章 evaluation samples 中觀察到 activation input range 最大的 GELU input case。

| Budget | Sample Count | Max Abs Error | Mean Abs Error |        RMSE |
| -----: | -----------: | ------------: | -------------: | ----------: |
|    512 |       196608 |   7.688685e-4 |    2.133523e-4 | 2.609000e-4 |
|   8192 |       196608 |   3.516839e-6 |    9.957167e-7 | 1.186277e-6 |
|  32768 |       196608 |   2.274295e-7 |    6.335326e-8 | 7.531264e-8 |

由表 4.7 可觀察到，在 observed largest-range GELU input 下，提高 Hermite-LUT table budget 仍能穩定降低 approximation error。Budget512 的 RMSE 約為 $2.61 \times 10^{-4}$，budget8192 降至約 $1.19 \times 10^{-6}$，budget32768 則進一步降至約 $7.53 \times 10^{-8}$。此結果顯示，Hermite-LUT 可透過增加 interval budget，在相同 input range 下有效提升 GELU approximation accuracy。

### 4.4.2 ZKTorch-style Worst-Case Approximation Error
<!-- TODO: 這裡可以補上 sf 的數據 -->
表 4.8 預留 ZKTorch-style 在同一 worst-case input set 下的 approximation error。此表將用於與 Hermite-LUT 進行 same-input-set comparison。

| Method | Setting | Table Rows | Sample Count | Max Abs Error | Mean Abs Error | Median Abs Error | p95 Abs Error | p99 Abs Error | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ZKTorch-style | sf8, worst-case input | 32768 | 196608 | TBD | TBD | TBD | TBD | TBD | TBD |
| ZKTorch-style | sf? | TBD | 196608 | TBD | TBD | TBD | TBD | TBD | TBD |

待補資料包含 ZKTorch-style 在 same input set、same exact-erf target function 下的 local approximation error。完成後可直接與表 4.7 中的 Hermite-LUT budget512 / budget8192 / budget32768 進行比較。

### 4.4.3 Worst-Case Setting 下的 Cost Comparison
<!-- TODO: 待補數據 -->
表 4.9 整理 worst-case input setting 下，Hermite-LUT 與 ZKTorch-style 的 cost comparison。尚未完成的數據以 TBD 標記。

| Method | Setting | Table Rows | Proving Architecture | k / Domain | Prove Time | Verify Time | Proof Size | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| Hermite-LUT | budget512, packed8 | 512 Hermite + 512 range | Halo2 prototype | k15 | 20.185 s | 0.143 s | 22816 bytes | Total time 25.684 s |
| Hermite-LUT | budget8192, packed4 | 8192 Hermite + 8192 range | Halo2 prototype | k16 | 20.662 s | 0.345 s | 11680 bytes | Total time 26.922 s |
| Hermite-LUT | budget32768, packing TBD | 32768 Hermite + 32768 range | Halo2 prototype | TBD | TBD | TBD | TBD | 待補 |
| ZKTorch-style | sf8, worst-case range | 32768 rows | ZKTorch-style vectorized proving | N/A | TBD | TBD | TBD | 待補 |

此表的目標是比較在同一 worst-case input range 下，不同方法所需的 table rows、approximation error 與 proving cost。若後續補齊 ZKTorch-style worst-case proof/resource，將可更完整呈現兩者在實際 activation range 下的 cost 差異。

## 4.5 實驗三：以 32768 Rows 為基準的 Same-Accuracy Comparison

本實驗以 32768 rows 作為共同基準，討論 Hermite-LUT 與 ZKTorch-style approximation 在相同或相近 table rows 下的 accuracy-cost relationship。

選擇 32768 rows 作為基準的理由是：在本文 worst-case input setting 下，ZKTorch-style sf8 約需要 32768 rows 才能涵蓋 observed activation range。因此，本文先觀察 Hermite-LUT 在相同 32768 rows 設定下能達到多少 approximation accuracy，再進一步討論 ZKTorch-style 若要匹配此 accuracy，可能需要將量化參數提高到何種設定，以及對 table rows 與 proving cost 造成什麼影響。

### 4.5.1 Hermite-LUT 32768 Rows Accuracy

表 4.10 顯示 Hermite-LUT budget32768 在 worst-case input 下的 approximation error。

| Method | Budget | Sample Count | Max Abs Error | Mean Abs Error | Median Abs Error | p95 Abs Error | p99 Abs Error | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hermite-LUT | 32768 | 196608 | 2.274295e-7 | 6.335326e-8 | 5.932462e-8 | 1.362791e-7 | 1.598689e-7 | 7.531264e-8 |

由表 4.10 可知，Hermite-LUT 在 32768 rows 設定下，於 worst-case input 上可達到約 $10^{-7}$ 等級的 approximation error。此結果可作為 ZKTorch-style same-accuracy comparison 的 target accuracy。

### 4.5.2 ZKTorch-style Matching Accuracy Setting
<!-- TODO: 待補數據 -->
表 4.11 預留 ZKTorch-style 為匹配 Hermite-LUT budget32768 accuracy 所需的設定與成本。

| Target Accuracy | Hermite-LUT Setting | Hermite-LUT Table Rows | ZKTorch Required Setting | ZKTorch Table Rows | ZKTorch Prove Time | ZKTorch Verify Time | ZKTorch Proof Size |
|---|---|---:|---|---:|---:|---:|---:|
| RMSE 約 $7.53 \times 10^{-8}$ | budget32768 | 32768 Hermite + 32768 range | TBD | TBD | TBD | TBD | TBD |

此實驗完成後，可回答以下問題：若 ZKTorch-style 要達到 Hermite-LUT budget32768 在 worst-case input 下的 approximation accuracy，是否需要比 sf8 更高的量化設定，以及其 table rows 與 proving cost 是否會進一步增加。

### 4.5.3 Same-Accuracy Comparison 小結

目前已確認 Hermite-LUT 在 32768 rows 設定下可將 worst-case input 的 RMSE 降至約 $7.53 \times 10^{-8}$。ZKTorch-style 要達到相近 accuracy 所需的量化參數、table rows 與 proof/resource 仍待補齊。後續補上表 4.11 後，本節可進一步分析兩者在 same-accuracy target 下的 cost 差異。

## 4.6 Row Packing 補充分析

Row packing 是本研究 Halo2 circuit prototype 的實作最佳化，目標是將多個 GELU activation witness 放入同一 row 的不同欄位組中，以降低 witness rows 與可能的 $k$ 值。此設計會影響 proving cost，但不是本文主要演算法貢獻。

<!-- REVIEW: 檢查數據 -->
表 4.12 顯示 budget512 在 worst-case input 上，不同 packing factor 的 proving cost。

| Layout | GELU per Row | k | Actual Rows | Witness Rows | LUT Rows | Range Rows | Proof Size | Proof Time | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unpacked | 1 | 18 | 262144 | 196608 | 512 | 512 | 3296 bytes | 27.475 s | 43.997 s |
| packed2 | 2 | 17 | 131072 | 98304 | 512 | 512 | 6048 bytes | 20.931 s | 28.380 s |
| packed4 | 4 | 16 | 65536 | 49152 | 512 | 512 | 11680 bytes | 20.349 s | 26.646 s |
| packed8 | 8 | 15 | 32768 | 24576 | 512 | 512 | 22816 bytes | 20.185 s | 25.684 s |
| packed16 | 16 | 14 | 16384 | 12288 | 512 | 512 | 45216 bytes | 24.214 s | 30.444 s |

Budget512 中，packed8 的 total time 最低，為 25.684 s。Packed16 雖然使 $k$ 進一步下降，但 proof size 與 proof time 上升，使 total time 回升。這顯示 row packing 並非越大越好，而是需要在 rows、columns、proof size 與 proving time 之間取得平衡。

表 4.13 顯示 budget8192 在 worst-case input 上，不同 packing factor 的 proving cost。

| Layout | GELU per Row | k | Actual Rows | Witness Rows | LUT Rows | Range Rows | Proof Size | Proof Time | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unpacked | 1 | 18 | 262144 | 196608 | 8192 | 8192 | 3296 bytes | 23.877 s | 40.785 s |
| packed2 | 2 | 17 | 131072 | 98304 | 8192 | 8192 | 6048 bytes | 21.337 s | 29.532 s |
| packed4 | 4 | 16 | 65536 | 49152 | 8192 | 8192 | 11680 bytes | 20.662 s | 26.922 s |
| packed8 | 8 | 15 | 32768 | 24576 | 8192 | 8192 | 22816 bytes | 22.777 s | 29.355 s |
| packed16 | 16 | 14 | 16384 | 12288 | 8192 | 8192 | 45216 bytes | 26.427 s | 33.365 s |

Budget8192 中，packed4 的 total time 最低，為 26.922 s。與 budget512 不同，budget8192 在 packed8 與 packed16 下 total time 反而增加，表示最佳 packing factor 會受到 table rows、columns、proof size 與 proving time 的共同影響。

Budget32768 的 row packing 結果目前以 TBD 標記。由於 budget32768 的 LUT rows 與 range rows 較大，後續需要觀察 table rows 是否會成為 $k$ 的 bottleneck，使 aggressive packing 無法繼續降低 domain size。

## 4.7 實驗小結

本章根據三個主要實驗整理 Hermite-LUT 與 ZKTorch-style approximation 的比較方向。

第一，在達到 GPT-2 推論穩定標準的實驗中，Hermite-LUT budget512 與 ZKTorch-style sf8 皆能在 WikiText-2 與 LAMBADA 上達到 last-token top-1 match rate 大於或等於 0.99，且 perplexity 未明顯上升。然而，Hermite-LUT 僅需 512 rows 的 Hermite parameter table 與 512 rows 的 range table；ZKTorch-style 則需要 sf8 量化設定。若進一步考量 worst-case activation range，ZKTorch-style sf8 約需 32768 rows 才能涵蓋 observed input range。

第二，在 worst-case input 的 approximation error 實驗中，Hermite-LUT 可透過增加 table budget 穩定降低 error。Budget512 的 RMSE 約為 $2.61 \times 10^{-4}$，budget8192 降至約 $1.19 \times 10^{-6}$，budget32768 則進一步降至約 $7.53 \times 10^{-8}$。ZKTorch-style 在 same input set 下的 local approximation error 仍需補齊。

第三，在 same-accuracy comparison 中，本文以 32768 rows 作為共同基準。Hermite-LUT budget32768 已在 worst-case input 下達到約 $10^{-7}$ 等級的 RMSE。後續需補齊 ZKTorch-style 為匹配此 accuracy 所需的量化設定、table rows 與 proving cost，才能完成更完整的 same-accuracy comparison。

最後，row packing 實驗顯示，增加 packing factor 可以降低 witness rows 與 $k$，但也可能增加 proof size 與 proving time。Row packing 因此應視為 Halo2 circuit layout 的 trade-off，而非本文主要方法貢獻。
