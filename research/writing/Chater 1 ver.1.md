# 第一章 緒論

## 1.1 研究背景

隨著穿戴式裝置與行動感測技術的成熟，利用慣性量測單元（Inertial Measurement Unit, IMU）進行步態分析（Gait Analysis）已逐漸成為健康監測、復健醫學與日常行為分析中的重要研究方向。相較於傳統實驗室等級的光學動作捕捉系統，IMU 具備成本低、可長時間配戴、適用於自由生活場景（free-living conditions）等優點，使得步態分析得以從受控實驗室環境延伸至真實世界。

在步態分析中，「步態事件偵測（Gait Event Detection）」是後續高階分析（如步頻、步態變異性、步態對稱性、能量消耗等）的關鍵前處理步驟。常見的步態事件包括 Heel Strike（腳跟著地）與 Toe Off（腳尖離地），其時間點的準確性會直接影響所有後續步態指標的可靠度。

然而，在自由生活場景中，感測資料具有高度雜訊、裝置配戴位置與方向不固定、使用者行為多樣化等特性，使得步態事件偵測成為一項困難但不可或缺的研究問題。

**【本節建議引用類型】**
- IMU-based gait analysis 綜述論文  
- Wearable sensors in free-living conditions  
- Gait event detection importance  

**【關鍵字】**
`IMU gait analysis`, `wearable sensors`, `free-living gait`, `gait event detection review`

---

## 1.2 研究動機與問題定義

現有步態事件偵測方法大致可分為規則式（rule-based）方法與監督式機器學習或深度學習方法。

規則式方法通常依賴人工設計的訊號特徵與閾值（例如加速度峰值、角速度零交叉等），雖然在受控條件下具備一定可解釋性，但其效能高度依賴感測器位置、方向與使用者步態型態，泛化能力有限。

監督式學習方法則需大量高品質的標註資料作為 ground truth。然而，步態事件的精準標註通常仰賴同步力板或光學動作捕捉系統，標註成本高昂且難以大規模蒐集，使得此類方法在實際應用上受到嚴重限制。

因此，**如何在缺乏或完全沒有 ground truth 的情況下，仍能建立穩定且具泛化能力的步態事件偵測模型**，成為本研究欲解決的核心問題。
更精確地說：在完全無標註的情境下，本研究首先要找到可作為後續學習目標的**事件代理（event proxy）**，並以可否證的門檻（負控制/跨條件一致性/可學性）建立其可信度；在此之前不宣稱其等同於生理事件（HS/TO）。

**【本節建議引用類型】**
- Rule-based gait event detection papers  
- Supervised deep learning for gait event detection  
- Dataset / labeling cost discussions  

**【關鍵字】**
`rule-based gait event detection`, `supervised gait detection`, `ground truth limitation`

---

## 1.3 相關研究回顧

### 1.3.1 規則式步態事件偵測方法

早期步態事件偵測研究多採用規則式方法，透過訊號處理與人工設計的判斷規則（峰值、零交叉、斜率與事件間距），直接從加速度或角速度訊號中定位事件。系統性綜述指出，此類方法在特定條件下可行且易於實作，但對感測器配置位置與情境變化敏感，往往需要重新調整閾值，造成跨受試者/跨條件的泛化能力不足。（DOI: https://doi.org/10.3390/s16010066）

此外，經典研究亦顯示，即使感測器不放置於足部，軀幹/腰部加速度仍能反映步態的可重複時間結構，提供「用手機/腰掛 IMU 也能觀察到事件相關結構」的理論基礎。（DOI: https://doi.org/10.1016/S0966-6362(02)00190-X）

**【本節建議引用類型】**
- Heel strike / toe off detection using IMU  
- Peak detection / zero-crossing methods  

**【關鍵字】**
`heuristic gait event detection`, `IMU peak detection`

---

### 1.3.2 監督式與端對端深度學習方法

近年來，深度學習模型（如 CNN、RNN 等）被引入步態事件偵測任務，透過端對端學習提升事件定位精度。大量工作以力板 GRF、instrumented mat、壓力鞋墊等作為 ground truth，報告 ms-level timing error 與 F1，顯示在高品質標註可得時，事件定位可以非常精準。（DOI: https://doi.org/10.1186/s12984-024-01405-x）

但此路線也凸顯兩個部署面限制：其一，高品質標註取得成本高且難以在自由生活長期蒐集；其二，IMU 方法在 force-plate 參考下的誤差與變異性仍可能顯著，若後續要用於分割/臨床推論，必須重視 dispersion 與可靠度而非只看平均值。（DOI: https://doi.org/10.3390/s25247652）

**【本節建議引用類型】**
- Deep learning for gait event detection  
- CNN/RNN-based IMU gait models  

**【關鍵字】**
`deep learning gait event detection`, `CNN RNN IMU gait`

---

### 1.3.3 自我監督與半監督學習於步態分析

近年開始有研究嘗試將自我監督學習應用於 wearable/smartphone IMU，利用大量未標註視窗做表示學習，並在少量標註下微調完成 GED，顯示 label efficiency 與跨資料集泛化的潛力。（DOI: https://doi.org/10.3390/app152211974）

然而，多數此類工作仍以既定的 HS/TO 標註（或資料集既有標註/容忍窗）作為訓練與評估框架，較少把研究焦點放在「完全無標註下，如何先把訓練目標（event proxy）做可信」以及「如何避免週期性訊號造成的巧合對齊假象」。因此，本研究的創新重點轉向 protocol：先做 proxy discovery 與否證，再談 Phase3 的學習式改進（詳見 [[Related Work]] 與 [[創新性分析：步態自我訓練方法的新穎程度]]）。

**【本節建議引用類型】**
- Self-supervised learning for wearable sensors  
- Gait representation learning  

**【關鍵字】**
`self-supervised gait`, `wearable self-supervised learning`

---

## 1.4 現有方法之限制與挑戰

綜合上述文獻，現有研究仍存在以下限制：

1. 多數方法高度依賴 ground truth 標註  
2. 規則式方法泛化能力不足  
3. 自我監督方法未深入事件層級  
4. 缺乏 pseudo label 品質控制與演化機制  
5. 尚未形成完整的自訓練流程  

特別是步態事件本身具備高度結構性（如左右交替、近似週期性與生理限制），但此特性尚未被充分轉化為學習訊號。


**【本節建議引用類型】**
- Discussion / limitation sections of prior works  
- Reviews highlighting challenges  

---

## 1.5 研究方法概述

本研究提出一套**基於步態結構特性的自我監督步態事件偵測框架**，透過啟發式規則建立初始 pseudo label，並結合步態結構一致性與多輪自訓練，逐步提升模型偵測能力。

**【本節建議引用類型】**
- Self-training / pseudo label frameworks  
- Consistency-based learning  

**【關鍵字】**
`pseudo label`, `self-training`, `consistency learning`

---

## 1.6 研究貢獻

本研究的主要貢獻如下：

1. 提出一套**無需 ground truth 的 event-proxy discovery protocol**：將候選事件產生器視為假說，產出可用訓練目標（event proxy），並避免在無標註下直接宣稱生理事件身份（HS/TO）。  
2. 引入**多 seed 的負控制（null calibration）**與保守尾端統計（P99/P05），量化週期性訊號的巧合對齊風險，作為 proxy 接受/淘汰門檻。  
3. 將**跨條件一致性（至少跨速度）**提升為 proxy 的硬門檻（gate），並以手機擺放/方向變動作為部署導向的擴展目標。  
4. 增加 **learnability gate（Phase3 readiness assay）**：在投入完整模型前，先檢驗 proxy 是否能在嚴格切分（held-out session/dataset）下被簡單模型學到，避免把「看起來穩定但不可學」的 proxy 當作訓練目標。  

---
