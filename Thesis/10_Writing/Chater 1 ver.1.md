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

**【本節建議引用類型】**
- Rule-based gait event detection papers  
- Supervised deep learning for gait event detection  
- Dataset / labeling cost discussions  

**【關鍵字】**
`rule-based gait event detection`, `supervised gait detection`, `ground truth limitation`

---

## 1.3 相關研究回顧

### 1.3.1 規則式步態事件偵測方法

早期步態事件偵測研究多採用規則式方法，透過訊號處理與人工設計的判斷規則，直接從加速度或角速度訊號中偵測步態事件。此類方法具有計算成本低、實作簡單的優點，但在感測器配戴位置改變、不同行走速度或自由生活場景中，效能顯著下降。

**【本節建議引用類型】**
- Heel strike / toe off detection using IMU  
- Peak detection / zero-crossing methods  

**【關鍵字】**
`heuristic gait event detection`, `IMU peak detection`

---

### 1.3.2 監督式與端對端深度學習方法

近年來，深度學習模型（如 CNN、RNN 或 Transformer）被引入步態事件偵測任務，透過端對端學習提升偵測準確率。然而，此類方法高度依賴大量精準標註資料，模型容易過度擬合特定實驗條件，且難以推廣至自由生活場景。

**【本節建議引用類型】**
- Deep learning for gait event detection  
- CNN/RNN-based IMU gait models  

**【關鍵字】**
`deep learning gait event detection`, `CNN RNN IMU gait`

---

### 1.3.3 自我監督與半監督學習於步態分析

近年開始有研究嘗試將自我監督學習應用於步態分析，多數聚焦於步態與非步態分類或特徵表示學習。然而，這些研究尚未直接針對事件級步態事件時間點進行建模，亦未建立完整的 pseudo label 自訓練流程。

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

1. 提出一套無需 ground truth 的步態事件偵測框架  
2. 將步態結構特性正式引入自我監督學習設計  
3. 建立 pseudo label 產生、篩選與演化流程  
4. 提供可應用於自由生活場景的解決方案  

---

