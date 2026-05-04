# shared backbone + small adaptation + meta-learning 方法草圖

這份筆記的目的不是直接決定最終模型，而是把新的 thesis 方法骨架寫清楚：

- `shared backbone` 在做什麼
- `small adaptation` 在做什麼
- `meta-learning` 在整個方法裡扮演什麼角色
- 實驗應該怎麼設計，才不會變成只是工程整合

## 一句話版本

- 先學一個跨人、跨位置可共享的 gait representation
- 再讓模型只用少量新資料，就能快速適應新的人與新位置
- `meta-learning` 可作為訓練策略，讓這個快速適應更有效率

## 研究問題對應

這個方法要回答的不是：

- 我能不能做出最準的單一位置 event detector

而是：

- 同一條 gait analysis pipeline，到了新的人 / 新位置，能不能只靠少量資料快速變得可用

## 方法總覽

### Current formal route

2026-05-01 後，正式 route 改成 event-score scaffold：

```text
X[1:T]
-> shared backbone
-> Z[1:T]
-> target-adapted IC event-score head
-> p_IC[1:T]
-> fixed peak-based decoder
-> IC/HS timing
```

`phase-bin / K=8` route 已退場；它可以作為 rejected ablation 或 appendix 討論，但不再是主方法。

### 1. shared backbone

`shared backbone` = 所有 subject / placement 共用的核心特徵抽取器。

它的任務是學：

- gait timing structure
- event-relevant structure
- IC/HS event-score-relevant temporal cues
- 對多位置與多人都 still meaningful 的共通表示

它不應該只學到：

- pocket 專屬波形
- handheld 專屬波形
- 某個人獨有的訊號習慣

### 2. task-specific / domain-specific small adaptation

`small adaptation` = 模型進到新的人 / 新位置時，只調整很小的一部分。

可以考慮的形式：

1. 最後一層 IC event-score head 微調
2. 小型 adapter layer
3. normalization / feature scaling 參數更新
4. target calibration layer

目前主線是：

```text
freeze shared backbone
target support IMU -> fixed pseudo-IC labeling protocol
adapt target IC event-score head with pseudo-labeled support data
keep fixed peak decoder unchanged
```

也就是 support data 先透過固定 pseudo-IC protocol 產生 adaptation labels，再用來校準 `Z[t] -> p_IC[t]`。它不是用來調 query/test 上的 threshold 或 min separation，也不使用 deployment 時拿不到的 true IC reference。

選擇原則：

- 參數量小
- 需要的 support data 少
- adaptation 時間短
- 可以清楚定義「small」到底 small 在哪裡

### 3. meta-learning

`meta-learning` 的角色不是 thesis 主角，而是訓練 shared backbone + small adaptation 的方法之一。

它在這裡要解的問題是：

- 一般 pooled training 不一定會讓模型容易適應新的人 / 新位置
- `meta-learning` 可以讓模型學到一個更適合快速 adaptation 的初始化

最相關的概念：

- `task`
  - 可以定義成一個 `subject × placement`
  - 若資料足夠，也可以定義成 `subject × placement × session`
- `support set`
  - 少量 target IMU adaptation data
  - label 來源是 fixed pseudo-IC labeling protocol，不是 true IC reference
- `query set`
  - adaptation 後真正評估 performance 的資料

## 建議的 task 定義

### 基本版

- `task = subject × placement`

例如：

- subject01_hand
- subject01_pocket
- subject02_bag

### 更嚴格版

- `task = subject × placement × session`

這樣更能模擬真實部署情境，但資料需求也更高。

## 建議的輸入與輸出

### 輸入

依你目前主線，優先考慮：

- smartphone IMU raw waveform
- standardized 8-channel IMU sequence windows
- per-time sequence representation `Z[1:T]`

### Primary outputs

- IC event-score sequence `p_IC[1:T]`
- IC/HS timestamps after fixed peak decoder
- timing-oriented gait parameters
  - cadence
  - step interval
  - stride interval
  - timing variability

### Secondary outputs

- support-related diagnostic outputs
  - DS/SS
  - support-like score

這些不作 thesis primary endpoint。

## 實驗流程草圖

### Phase 1. 選定 shared time basis

- 比較不同 candidate time bases
- 決定哪個 basis 最適合當共享 backbone 的輸入基準

### Phase 2. 建立 pooled baseline

- 所有 training subjects / placements 混合訓練
- 不做 adaptation
- 看在 unseen subject / unseen placement 上掉多少

### Phase 3. 建立 shared backbone + small adaptation baseline

- backbone 共用
- target IC event-score head 可更新
- fixed peak decoder 不更新
- 比較 adaptation 前後 improvement

### Phase 4. 導入 meta-learning

- 用 task-based 設計訓練
- 每個 task 拆 support / query
- 讓模型學到更適合 few-shot adaptation 的初始化

### Phase 5. 嚴格評估

至少要有：

- unseen subject
- unseen placement
- 最好有 unseen session

並且比較：

1. no adaptation
2. pooled baseline
3. shared backbone + small adaptation
4. shared backbone + small adaptation + meta-learning

## 主要評估指標

### Generalization

- cross-person performance
- cross-placement performance
- cross-session performance

### Adaptation

- adaptation 前後 improvement
- adaptation 所需資料量
  - 幾個 cycle
  - 幾秒鐘
- adaptation 所需更新步數 / 時間
- event-score head 是否能在少量 support 下穩定校準

### Downstream usability

- cadence agreement
- step interval agreement
- stride interval agreement
- timing variability agreement

### Secondary diagnostic

- support-related score
- DS/SS diagnostic comparison

## 什麼會讓這個方法看起來像工程整合

如果方法最後只是：

- 先做 placement classifier
- 再切不同模型
- 再做簡單 calibration

那很容易被看成 pipeline engineering。

## 什麼會讓它成為方法學貢獻

如果論文回答的是：

- 如何學到共享 representation
- 如何在少量資料下快速 adaptation
- 如何在跨人 / 跨位置條件下維持 event consistency
- 如何用 fixed decoder 與嚴格 split 證明 improvement 不是後處理 tuning

那它就是方法學問題，不只是系統拼裝。

## 這條路和前面 label-free DS/SS 主線的關係

前面那條線在問：

- 能不能不用明確 supervision，直接從 trunk-like latent 推出 DS/SS

這條新線在問：

- 能不能在 shared backbone 上，用少量 adaptation 讓 gait event information 與 timing parameters 在多位置 / 多人條件下 still usable

所以這條新線：

- 更貼近原始應用問題
- 更可行
- 也更容易形成清楚的 thesis contribution

## 暫時的結論

- thesis 主體應該放在：
  - `shared backbone + small adaptation`
  - `cross-person + cross-placement`
  - `fast adaptation`
- `meta-learning` 放在：
  - 候選訓練策略
  - 幫助模型學到更好的初始化
- `DS/SS` 放在：
  - secondary diagnostic / upper-bound / control lane
