# 待辦清單

更新日期：2026-04-27

這份只放「現在還值得做」的事。
已經 kill 或只是歷史背景的東西，不再放進來混淆。

## 第一優先：收斂 Phase 3 Task Pipeline Scaffold

### 1. 補 scaffold literature table
- 重點看 smartphone gait event timing 的任務流程
- 分清楚每篇 paper 是 task definition、event-to-parameter flow、timing benchmark，還是 baseline context

### 2. 寫 scaffold / contribution boundary
- 說清楚 task scaffold 負責 `IMU -> p(t) -> timestamp -> temporal parameters`
- 說清楚 thesis 方法貢獻不在 gait task 本身，而在 shared backbone + target-data adaptation
- 避免把 gait paper 誤寫成 CS method base

### 3. 畫 IMU-to-event-to-parameter flow
- 把目前 code / experiment 中實際使用的 sequence probability output 畫成 thesis 可用圖
- 標出 primary output：IC/HS timing
- 標出 secondary output：TO timing
- 標出 downstream outputs：step time、stride time、cadence

## 第二優先：銜接 Phase 4 Method Specification

### 4. 定義 shared backbone 的角色
- backbone 學 event timing structure，不只是混合多位置資料
- frozen `Z[t]` 要能被 event head 重用
- domain-confusion 是輔助目標，不是唯一主張

### 5. 定義 target adaptation candidates
- frozen backbone + head adaptation
- naive fine-tuning
- adapter module
- oracle / full-target upper bound
- meta-learning 是否進主方法，等 Phase 4 再決定

## 第三優先：提前保留 evaluation 風險

### 6. 支援 support / query / test split
- 同一 session / trial 不可同時進 support 與 query/test
- RQ3 必須保留 leakage check
- target adaptation gain 要對應 RQ1 generalization gap

### 7. 整理 final result package 時不要 overclaim
- RQ2 是 shared-backbone feasibility，不是 universal representation proof
- RQ3 若 `frozen_backbone_head_adapt` 最穩，就以結果為準
- 將 partial success / failed settings 寫清楚

## 暫時不要再花時間的東西

- 回到舊的 label-free gait anchor 主線
- 今天就決定 final adapter 或 meta-learning 架構
- 把 gait validation 寫成 thesis 主貢獻
- 沒有明確 thesis 目的的零碎 exploratory rerun
