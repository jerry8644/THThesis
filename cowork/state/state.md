# 目前研究狀態

更新日期：2026-04-27

## 一句話版本

目前主線是 portable smartphone gait event timing framework：用 shared backbone 學可重用的 IMU sequence representation，再用少量 target data adaptation，讓 gait event timing pipeline 在跨使用者與跨手機擺放位置時仍可用。

## 現在走到哪

- Phase 1：研究定位已完成。這篇 thesis 屬於 IEEE/ACM CS field 中的 mobile sensing / IMU time-series adaptation，不是 medical gait validation。
- Phase 2：研究問題與 feasibility 已完成主要判斷。RQ1/RQ2/RQ3 的 pilot / feasibility evidence 支持繼續往 shared backbone + target adaptation 走。
- Phase 3：目前進入 Task pipeline scaffold。重點是固定 gait event 任務流程，不是馬上決定最終模型。

## Phase 3 目前定義

Phase 3 要固定的是 task pipeline scaffold：

```text
IMU sequence
-> preprocessing / windowing
-> event probability sequence p(t)
-> timestamp decoding
-> temporal parameters
```

這裡的 scaffold 是任務流程骨架。它負責說明本 thesis 的 gait analysis pipeline 如何從 IMU time series 產生 event timing 與 temporal parameters。

它不負責宣稱本研究的 CS 方法貢獻。真正的方法貢獻放在 Phase 4：shared backbone、event head、target adaptation，以及 meta-learning 是否作為訓練策略。

## 目前主線

### 研究問題

- 固定 user / 固定 placement 的 smartphone gait event pipeline，在 unseen user、unseen placement 或 unseen user + unseen placement 下會遇到 domain shift。
- 單純 pooled training 或 source-only backbone 不足以完整解決 strict unseen-placement transfer。
- 因此 thesis 主張要用 shared representation 作為 reusable foundation，再用少量 target data 做 adaptation。

### 方法方向

- 輸入：smartphone / body-worn IMU time series。
- 輸出：primary 為 IC/HS timing；TO timing 為 secondary；step time、stride time、cadence 是 downstream temporal parameters。
- Backbone：sequence-based shared representation。
- Adaptation：少量 target support data，用於 head adaptation、adapter、fine-tuning 或其他小型 adaptation mechanism。

## 已經有把握的結論

### RQ1 / pilot

- domain shift 的主要問題出現在 cross-placement 與 cross-user + cross-placement。
- 單純 cross-user 在目前 FDA pilot 中不是每個 setting 都有明顯 drop，所以 thesis wording 要保守。

### RQ2

- RQ2 可以先作為 feasibility evidence 收斂。
- final RQ2 run 顯示 sequence-based shared backbone 比 raw temporal-window baselines 更適合 IC timing。
- soft domain-confusion 降低 placement recoverability，同時沒有造成 timing collapse。
- 但 RQ2 不能被寫成 shared backbone 單獨解決 strict unseen-placement transfer。

### RQ3

- 正式 RQ3 應該接在 RQ2 sequence backbone 上，測少量 target data 是否能恢復 RQ1 中的 performance drop。
- 目前最安全的解讀是：shared representation alone 不夠，shared representation + target adaptation 可以恢復一部分 cross-user / cross-placement degradation。
- 如果結果顯示 `frozen_backbone_head_adapt` 比 `proposed_adapter` 穩，論文主線應該尊重結果，不硬說 proposed adapter 最強。

## 還不能 overclaim 的地方

- 不宣稱 universal cross-placement gait model。
- 不宣稱 shared backbone 單獨解決 strict unseen placement。
- 不宣稱這是 force-plate gold-standard HS/TO detection。
- 不把 gait validation 寫成本 thesis 主貢獻。
- 不把 RQ pilot 寫成完整正式評估。

## 我現在最該做的事

1. Phase 3：固定 task pipeline scaffold。
2. Phase 4：定義 shared backbone、event head、target adaptation 與 meta-learning 角色。
3. Phase 5：正式化 source / target / support / query / test split 與 leakage check。
4. Phase 6：整理 baseline，避免堆不必要比較。
5. Phase 7：整理 final result package，清楚區分成功、部分成功與失敗。

## 重要入口

- 主流程：`notes/研究主線.md`
- 每日進度：`notes/07_論文每日進度_2026-04-27_to_2026-06-15.md`
- Phase 3 入口：`notes/08_Phase3_task_pipeline_scaffold_gap_table.md`
- RQ2 closeout：`notes/06_RQ2_shared_backbone_closeout.md`
