# Task 7: 收集真實 mid-walk placement switch 錄音

## 目標
收集真實的「邊走邊換手機位置」錄音，驗證 switch detection 在真實過渡動作的表現。

## 前置條件
- switch detection 腳本：`scripts/phase3_switch_detect_on_recordings.py`
- placement classifier 已訓練好
- **需要使用者本人用 iPhone + phyphox 錄音**

## 需要使用者做的部分

### 錄製 4 段場景（每段 ~60 秒）

| 場景 | 說明 | 檔名 |
|------|------|------|
| 右口袋→手持 | 走路中拿出手機 | `iphone_walk_switch_rp_to_hh_60_sec` |
| 手持→右口袋 | 走路中放回口袋 | `iphone_walk_switch_hh_to_rp_60_sec` |
| 右口袋→背包 | 走路中放進包 | `iphone_walk_switch_rp_to_bag_60_sec` |
| 背包→手持 | 走路中從包拿出 | `iphone_walk_switch_bag_to_hh_60_sec` |

**要點**：前 20 秒正常走（起始位置），中間換位置，後 20 秒繼續走。記住大約第幾秒切換。

### 匯出後放到
```
data/raw/iphone_walk_switch_rp_to_hh_60_sec/Data 1/Raw Data.csv
data/raw/iphone_walk_switch_hh_to_rp_60_sec/Data 1/Raw Data.csv
...
```

## Agent 可做的部分

### 跑 pipeline
```bash
cd /Users/jerry/Desktop/THThesis

# Refine
python scripts/phase3_refine_logreg_events.py \
  --model-dir results/phase3/phase3_crossplacement_learnability_20260127_203533/right_pocket__derivative_phase_magnitude__seed0 \
  --dataset-prefix iphone_walk_switch_ \
  --output-dir results/phase3/phase3_refined_switch

# Placement classify
python scripts/phase3_placement_classifier_logreg.py \
  --refined-run results/phase3/phase3_refined_switch \
  --features engineered_xyz \
  --placements right_pocket,left_pocket,handheld,bag \
  --output-dir results/phase3/phase3_placement_switch_real

# Switch detect
python scripts/phase3_switch_detect_on_recordings.py \
  --refined-run results/phase3/phase3_refined_switch \
  --classifier-dir results/phase3/phase3_placement_switch_real \
  --output-dir results/phase3/phase3_switch_real_test
```

## 成功標準
- 至少 3/4 段正確偵測到 switch
- 過渡期 false alarm < 3 次

## 依賴：需要使用者錄音
## 被依賴：無
