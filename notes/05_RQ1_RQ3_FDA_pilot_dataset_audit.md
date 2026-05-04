# 05_RQ1_RQ3_FDA_pilot_dataset_audit

這份筆記記錄 RQ1 / RQ3 pilot experiment 的資料選擇與 dataset audit 結論。

## 結論

RQ1 / RQ3 pilot 應該使用完整 FDA smartphone gait dataset，而不是只使用 `wearables_for_gait_smartphone_walkway` sample zip。

原因：

- FDA full dataset 已在本機確認為 `374` 個 trial。
- 每個 trial 包含 iOS / Android smartphone IMU、reference IMU，以及 `leftfootcontact` / `rightfootcontact`。
- 轉成 phone stream 後，可形成 `748` 筆 phone-record。
- `back` 與 `thigh` 各有 `374` 筆 phone-record，足以做 cross-placement pilot。
- 共有 `20` 位 subjects，足以做 cross-user pilot。
- 每個 trial 都有足夠 foot-contact transitions，沒有低 event count trial。

`wearables_for_gait_smartphone_walkway/SAMPLERAWDATA.zip` 只適合做 parser / reference extraction plumbing check，不能支撐 RQ1 / RQ3 的 domain-shift 判斷，因為它只是 single participant + single orientation sample。

## 本機資料位置

```text
data/public_datasets/fda/
```

已產生：

```text
data/public_datasets/fda/index.csv
data/public_datasets/fda/summary.md
data/public_datasets/fda/absent_from_full_grid.csv
results/fda_audit/trial_quality.csv
results/fda_audit/phone_record_index.csv
```

## Dataset audit

### Trial-level summary

| item | value |
|---|---:|
| trials | 374 |
| subjects | 20 |
| pair configs | 2 |
| orientations | 5 |
| tasks | 2 |
| absent from full 400-grid | 26 |
| local vs release gap | 0 |

### Condition axes

| axis | values |
|---|---|
| subject | S001-S020 |
| pair_config | `iOSback_ANDROIDthigh`, `iOSthigh_ANDROIDback` |
| placement | `back`, `thigh` |
| orientation_deg | `0`, `45`, `90`, `135`, `180` |
| task | `straight`, `curve` |

### Counts

| group | count |
|---|---:|
| iOS back | 190 |
| iOS thigh | 184 |
| Android back | 184 |
| Android thigh | 190 |
| all back phone-records | 374 |
| all thigh phone-records | 374 |

### Duration and reference quality

| metric | min | median | max |
|---|---:|---:|---:|
| duration_sec | 21.92 | 33.18 | 77.82 |
| IC/contact-onset count | 17 | 31 | 62 |
| TO/contact-offset count | 17 | 31 | 62 |

Low-event trials:

```text
0
```

This means every trial has enough foot-contact transitions for a timing pilot.

## Reference definition for pilot

The dataset provides binary left/right foot contact from the walkway.

For the pilot:

```text
contact 0 -> 1 = IC / HS-like reference
contact 1 -> 0 = TO-like reference
```

This should be described as `contact-edge reference`, not as force-plate GRF gold standard.

## Suitability for RQ1

RQ1 asks whether domain shift causes performance degradation.

FDA is suitable because it supports:

- cross-user split: train on source subjects, test on unseen subjects.
- cross-placement split: train on one phone placement, test on the other placement.
- cross-user + cross-placement split: train on source subjects and source placement, test on unseen subjects and target placement.
- orientation stress: evaluate whether performance changes across 0 / 45 / 90 / 135 / 180 degrees.
- task stress: compare straight vs curve.

Important caution:

Each CSV contains both iOS and Android phone streams. The experiment should treat these as phone-records, but splitting must avoid leakage. The same original trial should not appear in both adaptation/support and test through different phone streams.

## Suitability for RQ3

RQ3 asks whether small pseudo-labeled target-data adaptation can recover the RQ1 drop.

FDA is suitable because it allows:

- target support set from a target subject / placement, with pseudo IC labels generated from the same fixed pseudo-IC protocol used in training.
- held-out target query/test set from the same target domain.
- comparison between source-only and adapted models.
- target-data-size sensitivity, using different numbers of target trials or gait cycles.

Important caution:

Few-shot support and query/test must be split at trial/session level. Do not split windows from the same trial into both adaptation and test, otherwise the pilot will overestimate adaptation success. Target support labels should be pseudo IC labels; reference IC should be reserved for audit/evaluation, not deployment adaptation.

## Recommended next step

Build an RQ1/RQ3 split manifest from `results/fda_audit/phone_record_index.csv`.

Minimum split design:

| experiment | train | support/adaptation | test |
|---|---|---|---|
| RQ1 within-setting | source subjects + same placement | none | held-out trials from same subjects/placement |
| RQ1 cross-user | source subjects | none | unseen subjects, same placement |
| RQ1 cross-placement | source placement | none | target placement |
| RQ1 cross-user + cross-placement | source subjects + source placement | none | unseen subjects + target placement |
| RQ3 pseudo-labeled few-shot adaptation | source subjects + source placement with pseudo IC labels | small pseudo-labeled target support | held-out target query/test |

Primary metric:

```text
IC / HS-like timing MAE or RMSE
```

Secondary metrics:

```text
TO-like timing error
event precision / recall / F1
step time
stride time
cadence
```
