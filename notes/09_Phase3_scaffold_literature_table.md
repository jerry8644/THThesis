# 09_Phase3: Fixed Scaffold Evidence Note

日期：2026-05-01

本文件是 Phase 3 / F0 的 scaffold evidence note。這一版取代 2026-04-27 的 phase-bin scaffold 決策。

核心更新：

```text
Formal scaffold:
IMU sequence -> IC event-score sequence -> fixed peak-based decoder -> IC/HS timestamps

Retired route:
continuous IC-to-IC phase -> K-way phase-bin scores -> cyclic decoder -> reset boundary
```

這裡的 `scaffold` 指任務流程骨架。它不是本論文的方法貢獻，而是用來固定「IMU 訊號如何被轉成 timestamp 前的 sequence output、training/deployment calibration 如何使用同一套 pseudo-IC label interface、如何用固定 decoder 轉成 IC/HS timestamps、如何評估 IC/HS timing、如何導出 temporal parameters」。Phase 4 之後真正要比較的 CS 方法仍然是 shared representation、pseudo-labeled few-shot target adaptation、adapter / fine-tuning baseline、以及可能的 meta-learning refinement。

## Why The Scaffold Changed

原本考慮 phase-bin route 的理由是合理的：

```text
walking is cyclic
-> learn ordered IC-to-IC phase bins
-> use cyclic decoder
-> extract reset boundary as IC/HS timing
```

但 F0 討論與 mini-gate experiments 顯示，`K` 很難形成 thesis-safe 的選擇依據。`K=8` 不能直接由 Garcia 2022 推出；Garcia 的 four-state HMM 是 HS/FF/HO/TO 這類有事件語意的 states，而本研究的 `B0...B7` 只是 IC-to-IC interval 的人工 temporal bins。若正式採用 K-way phase-bin classification，reviewer 很容易質疑：

```text
為什麼 K=8？
為什麼不是 K=6, 7, 9, 10？
K 是否是看 validation/query 結果挑出來的？
```

補做的 gate 也沒有支持 K=8 優於 event-score route：

| Gate | Finding |
|---|---|
| B circular phase vs C event-score | C 的 mean MAE 與 F1 較穩；B 只保留為 K-free alternative / ablation。 |
| K=8 phase-bin vs C event-score | C 在 4/4 scenarios 的 MAE 與 F1 都優於 K=8。 |

因此，Phase 3 formal scaffold 改為 C route：

```text
binary IC event-score sequence + fixed peak-based decoder
```

這不是把 decoder 調成主貢獻，而是把不可防守的 K-way label definition 換成更直接的 event-timing output interface。

## Fixed Task Flow

Phase 3 固定的任務流程是：

```text
IMU time series X[1:T]
-> shared backbone / representation Z[1:T]
-> IC event-score head
-> p_IC[1:T]
-> fixed peak-based decoder
-> IC/HS timestamps
-> downstream temporal parameters
```

幾個術語先固定：

- `IMU time series`：IMU 是 inertial measurement unit，通常包含加速度與角速度。本研究輸入的是保留時間軸的多軸 IMU sequence，不是單一 record-level feature vector。
- `IC/HS timing`：initial contact / heel strike，也就是腳開始接觸地面的時間點。本研究把它當 primary event timing target。
- `IC event-score sequence`：模型對每個時間點輸出 `p_IC[t]`，表示該時間點像不像 IC/HS 附近。它是 timestamp 前的 sequence output，不是 final timestamp。
- `pseudo IC label`：用固定 pseudo-IC labeling protocol 從 IMU 自動產生 IC-like timestamps。它是 training 和 deployment calibration 共用的 supervision interface，不是 thesis 的主要方法貢獻。
- `binary pseudo-IC label`：以 pseudo IC timestamp 為中心，固定 `label_tol_sec` 內的 samples 標成 positive，其餘 samples 標成 negative。
- `fixed peak-based decoder`：用同一套固定 local-peak / threshold / minimum-separation rule，把 `p_IC[1:T]` 轉成 IC/HS timestamps。decoder 不使用 query/test 調整。
- `downstream temporal parameters`：由 IC/HS timestamps 推出的時間參數，例如 step time、stride-like interval、cadence。

## Fixed Scaffold Protocol

| Fixed block | Formal setting | Evidence status | Role in thesis |
|---|---|---|---|
| Input | IMU time series `X[1:T]`，保留 timestamp、sampling rate、record id、user、placement、session metadata | literature-anchored for IMU sequence; thesis-fixed for metadata | input contract |
| Primary target | IC/HS timing | literature-anchored | primary target |
| Model-level output | IC event-score sequence `p_IC[1:T]` | literature-aligned output family; thesis-fixed implementation | formal output interface |
| Training / support label | IC / pseudo-IC timestamp `r_hat_i` 附近 `label_tol_sec = 0.05 s` 內標成 positive，其餘為 negative | label protocol locked before formal query/test | deployment-compatible label contract |
| Formal decoder | fixed peak-based decoder family: local maxima -> threshold -> minimum-separation suppression | literature-aligned decoder family; thesis-fixed exact rule | timestamp decoder |
| Decoder parameters | F0 lock: `peak_threshold = 0.57`; `min_sep_sec` initialized from support by source-learned ridge initializer | selected / trained before query/test; not claimed as literature-optimal | no-query-tuning rule |
| Event matching | One-to-one prediction/reference matching | literature-anchored | evaluation contract |
| `match_tol_sec` | `0.15 s` around reference event for main evaluation | literature-anchored | evaluation parameter |
| Metrics | Precision, recall, F1, timing MAE, timing RMSE, signed timing bias | literature-anchored plus thesis reporting additions | primary evaluation metrics |
| Downstream temporal outputs | Step time, stride-like IC interval, cadence | literature-anchored as downstream checks | downstream check |
| Split / leakage rule | support only for adaptation; query/test only for evaluation; decoder and metrics fixed before query/test | thesis-fixed with support/query vocabulary | fairness rule |

The exact `0.05 / 0.57 / support-conditioned min_sep_sec` protocol is **not** claimed to be directly derived from a single paper. It is an F0 event-score route engineering lock selected by source/protocol validation and support-initialization experiments, not by target query/test tuning. F0 locks the pseudo-IC label interface, `label_tol_sec`, fixed threshold, source-learned `min_sep_sec` initializer, and matching protocol. The internal design of the pseudo-IC generator is deferred to the later Phase 6.5 F7 gate.

## Label-Source Decision

Formal thesis design targets pseudo IC labels for both source training and target support adaptation:

```text
source IMU -> fixed pseudo-IC labeling protocol -> source training labels
target support IMU -> same fixed pseudo-IC labeling protocol -> adaptation labels
query/test reference IC -> evaluation only
```

This keeps training and deployment calibration consistent. The formal F0 protocol uses pseudo IC labels for target support adaptation and support-side `min_sep_sec` initialization. True IC support labels are not part of the main protocol; if they are ever reported, they must be labeled as diagnostic/oracle analysis outside the deployable claim. In all cases, query/test reference IC/HS timestamps are evaluation only and may not be used to tune `label_tol_sec`, `peak_threshold`, the `min_sep_sec` initializer, or matching tolerance.

## Support/Query Split Protocol Lock

This section locks the data-permission rule for F0. The split is not only a
train/validation/test convenience. It defines which target-domain information is
allowed to influence the method before evaluation, and which information is
reserved only for final measurement.

Locked boundary:

```text
support = adaptation and support-side initialization
query/test = evaluation only
```

Formal terms:

| Term | Meaning |
|---|---|
| `source` | Non-target users / placements / domains used to train the shared backbone, source event-score head, pseudo-label protocol, and source-learned initializer. |
| `target` | The held-out user, placement, or user+placement condition that the method must adapt to. |
| `support` | Small target-domain subset available before evaluation; it may be used only for adaptation, initialization, and predefined support statistics. |
| `query` | Held-out target-domain records used to compare methods under the same scenario. |
| `test` | Final held-out target-domain records; same permission rule as query, but used for final reporting. |

Allowed support-side operations:

| Operation | Status |
|---|---|
| Generate pseudo IC labels from target support IMU using the locked pseudo-label protocol | allowed |
| Use true support IC labels | forbidden in the formal main protocol; diagnostic/oracle only if explicitly separated |
| Convert support pseudo IC timestamps into binary event-score labels with locked `label_tol_sec` | allowed |
| Update target IC event-score head / adapter | allowed |
| Compute predefined support statistics for the frozen `min_sep_sec` initializer | allowed |
| Select new decoder rules, matching tolerance, or metric definitions from support/query outcomes | forbidden |

Support label claim boundary:

The formal RQ3/RQ4 claim is pseudo-support adaptation only. True IC support
labels may not be used to train, initialize, select, or validate the main F0
method. If a true-support result is included, it must be presented as an
outside-main diagnostic/oracle reference and not mixed into the formal method
comparison.

Query/test no-adaptation rule:

```text
query/test IMU
-> adapted event-score head produces p_IC[1:T]
-> fixed decoder outputs timestamps
-> compare with reference IC/HS for final metrics
```

Query/test reference IC/HS, event count, timing error, event F1, downstream
temporal error, or matching result must not be used to tune model, decoder,
initializer, metric, or checkpoint choices.

Fair comparison rule:

All compared methods within the same scenario must share the same query/test
records, decoder, matching tolerance, and metrics. Method differences may change
only the allowed adaptation component, such as head adaptation, adapter, or
meta-learned initialization. Source-only uses no target support adaptation but
is evaluated on the same query/test records.

Support-size comparison rule:

```text
S2 subset S4 subset S8
same query/test for all k
```

The formal `k=2/4/8` comparison should use fixed query/test and nested support
whenever possible. If support cannot be nested, query/test must still remain
fixed and results should be reported as support-size sensitivity with multiple
support seeds, not as a clean monotonic support-size law.

Adaptation hyperparameter rule:

Formal main experiments use adaptation learning rate, step count, early stopping
rule, and checkpoint rule fixed before target query/test evaluation. These
settings may be selected from source/meta-validation or another predeclared
source-side protocol. Support-only validation is allowed only if its inner split
rule is declared before evaluation and no query/test signal is used; otherwise it
is diagnostic, not part of the main F0 claim.

## Decoder Decision

The selected formal decoder is:

```text
p_IC[1:T]
-> find deterministic interior local peaks
-> keep peaks with p_IC[t] >= peak_threshold
-> apply greedy non-maximum suppression with min_sep_sec
-> remaining peak times = predicted IC/HS timestamps
```

Local peak rule:

```text
Search only interior samples.
A candidate local peak is a point or flat plateau whose score is higher than
the immediate samples before and after it.
For a single-sample peak, use the local-maximum sample as the peak index.
For a flat plateau, use the center sample of the plateau as the representative
peak index.
Boundary samples are not considered peak candidates.
```

This local peak step only generates candidate events. Event filtering and count
stabilization are handled by the fixed threshold and the fixed minimum-separation
rule, not by adding an extra local-window tuning parameter.

Threshold rule:

```text
After deterministic local peak extraction, a peak candidate at index t is kept
only if p_IC[t] >= peak_threshold, where peak_threshold = 0.57.
The threshold is a fixed scalar shared across source, support, query, and test
decoding.
It is not adapted per target user, placement, support episode, query sequence,
or test sequence.
```

This means the threshold is applied only to local peak candidates, not to all
samples independently. Target support may initialize `min_sep_sec`, but it does
not recalibrate `peak_threshold`.

Minimum-separation / NMS rule:

```text
After thresholding, peak candidates are sorted by event score in descending
order.
The decoder greedily keeps a candidate peak if its timestamp is at least
min_sep_sec away from all previously kept peaks.
If the candidate is closer than min_sep_sec to any kept peak, it is suppressed
as a duplicate detection.
After suppression, all kept peaks are sorted by timestamp and reported as
predicted events.
```

The fixed distance rule is:

```text
keep candidate i only if
abs(time[t_i] - time[t_j]) >= min_sep_sec
for every already-kept peak j
```

Thus `min_sep_sec` is the minimum allowed separation between two retained
events. Equal-to-threshold distances are retained; only distances smaller than
`min_sep_sec` are suppressed. The NMS ordering, distance rule, and suppression
rule are fixed before query/test. Target support may only initialize
`min_sep_sec` through the frozen source-learned initializer.

Tie-breaking rule:

```text
Tie-breaking is deterministic and does not introduce additional tunable
parameters.
For a flat plateau from index a to b, the representative peak index is
floor((a + b) / 2).
During NMS, candidates are sorted by event score in descending order, then by
timestamp in ascending order, and then by sample index in ascending order.
If equal-score candidates are closer than min_sep_sec, the earlier candidate is
retained and the later candidate is suppressed.
Only exact equal stored scores are treated as score ties; no extra epsilon is
introduced.
```

This rule is for reproducibility, not performance improvement. When the event
score itself cannot distinguish candidates, the decoder uses fixed time/index
ordering instead of adding another hidden tuning parameter.

Output timestamp definition:

```text
After NMS, the retained representative peak indices are sorted by timestamp.
For each retained peak index t_j, the predicted event timestamp is defined as
hat_r_j = time[t_j].
For plateau peaks, t_j is the deterministic representative index
floor((a + b) / 2).
The decoder outputs an ordered timestamp sequence
hat_R = [hat_r_1, ..., hat_r_N].
No interpolation, offset correction, event-count correction, or query/test
alignment correction is applied in the formal F0 decoder.
```

Thus the formal F0 output is the retained representative peak sample time, not
an interpolated or bias-corrected timestamp. Interpolation and offset correction
may be diagnostic variants, but they are outside the formal main decoder unless
locked before query/test as a separate protocol.

Current feasibility setting:

```text
label_tol_sec = 0.05
peak_threshold = 0.57
min_sep_sec = f(
    support_mean_delta_ic_sec,
    peaks_per_ref_event,
    mean_adjacent_rep_dist_sec
)
match_tol_sec = 0.15
```

This is still a fixed decoder:

```text
event head = learned / adapted
decoder = fixed rule family + fixed source-learned support initializer
```

`label_tol_sec` is used when constructing source / support event-score labels. `peak_threshold` is used during timestamp decoding and remains a fixed scalar. `min_sep_sec` is initialized before query/test decoding from target-support statistics using a ridge initializer trained on source episodes:

| Support statistic | Role |
|---|---|
| `support_mean_delta_ic_sec` | target-condition gait rhythm scale |
| `peaks_per_ref_event` | event-score over-detection / duplicate-peak tendency |
| `mean_adjacent_rep_dist_sec` | typical spacing between representative peaks of adjacent IC events |

Support-conditioned `min_sep_sec` protocol:

```text
The formal decoder is fixed as a rule family.
Its minimum-separation value is not selected from query/test results.
Instead, min_sep_sec is initialized before query/test by a frozen
source-learned initializer f using only predefined target support statistics:
support_mean_delta_ic_sec, peaks_per_ref_event, and
mean_adjacent_rep_dist_sec.
The initializer feature set, coefficients, regularization, bounds, and
fallback behavior are fixed before query/test.
Therefore, target support may condition min_sep_sec, but query/test may not
tune or revise it.
```

This should be described as a fixed decoder family with a frozen source-learned
support-conditioned `min_sep_sec` initializer. The algorithm, threshold, feature
set, coefficients, bounds, and fallback behavior are shared across target
conditions; only the predefined support-derived input statistics differ.

The no-percentile 3-feature experiment produced `mean min_sep_sec ~= 0.3746 s`, `delta F1 ~= -0.0002`, `delta count error ~= -0.81`, and count wins `36/36`. Therefore this initializer should be described as a count-stabilizing decoder initialization step, not as a learned decoder that improves event F1.

### Min-Separator Initializer Reproducibility Lock

Primary artifact family:

```text
results/fda_experiments/event_score_no_percentile3_20260502/
```

Runner:

```text
code/scripts/run_fda_event_score_learned_minsep_initializer.py
```

Locked initializer setting:

```text
feature_set = no_percentile3
feature_names = [
    support_mean_delta_ic_sec,
    peaks_per_ref_event,
    mean_adjacent_rep_dist_sec,
]
ridge_alpha = 100.0
min_sep_min_sec = 0.30
min_sep_max_sec = 0.55
fixed_min_sep_sec = 0.34
fixed_label_tol_sec = 0.05
fixed_peak_threshold = 0.57
max_oracle_candidates = 32
oracle_mae_weight = 1.0
oracle_count_error_weight = 0.002
meta_episodes_per_scenario = 2
meta_support_records = 8
meta_query_records = 16
```

Prediction rule:

```text
x = [support_mean_delta_ic_sec,
     peaks_per_ref_event,
     mean_adjacent_rep_dist_sec]

if any x value is missing or non-finite:
    impute with the source-meta-training col_mean stored in ridge_model.json

z = (x - mu) / sd

raw_min_sep_sec = intercept + dot(coef, z)

min_sep_sec = clip(raw_min_sep_sec, min_sep_min_sec, min_sep_max_sec)
```

Per-seed locked artifacts:

| Seed | Split manifest | Run config | Ridge model |
|---|---|---|---|
| 20260501 | `results/fda_splits/rq3_split_sensitivity/seed_20260501/split_manifest.csv` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260501/20260502_200925/run_config.json` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260501/20260502_200925/ridge_model.json` |
| 20260502 | `results/fda_splits/rq3_split_sensitivity/seed_20260502/split_manifest.csv` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260502/20260502_201002/run_config.json` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260502/20260502_201002/ridge_model.json` |
| 20260503 | `results/fda_splits/rq3_split_sensitivity/seed_20260503/split_manifest.csv` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260503/20260502_201043/run_config.json` | `results/fda_experiments/event_score_no_percentile3_20260502/seed_20260503/20260502_201043/ridge_model.json` |

Model coefficients are stored in each `ridge_model.json` as:

```text
coef[0] = intercept
coef[1] = coefficient for support_mean_delta_ic_sec after standardization
coef[2] = coefficient for peaks_per_ref_event after standardization
coef[3] = coefficient for mean_adjacent_rep_dist_sec after standardization
```

Aggregate result artifacts:

```text
results/fda_experiments/event_score_no_percentile3_20260502/multiseed_summary.md
results/fda_experiments/event_score_no_percentile3_20260502/multiseed_ridge_models.csv
results/fda_experiments/event_score_no_percentile3_20260502/multiseed_deltas.csv
results/fda_experiments/event_score_no_percentile3_20260502/multiseed_overall.csv
```

The current multiseed ridge coefficients are:

| Seed | Intercept | coef support mean IC | coef peaks/ref | coef mean adjacent | train RMSE |
|---|---:|---:|---:|---:|---:|
| 20260501 | 0.3654 | -0.0027 | 0.0007 | -0.0023 | 0.0480 |
| 20260502 | 0.3783 | -0.0004 | -0.0021 | 0.0004 | 0.0451 |
| 20260503 | 0.3779 | -0.0004 | -0.0016 | -0.0009 | 0.0518 |

Implementation alignment check before formal query/test:

```text
The artifact above is the reproducible evidence source for the no-percentile
3-feature initializer. Before formal F0 evaluation, the implementation used for
final decoding must be checked against the locked decoder protocol in this
note, especially the deterministic local peak / plateau-center rule.
```

Target support IMU may first receive IC / pseudo IC labels and then update the event-score head or adapter. It may also provide the support statistics used by the frozen `min_sep_sec` initializer. It may not tune `label_tol_sec`, `peak_threshold`, initializer feature set, ridge coefficients, matching tolerance, or per-scenario post-processing after seeing query/test.

## Query/Test No-Tuning Guardrail

Query/test sequences and their reference IC/HS timestamps are evaluation only:

```text
query/test IMU
-> adapted event-score head produces p_IC[1:T]
-> fixed decoder outputs timestamps
-> compare with reference IC/HS for metrics
```

They must not be used to select, revise, or validate decoder parameters or
rules, including:

```text
label_tol_sec
peak_threshold
min_sep_sec value
initializer feature set
initializer coefficients
initializer alpha / regularization
initializer bounds or clipping rule
fallback rule
local peak definition
NMS ordering
NMS distance rule
tie-breaking rule
output timestamp rule
interpolation / offset correction
event matching tolerance
temporal-parameter formula
adaptation learning rate
adaptation step count / early stopping rule
checkpoint selection
per-scenario decoder correction
```

Forbidden query/test feedback examples:

```text
query/test event count too high -> increase min_sep_sec
query/test recall too low -> lower peak_threshold
query/test predictions are systematically late -> add offset correction
query/test F1 selects the best threshold
query/test MAE selects the best min_sep_sec
query/test metrics select the adaptation checkpoint or number of steps
```

The locked boundary is:

```text
support = adaptation and decoder initialization
query/test = evaluation only
```

Target support may update the event-score head / adapter and may initialize
`min_sep_sec` through the frozen initializer. Query/test may not revise model
parameters, decoder parameters, decoder rules, or metric definitions. This
guardrail keeps RQ3/RQ4 adaptation gains from being mixed with query/test
post-processing tuning.

## Retired And Secondary Routes

| Route | New status | Reason |
|---|---|---|
| K-way phase-bin classification | retired from formal scaffold | K cannot be defended cleanly; K=8 did not outperform C in mini-gate experiments. |
| cyclic Viterbi phase-bin decoder | ablation / diagnostic only | Garcia supports ordered state decoding as a task-form anchor, but does not justify this thesis's `B0...B7` label protocol. |
| circular phase regression | K-free alternative / ablation | Removes K, but current gate did not outperform C overall; useful as a structured-output comparison. |
| direct timestamp regression | low-priority baseline / future work | Harder assignment/merging problem; not needed for current formal scaffold. |

## Paper-to-Scaffold Mapping

| Thesis question | Paper group | How to use in thesis | What not to claim |
|---|---|---|---|
| 這個任務形式有沒有 IMU gait-event timing 先例？ | Garcia 2022, Soaz 2016, Arshad/Jamsrandorj 2023 | 支撐 IMU sequence 可以被轉成 gait-event timing outputs。 | 不說本研究 based on Garcia method；不說 Garcia 已解決 loose multi-placement smartphone carry。 |
| 中間輸出可以是什麼？ | Liu 2024, Jin 2025, Xu 2024 ACM, Arshad/Jamsrandorj 2023 | 支撐 event score / possibility / curve / sequence output，再經 post-processing 取 timestamp。 | 不說這些 paper 直接給出本研究的 neural `p_IC[t]` threshold。 |
| timestamp decoding 要怎麼固定？ | Liu 2024, Jin 2025, Xu 2024 ACM, Garcia 2022 | 支撐既有研究會用 threshold、peak、FSM、Viterbi、rule-based post-processing 這類 deterministic decoder。 | 不在 query/test 上調 decoder；不把 decoder tuning 當方法貢獻。 |
| event matching 和 metrics 怎麼設定？ | Trigo 2025, Garcia 2022, Jin 2025 | 支撐 tolerance-based event matching、precision/recall/F1、timing error / delay。 | 不只報 classification accuracy。 |
| downstream temporal parameters 怎麼放？ | Soaz 2016, Jin 2025 | 支撐 step detection/event timing 可以導出 cadence、step duration/step time 等 temporal gait parameters。 | 不把 step length、stance/swing、double support、clinical validation 放成主 claim。 |
| Phase 4 為什麼要做 adaptation？ | Mu 2020, MetaSense 2019 | 放在 Phase 4 adaptation background：cross-position IMU gait adaptation、few-shot mobile sensing support/query vocabulary。 | 不把它們當 Phase 3 task scaffold。 |

## Formal Evidence Matrix

| Paper / year / venue / DOI / official URL | Status | Sensor / placement | Event target | Output form | Decoder / post-processing | Usable for thesis | Not to claim | Scaffold role |
|---|---|---|---|---|---|---|---|---|
| Garcia et al. 2022, *Adaptive Algorithm for Gait Segmentation Using a Single IMU in the Thigh Pocket*, IEEE Sensors Journal, DOI `10.1109/JSEN.2022.3177951`, [IEEE Xplore](https://ieeexplore.ieee.org/document/9789981) | IEEE | Single smartphone / IMU in thigh pocket | HS, FF, HO, TO | Four-state HMM gait state | Modified Viterbi decoder; TO uses rule-based local-maximum correction | Strong task-form anchor for `IMU -> state/sequence output -> constrained decoding -> event timing`. | Do not claim neural probability peak decoder, loose multi-placement carry, or direct adoption of HS/FF/HO/TO labels. | Task-form and state-decoder evidence |
| Liu et al. 2024, *Gait Event Detection Based on Fuzzy Logic Model by Using IMU Signals of Lower Limbs*, IEEE Sensors Journal, DOI `10.1109/JSEN.2024.3406596`, [IEEE Xplore](https://ieeexplore.ieee.org/document/10547697) | IEEE | Lower-limb IMUs | HS, TS, HO, TO | Fuzzy event possibility score | Event detected when fuzzy output exceeds a threshold and reaches a peak | Supports `event score / possibility -> threshold + peak -> timestamp` as an existing decoder family. | Do not transfer fuzzy threshold `0.05` directly to neural `p_IC[t]`. | Score-decoder family support |
| Jin et al. 2025, *Robust Real-Time Gait Event Detection Across Diverse Activities Using a Single IMU*, IEEE TIM, DOI `10.1109/TIM.2025.3643042`, [IEEE Xplore](https://ieeexplore.ieee.org/document/11298313) | IEEE | Single IMU on foot instep | FC, FO, static foot, dynamic foot | Static-foot indicator plus feature peaks | Adaptive thresholds, peak-feature extraction, finite-state machine | Supports deterministic peak/threshold/FSM-style post-processing. | Do not claim smartphone carry or neural probability decoding. | Decoder-family and real-time timing support |
| Trigo et al. 2025, *Benchmarking of IMU-Based Gait Event Detection Algorithms Across Diverse Terrain Conditions*, IEEE TNSRE, DOI `10.1109/TNSRE.2025.3596319`, [IEEE Xplore](https://ieeexplore.ieee.org/document/11115090) | IEEE | 17 body-worn IMUs plus optoelectronic reference | IC | Multiple GED algorithm outputs | Benchmarking rule / peak / zero-crossing algorithms | Supports one-to-one event matching, precision/recall/F1, and timing-error evaluation. | Do not use as smartphone scaffold or event-score decoder parameter source. | Evaluation benchmark |
| Soaz and Diepold 2016, *Step Detection and Parameterization for Gait Assessment Using a Single Waist-Worn Accelerometer*, IEEE TBME, DOI `10.1109/TBME.2015.2480296`, [IEEE Xplore](https://ieeexplore.ieee.org/document/7272064) | IEEE | Single waist-worn accelerometer | IC / step events | Step detection and parameterization | Step-event detection followed by gait parameterization | Supports event timestamps as basis for step duration/time and cadence-style downstream temporal parameters. | Do not claim smartphone placement, neural decoder, or full clinical validation. | Downstream temporal-parameter support |
| Soliman et al. 2022, *Gait Phase Estimation of Unsupervised Outdoors Walking Using IMUs and a Linear Regression Model*, IEEE Access, DOI `10.1109/ACCESS.2022.3227344`, [IEEE Xplore](https://ieeexplore.ieee.org/document/9973316) | IEEE | Body-worn IMUs | HS and TO as phase boundaries | Continuous gait phase / regression output | Phase interpolation and peak-based processing | Supports circular/continuous phase as a secondary structured-output route. | Do not use it to justify K=8 phase-bin classification. | Alternative phase-output support |
| Xu and Guo 2024, *GCCRR: A Short Sequence Gait Cycle Segmentation Method Based on Ear-Worn IMU*, ACM UbiComp Companion, DOI `10.1145/3675094.3680520`, [ACM DL](https://dl.acm.org/doi/10.1145/3675094.3680520) | ACM | Ear-worn IMU | Left/right heel strike peaks | Bi-LSTM predicted gait characteristic curve | Restore gait cycle using peak detection | Supports neural sequence/curve output followed by peak-based timestamp restoration. | Do not claim smartphone/pocket placement or transfer its thresholds to `p_IC[t]`. | Neural curve/peak-decoding support |
| Jamsrandorj/Arshad et al. 2023, *Deep Learning-Based Gait Event Prediction through a Single Waist-worn Wearable Sensor*, IEEE ICCE, DOI `10.1109/ICCE56470.2023.10043541`, [IEEE Xplore](https://ieeexplore.ieee.org/document/10043541) | IEEE | Single waist/pelvis IMU | HS/TO | Regression / sequence signal | Event timing recovered from sequence output with post-processing | Supports deep sequence output and post-processing to gait-event timing. | Do not claim smartphone placement or direct `p_IC` parameter values. | Sequence-output and timing support |
| Mu et al. 2020, *Unsupervised Domain Adaptation for Position-Independent IMU Based Gait Analysis*, IEEE SENSORS, DOI `10.1109/SENSORS47125.2020.9278863`, [IEEE Xplore](https://ieeexplore.ieee.org/document/9278863) | IEEE | Multiple waist IMU positions | LHS, LTO, RHS, RTO and gait phases | BiLSTM phase classification with UDA | Converts phase outputs into events | Supports Phase 4 cross-position adaptation background / baseline boundary. | Do not use as Phase 3 decoder-parameter anchor. | Phase 4 adaptation background |
| Gong et al. 2019, *MetaSense: Few-Shot Adaptation to Untrained Conditions in Deep Mobile Sensing*, ACM SenSys, DOI `10.1145/3356250.3360020`, [ACM DL](https://dl.acm.org/doi/10.1145/3356250.3360020) | ACM | Mobile sensing traces | Mobile sensing tasks | Meta-learning support/query episodes | Few-shot target adaptation before query evaluation | Supports support/query vocabulary and few-shot adaptation framing. | Do not call it gait-event scaffold. | Phase 4 adaptation background |

## Evaluation Protocol

Main evaluation must be event-level, not only sample-level classification.

```text
Predicted timestamps: P = [p1, p2, ..., pm]
Reference timestamps: R = [r1, r2, ..., rn]
```

Protocol:

1. Match predictions and references one-to-one.
2. A match is valid only if `abs(p - r) <= 0.15 s`.
3. Use the valid one-to-one matching that minimizes total absolute timing error.
4. If multiple matchings tie, use fixed deterministic tie-breaking by earlier reference index, then earlier prediction index.
5. Matched events count as TP.
6. Unmatched predictions count as FP.
7. Unmatched references count as FN.
8. Timing error is computed only on matched pairs.

Unmatched events are not converted into artificial timing errors. They are penalized through precision, recall, and F1. This keeps two failure types separate: event detection reliability is measured by TP/FP/FN, while timestamp localization quality is measured by errors on matched events.

Metrics:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
timing_error = predicted_time - reference_time
MAE       = mean(abs(timing_error))
RMSE      = sqrt(mean(timing_error^2))
bias      = mean(timing_error)
```

Signed bias uses this direction:

```text
bias > 0: prediction is late
bias < 0: prediction is early
bias ~= 0: no systematic early/late shift
```

Interpretation:

- Low F1 means the pipeline is missing events, creating extra events, or failing event matching.
- Low timing MAE with low F1 is not enough, because it may only be accurate on a small subset of matched events.
- Good cadence or step-time error cannot replace event timing metrics, because averaging can hide timestamp-level mistakes.

Primary decision rule:

```text
Primary localization metric: IC/HS timing MAE
Required detection companion: event F1
Primary diagnostics: timing RMSE and signed bias
```

An adapted method is considered successful in event timing adaptation only when IC/HS timing MAE improves and event F1 is maintained or improved. If MAE improves but F1 drops clearly, the result is partial success: matched events became more accurate, but event detection reliability became weaker.

## Adaptation Gain Reporting

Adaptation gain must be computed within the same scenario, seed, support episode, query/test records, decoder, matching tolerance, and metric definition.

```text
gain_MAE = MAE_source_only - MAE_adapted

relative_gain_MAE =
    (MAE_source_only - MAE_adapted)
    / MAE_source_only

gain_RMSE = RMSE_source_only - RMSE_adapted

relative_gain_RMSE =
    (RMSE_source_only - RMSE_adapted)
    / RMSE_source_only

gain_F1 = F1_adapted - F1_source_only

abs_bias_source  = abs(bias_source_only)
abs_bias_adapted = abs(bias_adapted)

gain_abs_bias =
    abs_bias_source - abs_bias_adapted
```

Positive `gain_MAE` or `gain_RMSE` means the adapted method reduces timing error relative to source-only. Positive `relative_gain_MAE` or `relative_gain_RMSE` means the reduction is positive as a fraction of source-only error. Positive `gain_F1` means the adapted method improves event detection reliability. Positive `gain_abs_bias` means adaptation reduces systematic early/late timing offset.

These are the main F0 adaptation-effect metrics. They answer whether pseudo-labeled target support adaptation improves source-only target query/test performance.

Do not use an oracle-denominator recovery ratio as a main metric:

```text
not main:
(MAE_source_only - MAE_adapted)
/ (MAE_source_only - MAE_true_support_oracle)
```

That ratio asks how close pseudo-support adaptation is to a true-support oracle. This is a different diagnostic question about pseudo IC support label quality, not the main F0 claim.

True-support oracle may remain only as a diagnostic upper-bound condition:

```text
oracle_gap_MAE =
    MAE_adapted - MAE_true_support_oracle
```

This diagnostic answers whether pseudo IC support label quality limits adaptation effect. It belongs in limitation / pseudo-label quality analysis, not in primary F0 adaptation gain.

## Aggregation and Failure Reporting

Formal reporting uses this hierarchy:

```text
record-level metrics
-> scenario x seed x support-k metrics
-> scenario-level mean and variability
-> overall macro average
```

The main tables should include per-scenario MAE/F1/bias, `k=2/4/8` support-size results under fixed query/test and nested support, seed mean with variability, positive-gain scenario count, and named failure cases. A single global average is not enough because it can hide user- or placement-specific failure.

## Downstream Temporal Parameters

Downstream parameters are checks, not the main contribution.

Given decoded IC/HS timestamps:

```text
T = [t1, t2, ..., tn]
step_time_i = t(i+1) - t(i)
cadence = 60 / mean(step_time_i)
stride_like_i = t(i+2) - t(i)
```

Claim boundary:

- `step time` and `cadence` can be used as conservative downstream temporal checks.
- `stride_like_i = t(i+2) - t(i)` should be called stride-like unless left/right identity is reliable.
- `step length`, `stride length`, `stance time`, `swing time`, and `double support` stay outside the Phase 3 primary claim.
- Temporal parameters do not prove the decoder is good by themselves. IC/HS event F1 and timing error remain primary.
- If cadence looks good but IC/HS timing MAE or event F1 is poor, the event detector cannot be claimed successful.

## Phase 4 Interface

Phase 4 compares method components inside:

```text
X[1:T]
-> shared backbone / representation Z[1:T]
-> target-adapted IC event-score head
-> p_IC[1:T]
```

The fixed scaffold/evaluation components are:

```text
p_IC[1:T]
-> fixed peak-based decoder
-> IC/HS timestamps
-> event matching / timing metrics / temporal checks
```

Phase 4 should not compare by changing:

- event matching tolerance,
- decoder family within the same comparison,
- pseudo-label generator, `peak_threshold`, `min_sep_sec` initializer, or label tolerance after seeing query/test,
- temporal formula,
- primary target,
- support/query/test split definition.

This means the thesis can evaluate full pipeline performance, but the claimed contribution remains limited to representation and adaptation components. Decoder, matching, and temporal formulas are fixed scaffold/evaluation components.

## Current Freeze State

| Item | State | Meaning |
|---|---|---|
| Formal output route | Frozen | `IMU -> p_IC[t] event-score sequence -> fixed peak decoder -> IC/HS -> temporal checks`. |
| Primary target | Frozen | IC/HS is primary; TO is secondary. |
| Training/support label | F0 interface locked; generator deferred | Binary pseudo-IC event-score label with `label_tol_sec = 0.05 s`; pseudo-label generator design is handled later in Phase 6.5 F7 and must be frozen before formal query/test. |
| Fixed decoder | F0 locked | Local peak + `peak_threshold = 0.57` + source-learned support-conditioned `min_sep_sec`; no query/test tuning. |
| Evaluation protocol | Frozen | One-to-one minimum-error matching, `match_tol_sec = 0.15`, event precision/recall/F1, timing MAE/RMSE/signed bias, fixed source-only gain reporting; true-support oracle only diagnostic. |
| Downstream temporal checks | Frozen at conservative level | Step time, stride-like interval, cadence only; downstream metrics cannot replace event timing metrics. |
| Garcia four-state construction | Evidence only | Do not directly adopt HS/FF/HO/TO four-state labels unless FF/HO/TO reference labels are available and the thesis target expands. |
| K=8 phase-bin route | Retired from main scaffold | May appear only as ablation / rejected alternative. |
| Circular phase route | Alternative / ablation | K-free structured-output comparison, not current main scaffold. |

## Search Provenance

This note uses the existing Phase 3 literature table and local paper intake artifacts. Formal evidence still prioritizes IEEE Xplore or ACM Digital Library sources for scaffold claims. Non IEEE/ACM papers may remain private search clues, but they should not be promoted to formal scaffold anchors without a separate justification.
