# Phase 3 Multi-Placement Dataset Catalog (open datasets first)

> Scope: **dataset-first** (not paper-first). Every entry here must be **open-access** and have a **direct landing page** + (ideally) **direct download**.  
> Goal: cover **different carry/placements** so we can test “does our proxy/p(t) still behave sensibly when the phone moves?”

## Tier 1 — Smartphone + external foot-contact reference (best match to our goal)

| Dataset | Placements covered | Ground truth | URLs | Why we care |
|---|---|---|---|---|
| **FDA CDRH Open-Access Wearables Dataset** (smartphone IMU + pressure-sensing walkway) | **lower back** + **right lateral thigh** (plus 5 orientations) | Walkway **L/R foot contact** (contact edges ≈ HS/TO) | FDA tool page: https://cdrh-rst.fda.gov/open-access-wearables-dataset-evaluate-factors-impacting-accuracy-smartphone-gait-metrics  \nSynapse landing: https://www.synapse.org/Synapse:syn51664250  \nSample ZIP mirror: https://github.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data  \nDirect sample ZIP: https://raw.githubusercontent.com/dbp-osel/wearables-for-gait-synchronized-smartphone-imu-and-walkway-data/main/SAMPLERAWDATA.zip | 這是目前我們找到「最硬」的：**真手機 + 真 foot-contact reference + 多位置/多朝向**。可直接用來做 Route A timing plausibility / mapping。 |

## Tier 2 — Strong ground truth, but not smartphone (use as method sanity / upper bound)

| Dataset | Placements | Ground truth | URLs | Why we care |
|---|---|---|---|---|
| **WearGait-PD** (IMUs + sensorized insoles + walkway) | 13 body IMUs + insoles (not phone) | Insoles pressure + walkway; synced | FDA landing: https://cdrh-rst.fda.gov/weargait-pd-wearables-dataset-gait-parkinsons-disease-and-age-matched-controls  \nSynapse DOI: https://doi.org/10.7303/syn52540892 | 用來驗證我們的 proxy/learnability/refinement **在更完整的 gait sensing setting 是否仍成立**（但寫 thesis 時要說清楚：不是 phone domain）。 |

## Tier 3 — Multi-carry/placement datasets (often no HS/TO ground truth; for later robustness only)

| Dataset | Placements | What it contains | URLs | Use with caution |
|---|---|---|---|---|
| **Walking Recognition Dataset (CiTIUS)** | back pocket / hand / bag / etc (realistic carry) | Phone sensors for activity recognition (no HS/TO) | https://ieee-dataport.org/documents/walking-recognition-dataset-citius | 可用來測「不同擺放下，proxy/p(t) 是否還有週期性」但不能當 HS/TO 驗證。 |

## Deployment add-on (internal, not a public dataset)

即使 proxy 在多擺放仍能產生穩定 gait anchors，真實部署仍會遇到：
- 走到一半換擺放（右口袋→手持/包包）
- 需要避免 pseudo-label loop 在切換期間被污染
- （必要時）切換到 per-placement expert

我們目前已用自己的資料做出一個可工作的 MVP（可在論文中作為工程擴展或 future work）：
- placement classifier（step-synchronous xyz）：`/Users/jerry/Desktop/THThesis/results/phase3/phase3_placement_classifier_20260128_153631_xyz/summary.md`
- switch detection（synthetic）：`/Users/jerry/Desktop/THThesis/results/phase3/phase3_switch_sim_v4/summary.md`
- no-switch false positives（real recordings sanity）：`/Users/jerry/Desktop/THThesis/results/phase3/phase3_switch_fp_20260131_162633_v2/summary.md`

## What we still lack (explicitly)
- 一個 **公開**、且 **真的把手機放 “褲子口袋”**、又同時有 **外部 foot-contact (HS/TO)** 的 dataset。
- 目前最接近 pocket ground truth 的可能路徑是：找有 pocket placement 的研究，看它是否提供 data / code / supplementary；或走 Route C（自己同步加一顆 shank IMU 當 silver reference）。
