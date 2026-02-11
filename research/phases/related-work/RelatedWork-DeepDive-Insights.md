# Related Work Deep Dive (IMU gait events / phase) — actionable insights for our Phase2D→Phase3

This note is written to answer: “after reading the PDFs, what *non-obvious* things should we change or claim?”

## What the literature reliably tells us (and what it doesn’t)

### 1) “Event timing accuracy” is the dominant objective — and it assumes labels
Most papers aim to detect **HS/TO** (or HS/TS/HO/TO) and report timing error in **ms**.

Common ground truth choices:
- **Force plate / instrumented treadmill GRF** (strongest, but lab-bound).
- **CoP / pressure insoles / FSR** (still label-based; durability & calibration issues).
- **Other IMUs as “ground truth”** (convenient but weaker: you inherit the proxy error).

Implication for our thesis:
- We should not “compete” head-to-head on ms timing without ground truth.
- Our Phase2D contribution is best framed as: **selecting stable event proxies under no labels**, to be used as Phase3 targets.

### 2) Variability matters as much as mean error (and many papers under-report it)
A recurring theme (explicit in validation work) is: even if mean errors look acceptable, **within-subject variability** can be large.

Why it matters for us:
- Proxy events used as **pseudo-labels** can poison Phase3 if they are inconsistent within a session.
- This supports our choice to gate using “not-a-coincidence” null calibration + conservative statistics.

### 3) Sensor placement is not a detail — it is often the method
Many strong ms-level results use **foot/shank sensors** (cleaner signals) and/or **multiple IMUs**.

Non-obvious consequence:
- When we do smartphone/trunk-like sensing, the question becomes:
  - not “can we match foot IMU accuracy?”
  - but “what proxy is *stable enough* to drive learning despite being weaker?”

This is exactly why our protocol-level contribution matters.

Concrete supporting example from our PDFs:
- A “robust across activities/conditions” GED system that achieves very high accuracy can still rely on **foot IMU + pressure-insoles** (strong sensing + labeled reference): 10.1109/TIM.2025.3643042.
- A “works even for pathological gait” GED system can achieve very strong timing too, but it still depends on **foot IMUs + instrumented mat ground truth** (GT-heavy): JNER 2024, 10.1186/s12984-024-01405-x.

### 4) “High accuracy at tolerance window” can hide the real difficulty
Some deep-learning papers report very high accuracy with tolerance windows (e.g., ±1 ms, ±6 ms) and show MAE in a few ms.

What to watch:
- If “ground truth” is another IMU (not GRF), then the reported ms-level accuracy may not translate to biomechanical truth.
- Tolerance-window accuracy can be inflated by class imbalance or by choosing evaluation units that favor the model.

Action for our thesis:
- When we cite such numbers, we should always state the ground truth source.
- Our own evaluation should keep being falsification-style (null-calibrated) rather than chasing a single timing metric.

## Specific deep insights that directly map to our Phase2D/Phase3 design

### A) Asymmetry and non-stationarity can break “phase tracking”
AFO/phase methods can work well for symmetric steady gait but can fail under asymmetric walking (the reference alignment step breaks).

How this helps us:
- It justifies why we needed **negative controls** and why “periodic-looking” is not enough.
- It suggests an additional robustness check we can add later: “proxy survives gait pattern change” (or at least degrades gracefully).

### B) Cross-speed consistency is usually treated as a validation axis, not a selection gate
Many papers validate across speeds, but the logic is often “report performance across speeds”, not “disqualify proxies that fail cross-speed”.

Our leverage:
- This supports claiming novelty in using cross-speed structure as a **hard gate** for proxy discovery (Phase2D), because Phase3 must generalize.

Additional supporting evidence we now have locally:
- Terrain benchmarking shows the same failure mode at a broader “condition” level: performance degrades from flat to irregular terrains for many classic IMU GED algorithms (TNSRE 2025, 10.1109/TNSRE.2025.3596319). This supports treating condition change as a disqualifying axis, not a footnote.

### E) “Robustness” in the literature often comes from adding labels, not from falsification
Two recent patterns we can explicitly contrast with our Phase2D protocol:
- **Direction/trajectory change robustness** is frequently handled by richer **labeling + supervised training** (e.g., Sensors 2024 uses 4 IMUs + an FSR insole labeling unit + bi-LSTM to be robust to direction changes: 10.3390/s24041276).
- **Real-time phase estimation** is often framed as a supervised estimator validated on treadmill protocols with motion capture + instrumented treadmill (e.g., Sensors 2024 multi-resolution CNN with thigh+shank IMUs; Bertec + Vicon reference: 10.3390/s24082390).

Our leverage is to argue:
- labels/FSR/force plates are effective but costly and fragile outside lab setups;
- our novelty is designing a **label-free proxy discovery + falsification** stage, so Phase3 training targets are defensible before we spend modeling effort.

### C) “Adaptive” in the literature often means “online tuning”, not “null-safe discovery”
Several works propose adaptive algorithms (online parameter updates, speed-adaptive filters, etc.).

Our delta:
- We are not only adapting parameters; we are trying to avoid false discovery by calibrating the chance level and requiring robust effect size.

Concrete example (tuning sensitivity is real even in real-time systems):
- Real-time in-shoe IMU GED papers often succeed by carefully selecting heuristic threshold ranges (e.g., jerk and sagittal angular velocity) and then reporting good timing, but this does not guarantee generalization (IEEE SII 2025, 10.1109/SII59315.2025.10870916). This reinforces why our protocol must report robustness bounds (p05/p99) and not only best-case metrics.

### D) Adversarial / brittleness considerations are under-addressed
Where papers look strong, they often still assume benign conditions; robustness to perturbations is not consistently stress-tested.

How to fold into our thesis:
- Our null-calibration + shuffled-anchor controls are a robustness argument that many event-detection pipelines don’t explicitly make.

## What we can credibly claim as “novelty” (after reading)

We should not claim novelty for a specific signal transform (EMD/Hilbert/wavelets exist).

We *can* claim novelty for the engineering research contribution:
- **Label-free event-proxy discovery protocol** (not event identity).
- **Seeded null calibration (P99/P05)** as a quantitative false-discovery control under periodic signals.
- **Cross-speed template consistency gate** (selection criterion, not just reporting).
- **Learnability gate**: a proxy must be learnable as a training signal (Phase3 readiness).

## Concrete “what to do next” (if we want to mine more value from related work)

1) Add a short “evaluation comparability” paragraph in the thesis:
   - “ms errors vs GRF” vs “ms errors vs foot-IMU proxy”.
2) Add a minimal robustness check aligned to what broke in literature:
   - Evaluate one accepted proxy under a gait pattern shift (or artificial asymmetry) and see if the null-calibration still separates it from random.
3) Add one baseline that the literature would expect:
   - bandpass + zero-crossing (non-EMD) with the *same null calibration* to show why our protocol is needed.

## Where the extracted evidence lives

- Deep snippets (keyword/number contexts across 20 priority papers):
  `/Users/jerry/Desktop/THThesis/results/related_work/related_work_deep_snippets/20260123_142746/snippets.md`
- Deep snippets (full corpus, NUL-clean):
  `/Users/jerry/Desktop/THThesis/results/related_work/related_work_deep_snippets_full_clean/20260126_100510/snippets.md`
- Fast digest (human-readable summary + key numbers):
  `/Users/jerry/Desktop/THThesis/results/related_work/related_work_fast_digest.md`
- Comparison matrix (living table; rows added for key papers):
  `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Comparison-Matrix.md`
