# Phase 2D Related Work & Novelty Positioning (IMU gait event proxies → Phase 3)

This note is for **internal thesis planning**: it maps what we did in Phase 2D/early Phase 3 to the **existing gait-event literature**, and it spells out what is *actually novel* (and what is not).

## 0) What Phase 2D is (one sentence)
Phase 2D is a **label-free event-proxy discovery + falsification protocol**: propose multiple event-proxy generators, then keep only those that (i) produce cross-speed consistent templates, (ii) satisfy cadence/IPI sanity, and (iii) beat calibrated negative controls (random events, shuffles) with strong effect size.

## 1) What literature usually does (baseline map)
### A) Supervised / ground-truth-based gait event detection (dominant track)
Most gait-event papers aim to detect **IC/TC (heel-strike/toe-off)** and report ms-level timing error using:
- force plates / pressure insoles / instrumented treadmills as ground truth, and/or
- multiple IMUs on shank/foot/waist.

Common method families:
- rule-based peaks/zero-crossings, slope thresholds
- wavelet-based event detection
- HMM/CRF style phase models
- deep learning seq2seq / temporal models

TODO (thesis writing): add verified citations here (DOI/PMID) for representative supervised + rule-based + deep learning gait-event detection papers.

### B) Oscillator / phase-tracking approaches (phase estimation as the primary object)
There is established work using **phase tracking / adaptive oscillators** (PLL/AFO-like) to estimate gait phase and derive events from phase landmarks:
TODO (thesis writing): add verified citations (AFO / PLL / phase-tracking gait phase estimation).

### C) Unsupervised / “less supervised” event identification
There are works that compare multiple unsupervised-ish heuristics across conditions (often still validated against ground truth):
TODO (thesis writing): add verified citations for “unsupervised heuristic comparisons” (running/walking, different conditions).

### D) Self-supervised gait event detection (emerging)
Some newer work explores self-supervised training setups (still typically anchored to some event definition and/or evaluation protocol):
TODO (thesis writing): add verified citations for self-supervised / weakly-supervised gait event detection from wearable or smartphone IMU.

## 2) What we did (Phase 2D + early Phase 3) in “research-method” terms
### 2.1 The object is not “IC/TC detector” (important framing)
We did **not** claim: “this detects heel-strike/toe-off.”
We did claim: “this generates an **event proxy** that is stable enough to use as **pseudo-labels / training targets** for Phase 3.”

### 2.2 Our falsification-style acceptance questions
We turned “proxy looks good” into three falsifiable questions:
1) **Cross-speed template consistency** (shape): do the event-aligned templates stay similar across slow/normal/fast?
2) **Cadence sanity** (IPI): does event rate behave like gait cadence (slow > normal > fast)?
3) **Not a coincidence** (null): can random events produce similar-looking templates? If yes, we should not trust the proxy.

### 2.3 Calibrated null, not “one random shuffle”
We explicitly treated negative controls as *distributions* (many random seeds), not as one-off checks:
- `corr_random_abs_p99`: “in the worst 1% random seeds, how similar can the random-aligned template look?”
- `rms_ratio_p05`: “in the worst 5% cases, how strong is the real template vs random template?”

Concrete calibration outputs:
- `/Users/jerry/Desktop/THThesis/results/phase2D_null_calibration_run_20260122_1/null_summary.md`

### 2.4 Phase 3 readiness check: “learnability assay”
Before committing to a full Phase 3 model, we ran a minimal test:
If we convert proxy events → window labels, can a simple classifier learn them on held-out datasets?
If it cannot, the proxy is not a good target even if it looks stable.

Concrete outputs:
- `/Users/jerry/Desktop/THThesis/results/phase3_overnight_20260123_002154/summary.md`

## 3) What is likely *novel* here (what to claim)
Be careful: “EMD exists / Hilbert exists / wavelets exist” are **not** novelty.

Our credible novelty is the **framework**:
1) **Label-free proxy selection protocol** with explicit, falsifiable acceptance criteria tied to the needs of Phase 3.
2) **Null-calibrated decision thresholds** (P99/P05 from many random seeds) to control false discoveries from periodic signals.
3) **Learnability gate** as a practical engineering research check: “stable-looking proxy must also be learnable as a training signal.”
4) Cross-speed structure is used as a *design constraint* (not just a dataset split): a proxy that fails across speed is disqualified early.

If we name it, it is essentially:
> “Null-Calibrated Event-Proxy Discovery for Label-Free Pseudo-Labeling (NC-EPD) + Learnability Gate”

## 4) What is *not* novel / where we must not overclaim
- “We used zero-crossings/peaks/phase crossings”: these are classic.
- “We used negative controls”: common in many fields; what’s new is the **seeded null calibration + decision policy**.
- “We found a good proxy”: a result, not a method contribution (the contribution is how we justified it under no labels).

## 5) Cross-check vs related work (do we contradict it?)
We are **compatible** with event-detection literature because:
- We do not claim physiological event identity (IC/TC) without ground truth.
- Our outputs can be used later as pseudo-labels; later chapters can compare timing to known IC/TC signatures if we add optional validation.

We do **differ** in emphasis:
- Literature optimizes timing accuracy to ground truth; we optimize “usable training signal” under no labels, with falsification against nulls.

## 6) Remaining risks / what to add if we want the thesis to look “research-grade”
### A) Ablation to avoid “this is just bandpass + zero-crossing”
Add an explicit non-EMD baseline (same bandpass, direct zero-crossing) and show:
- either it fails a null criterion or it is less learnable,
- or it becomes a strong competitor (then we simplify the method and claim novelty in the protocol, not EMD).

### B) External validity checks (minimal)
To defend “not dataset-specific”, we should add at least one:
- different phone placement / orientation,
- different subject/session,
- or different recording environment.

### C) Physiological plausibility mapping (optional but strengthens narrative)
Once a proxy is accepted, provide a **hypothesis** of its biomechanical meaning and test it with limited spot-checks.
