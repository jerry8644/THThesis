# Phase 3 Risk Analysis: Alternative Event-Proxy Mechanisms for Gait IMU Signals

## Scope
This note proposes **non-duplicate** event-proxy mechanisms beyond Phase 2-A for gait IMU signals, focusing on **Phase 3 learnable inputs**. Each method is framed as an event-proxy *generator* rather than a direct detector, to keep the hypothesis minimal and falsifiable.

## Candidate Methods (3–4)

### 1) Adaptive Oscillator / PLL Phase Locking
**Core idea:** Fit a lightweight adaptive oscillator (PLL or Kuramoto-style single-oscillator) to the dominant gait rhythm in a chosen axis or composite signal. Use the oscillator phase (0–2π) as the learnable proxy; gait events correspond to specific phase landmarks (e.g., phase=0 at max forward acceleration).

**Distinct vs common gait event detection:**
- Not a peak/threshold rule or fixed bandpass. The proxy is **continuous phase** derived from a *tracking* oscillator that can follow cadence drift.
- Instead of a fixed template, it provides a **phase estimate with dynamic frequency update**, enabling event timing even when waveforms are not stable.

**Minimal falsifiable validation plan (existing negative controls):**
- **Shuffled anchor/target:** Correlate PLL phase with a chosen target (e.g., heuristic extrema or pseudo-events). Shuffling should collapse phase–target alignment (phase landmarks become uniform). Expected: phase-to-event concentration disappears under shuffle.
- **IPI monotonicity:** Compute inter-phase-intervals (e.g., time between phase wraps). Expect monotonic reduction in IPI with increasing speed (slow→fast). A failure indicates poor cadence tracking.
- **Cross-speed invariance:** Phase landmarks should map to similar *relative* waveform locations across speeds; variance of phase-at-peak should be low. Expect stable phase landmarking across speeds.

---

### 2) Hilbert Instantaneous Phase Coherence
**Core idea:** Apply band-limited analytic signal (Hilbert transform) to extract instantaneous phase from the gait band, then use **phase-coherence** or **phase resets** to define event proxies (e.g., phase=π/2 crossing with maximal envelope).

**Distinct vs common gait event detection:**
- Uses **analytic signal phase** rather than peaks/zero-crossings. It can produce a **continuous phase** even when amplitude is variable.
- Separates *phase* and *amplitude envelope*, allowing events to be anchored to phase coherence rather than amplitude extremes.

**Minimal falsifiable validation plan:**
- **Shuffled anchor/target:** Align phase crossings with heuristic events; shuffle should remove alignment (phase histogram flattens). Expected: coherence drops to near-uniform.
- **IPI monotonicity:** Evaluate phase wrap intervals across speeds. Expect monotonic decrease with speed; failure implies phase instability or poor band selection.
- **Cross-speed invariance:** Phase-at-event (e.g., phase of max bandpass envelope) should be consistent across speeds. Expect low circular variance for the chosen landmark.

---

### 3) Unsupervised Circular Manifold / Phase Embedding
**Core idea:** Train an unsupervised temporal embedding (e.g., contrastive predictive coding or time-lagged autoencoder) to produce a **2D latent** that traces a **circular manifold** for gait cycles. Event proxies are derived from angular position on the latent circle.

**Distinct vs common gait event detection:**
- Not a direct event detector; it learns a **latent cycle** from self-supervision, then defines events via **latent phase** (angle), not from hand-crafted peaks.
- Uses representation learning to **discover** periodicity even when raw signal lacks obvious templates.

**Minimal falsifiable validation plan:**
- **Shuffled anchor/target:** Map latent angle to heuristic event times; shuffling should destroy any concentration of angles at event times. Expected: angle distribution becomes uniform.
- **IPI monotonicity:** Measure latent-cycle duration (time for 2π rotation). Expect monotonic decrease with speed if manifold is capturing cadence.
- **Cross-speed invariance:** Latent angle at heuristic events should be consistent across speeds (low circular variance). Failure suggests the manifold is not gait-specific.

---

### 4) Self-Supervised Phase Regression (Pseudo-Phase Teacher)
**Core idea:** Generate a weak phase signal (e.g., from PLL or Hilbert phase) and train a small network to regress **phase** from raw IMU windows, effectively denoising and learning a robust phase proxy. Use model outputs as learnable inputs to downstream steps.

**Distinct vs common gait event detection:**
- Uses **self-supervised regression** of a continuous phase target, not discrete event labels. This decouples learning from explicit event annotations.
- The proxy can learn to fuse multi-axis signals and stabilize phase even when the teacher is noisy.

**Minimal falsifiable validation plan:**
- **Shuffled anchor/target:** If pseudo-phase targets are shuffled, the model should fail to learn (phase prediction collapses); alignment to heuristic events should vanish. Expected: low phase coherence to events.
- **IPI monotonicity:** Predicted phase wrap intervals should decrease with speed; if not, the model is not learning cadence.
- **Cross-speed invariance:** Predicted phase at heuristic events should remain consistent across speeds (low circular variance). Expect invariance if model is learning gait-locked phase.

---

## Recommended Next Method to Implement Locally First
**Recommendation:** **Adaptive Oscillator / PLL Phase Locking**.

**Why first:**
- Minimal engineering overhead: single-axis input, simple update rules, no training.
- Produces a **continuous, interpretable phase** for immediate validation with existing controls.
- Serves as a clean teacher signal for the self-supervised phase regression method later.

**First implementation sketch:**
- Choose the axis already supported by Phase 2-A (e.g., the most gait-consistent axis).
- Apply a narrow gait band (0.5–3 Hz) or use a low-pass prefilter.
- Fit an adaptive oscillator (PLL) to track phase and frequency.
- Compute phase wrap intervals and phase-at-heuristic-event histograms.

If PLL phase meets monotonicity + invariance checks and fails under shuffle, proceed to phase regression as the next Phase 3 step.
