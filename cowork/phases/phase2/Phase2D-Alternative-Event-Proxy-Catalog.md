# Phase 2-D: Alternative event-proxy catalog (beyond Phase2A peak/template)

Goal: Expand the set of **label-free event-proxy mechanisms** for unlabeled gait IMU signals. Each candidate below provides: (a) proxy output, (b) why distinct vs. common gait-event detection, (c) minimal falsifiable tests using existing controls (shuffled anchor/target, IPI monotonicity, cross-speed invariance), and (d) expected failure signatures. A short recommendation section highlights the top two to implement first.

---

## Status (what we have actually validated so far)
We already ran a Phase2D benchmark + strong negative controls and selected a short list of **Phase3-ready** proxies.

Key evidence artifacts:
- Phase2D decision framing + novelty positioning: `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/Phase2D-Related-Work-and-Novelty.md`
- Null calibration (random-events, 50 seeds) for main candidates: `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_run_20260122_1/null_summary.md`
- Ablation baseline null calibration (bandpass-only zero crossing, 50 seeds): `/Users/jerry/Desktop/THThesis/results/phase2/phase2D_null_calibration_bpzc_20260123_013847/null_summary.md`
- Phase3 “learnability gate” sweep: `/Users/jerry/Desktop/THThesis/results/phase3/phase3_overnight_20260123_002154/summary.md`
- Phase3 ablation (EMD vs bandpass-only): `/Users/jerry/Desktop/THThesis/results/phase3/phase3_ablation_bpzc_20260123_005626/summary.md`

Working takeaways (short):
- `emd_zero_crossing (magnitude)` remains the cleanest **mainline** candidate (passes cadence sanity and has low null similarity tail).
- `derivative_phase (magnitude)` is strong but needs more careful presentation because the null can sometimes look similar in corr.
- A simple `bandpass_zero_crossing (magnitude)` baseline is learnable, but it fails cadence/IPI monotonic sanity and shows a higher null-corr tail than EMD.

## Candidates (10–15)

### 1) Analytic-signal phase crossing (Hilbert phase)
- **(a) Output**: Continuous phase + event times at fixed phase (e.g., phase = 0) with confidence from instantaneous amplitude.
- **(b) Distinct**: Uses a phase surrogate from a band-limited analytic signal rather than explicit peak/threshold detection.
- **(c) Tests**:
  - **IPI monotonicity**: Event IPI should be monotonic across speed (slow > normal > fast).  
  - **Shuffled anchor/target**: Shuffle phase series within windows; cross-speed invariance should degrade if phase is meaningful.
- **(d) Failure signatures**: Phase wraps triggered by noise; unstable phase in low amplitude regions → high IPI variance and speed-order violations.

### 2) Autocorrelation-lag event proxy (cycle anchor)
- **(a) Output**: Event anchors at time points corresponding to local maxima of short-window autocorrelation lag; confidence from peak autocorr magnitude.
- **(b) Distinct**: Events derived from local cycle-lag structure rather than direct signal extrema.
- **(c) Tests**:
  - **Cross-speed invariance**: Lag peak should scale inversely with speed while event count stays consistent in gait-band.  
  - **Shuffled anchor/target**: Shuffle windows; autocorr peak structure should collapse.
- **(d) Failure signatures**: Autocorr peaks dominated by turning segments → multi-modal lag estimates and unstable event counts.

### 3) Wavelet ridge timing (CWT ridge tracking)
- **(a) Output**: Event times at ridge maxima in a gait-band CWT; confidence from ridge energy.
- **(b) Distinct**: Multiscale time-frequency ridge selection; not a direct time-domain peak.
- **(c) Tests**:
  - **IPI monotonicity**: Ridge-event IPI should decrease with speed (slow > normal > fast).  
  - **Cross-speed invariance**: Ridge energy distribution in gait-band should be consistent across speeds after normalization.
- **(d) Failure signatures**: Ridge hopping between harmonics → doubled/halved event rates; IPI bimodality.

### 4) Spectral entropy minima (rhythmicity minima)
- **(a) Output**: Event times at local minima of short-time spectral entropy; confidence from entropy drop magnitude.
- **(b) Distinct**: Uses transient **increase in periodicity** as events (entropy dips), not amplitude peaks.
- **(c) Tests**:
  - **Shuffled anchor/target**: Shuffle within windows; entropy minima should flatten if rhythmicity is destroyed.  
  - **Cross-speed invariance**: Rate of entropy minima should align with gait-band and remain stable across speeds.
- **(d) Failure signatures**: Entropy minima track noise bursts or turning → scattered events; no consistent IPI order.

### 5) State-space phase oscillator (latent phase from linear dynamical system)
- **(a) Output**: Latent phase from a 2D linear state-space (x=cosφ, y=sinφ); events at fixed φ; confidence from latent radius stability.
- **(b) Distinct**: Dynamical systems framing; event times from latent phase rather than signal extrema.
- **(c) Tests**:
  - **Cross-speed invariance**: Phase velocity should scale with speed without large variance.  
  - **IPI monotonicity**: Event spacing derived from phase velocity should be monotonic across speed.
- **(d) Failure signatures**: Latent phase collapses or drifts under non-periodic segments → unstable phase velocity.

### 6) Switching autoregressive (SAR/HMM) rhythm states
- **(a) Output**: Hidden rhythm state sequence; event times when state transitions or when emission phase is maximal; confidence from state posterior.
- **(b) Distinct**: Probabilistic latent-state rhythm segmentation, not deterministic peak detection.
- **(c) Tests**:
  - **Shuffled anchor/target**: Shuffling should lower state persistence and destroy state-aligned IPIs.  
  - **Cross-speed invariance**: State dwell times should scale with speed while state identity remains stable.
- **(d) Failure signatures**: Over-segmentation into too many states; state switching dominated by noise.

### 7) Change-point energy ratio (low/high-band energy crossings)
- **(a) Output**: Event times at crossings of low-band vs high-band energy ratio; confidence from ratio margin.
- **(b) Distinct**: Event defined by **spectral balance change**, not local time-domain extrema.
- **(c) Tests**:
  - **IPI monotonicity**: Ratio-crossing event IPIs monotonic across speed.  
  - **Shuffled anchor/target**: Shuffle disrupts energy ratio time ordering → increased IPI variance.
- **(d) Failure signatures**: Ratio dominated by transient artifacts → spurious bursts and non-gait rates.

### 8) Recurrence-plot diagonal intersections (recurrence structure events)
- **(a) Output**: Event times at intersections of recurrence plot diagonals (local periodic returns); confidence from recurrence density.
- **(b) Distinct**: Uses nonlinear state recurrence rather than amplitude features.
- **(c) Tests**:
  - **Cross-speed invariance**: Recurrence diagonal spacing scales with speed; density consistent across speeds.  
  - **Shuffled anchor/target**: Shuffling reduces diagonal structure → fewer valid events.
- **(d) Failure signatures**: Recurrence dominated by turning/nonstationarity → fragmented diagonals and erratic events.

### 9) Singular Spectrum Analysis (SSA) principal oscillatory component
- **(a) Output**: Event times at peaks of reconstructed dominant SSA component; confidence from variance explained by first pair.
- **(b) Distinct**: Data-driven decomposition without fixed band-pass filters or templates.
- **(c) Tests**:
  - **Cross-speed invariance**: Dominant component frequency should align with gait-band across speeds.  
  - **IPI monotonicity**: Event spacing from SSA component should be monotonic across speed.
- **(d) Failure signatures**: Dominant component captures drift or artifacts → low variance explained in gait-band.

### 10) Empirical Mode Decomposition (IMF zero-crossing proxy)
- **(a) Output**: Event times at zero-crossings or peaks of selected IMF; confidence from IMF energy concentration.
- **(b) Distinct**: Adaptive, data-driven oscillatory decomposition rather than fixed filter + peaks.
- **(c) Tests**:
  - **Shuffled anchor/target**: Shuffling should disrupt IMF periodicity; event rates become unstable.  
  - **Cross-speed invariance**: IMF center frequency should shift with speed in expected direction.
- **(d) Failure signatures**: Mode mixing → inconsistent IMF selection; event counts unstable across windows.

### 11) Prediction-error peaks from self-supervised temporal model (e.g., CPC/TCN)
- **(a) Output**: Event times at local maxima in one-step prediction error; confidence from error z-score.
- **(b) Distinct**: Proxy derived from **surprise/novelty** in learned dynamics, not time-domain extrema.
- **(c) Tests**:
  - **Shuffled anchor/target**: Shuffling should increase prediction error uniformly, flattening event structure.  
  - **IPI monotonicity**: If errors align with gait rhythm, IPI should scale with speed.
- **(d) Failure signatures**: Model learns trivial identity or noise → error spikes at non-gait transients only.

### 12) Masked reconstruction error from self-supervised autoencoder (MAE)
- **(a) Output**: Event times at local minima/maxima of reconstruction error (depending on framing); confidence from error contrast.
- **(b) Distinct**: Proxy from reconstruction residual patterns; not direct signal features.
- **(c) Tests**:
  - **Cross-speed invariance**: Error rhythm should remain periodic across speeds after normalization.  
  - **Shuffled anchor/target**: Shuffling should degrade periodic error pattern.
- **(d) Failure signatures**: Overfitting to noise; reconstruction error flat → no event structure.

### 13) Poincaré section crossings in embedded phase space
- **(a) Output**: Event times when trajectory crosses a fixed section in delay-embedded space; confidence from crossing angle consistency.
- **(b) Distinct**: Event proxy defined in **state-space geometry**, not in raw time domain.
- **(c) Tests**:
  - **IPI monotonicity**: Crossing intervals should scale with speed.  
  - **Shuffled anchor/target**: Shuffled series destroys coherent trajectory → crossings become irregular.
- **(d) Failure signatures**: Embedding dominated by nonstationarity → ambiguous crossings and multi-period ambiguity.

---

## Recommended top 2 to implement first (local constraints)
1) **Analytic-signal phase crossing (Hilbert phase)**: minimal implementation cost (bandpass + Hilbert), interpretable, and directly produces phase + confidence; easy to evaluate with IPI monotonicity and shuffled controls.
2) **SSA principal oscillatory component**: moderate complexity with clear diagnostics (variance explained, component frequency) and avoids heavy model training; should generalize across speeds with a simple cross-speed invariance check.

These two maximize **diversity** (phase-based vs decomposition-based) while keeping implementation and compute modest compared to HMM/SSL models.
