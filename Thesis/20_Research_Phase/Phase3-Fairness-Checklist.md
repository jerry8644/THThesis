# Phase 3 Fairness Checklist (Comparisons)

Use this checklist to ensure Phase 3 comparisons are fair, reproducible, and defensible against concerns about selective tuning.

## 1. Required Baselines (Must Include)
- **Bandpass + zero-cross baseline**
  - Apply a fixed bandpass filter, then detect zero crossings.
  - Use the same sampling rate and preprocessing as the main method.
- **Classic peak heuristic**
  - Implement a traditional peak-finding approach (e.g., thresholded peak detection with minimum distance constraints).
  - Keep thresholds and windowing fixed across datasets unless explicitly justified.
- **Simple supervised baseline trained on proxy labels**
  - Use a lightweight model (e.g., logistic regression, shallow MLP) trained on proxy labels.
  - Proxy labels must be defined a priori and be the same across all comparisons.

## 2. Hyperparameter Controls
- **Preprocessing parity**
  - Same input sampling rate, normalization, and windowing for all methods.
  - If any method requires different preprocessing, document why and quantify its impact.
- **Fixed search space**
  - Define hyperparameter ranges before experiments.
  - Do not expand ranges post hoc based on observed results.
- **Tuning budget**
  - Match tuning effort across methods (e.g., equal number of trials or grid size).
  - If one method needs more tuning, cap it to the same budget or report sensitivity.
- **Single validation protocol**
  - Use the same cross-validation or holdout scheme for all methods.
  - Avoid reusing test data for tuning.
- **Random seeds**
  - Use identical or matched seeds for stochastic methods.
  - Report the number of runs and seed policy.

## 3. Reporting Uncertainty (Required)
- **Mean ± SD**
  - Report mean and standard deviation across runs or folds for all metrics.
- **Conservative percentiles**
  - Report at least the 10th/90th or 5th/95th percentile for each metric.
  - Clearly state percentile definitions and sample size.
- **Run counts**
  - Provide the exact number of runs/folds used for each method.

## 4. Logging to Avoid “Tuning Until It Works”
- **Pre-registered settings**
  - Log the full hyperparameter grid/search space and justify it.
- **All trials recorded**
  - Save and report every tried configuration, not just the best.
- **Selection rule**
  - Define the model selection criterion in advance (e.g., highest mean validation F1).
- **Frozen test set**
  - Keep test metrics hidden until all tuning decisions are finalized.
- **Configuration provenance**
  - Record code version, commit hash, and random seed per run.

## 5. Comparison Summary Table (Recommended)
- Include a table listing each method, tuning budget, validation protocol, and reported uncertainty.
- Clearly flag any deviations from the checklist with rationale.
