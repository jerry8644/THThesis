# Interpret perplexity as one-sided non-degradation

Status: Accepted.

The model-quality gate uses signed relative perplexity change:

```text
relative ΔPPL <= +0.1%
last-token Top-1 agreement >= 0.99
```

Lower perplexity is not a quality regression, so a negative relative change
passes the PPL component even when its magnitude is greater than `0.1%`.
Negative changes remain directional observations and are not evidence that
the approximation improved the pretrained model.

This corrects the two-sided interpretation in ADR 0020. It does not change
the numerical threshold after observing the results; it fixes which
direction represents degradation. Derived pass/fail summaries, budget
frontiers, charts, and reports must be regenerated from the existing raw
measurements.
