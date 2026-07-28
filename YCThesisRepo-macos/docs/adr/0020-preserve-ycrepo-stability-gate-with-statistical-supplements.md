# Preserve the YCRepo stability gate with statistical supplements

Status: Superseded in part by ADR 0036.

This decision originally treated relative perplexity change as a two-sided
absolute difference. ADR 0036 corrects that interpretation to a one-sided
non-degradation criterion while retaining the `+0.1%` maximum increase,
Top-1 threshold, confidence intervals, and LAMBADA supplements.
