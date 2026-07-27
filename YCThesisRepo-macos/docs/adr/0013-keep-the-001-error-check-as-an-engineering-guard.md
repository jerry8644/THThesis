# Keep the 0.01 error check as an engineering guard

The SiLU witness pipeline will preserve YCRepo's check that reports a pass when maximum absolute approximation error is below 0.01 and a warning otherwise.

This threshold is only a coarse engineering guard against an obviously incorrect function, scale, interval, or witness port. It is not a Halo2 constraint, a thesis-derived high-precision threshold, or sufficient evidence of approximation quality.

The canonical experiment must still record maximum, mean, median, P95, P99, and RMSE error against exact `x * sigmoid(x)`. Any accuracy statement will use those observed values rather than relabeling the 0.01 guard as a research result.
