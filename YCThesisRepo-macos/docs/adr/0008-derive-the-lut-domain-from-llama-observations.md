# Derive the LUT domain from LLaMA observations

The SiLU LUT input domain will not automatically inherit the GELU experiment's `[-64, 64]` interval. The LLaMA-2-7B sample/layer scan will record the global minimum and maximum across all scanned WikiText-2 sample/layer tensors, and the experiment will use the smallest symmetric power-of-two interval that contains both extrema.

For example, observations contained within `[-22, 35]` lead to `[-64, 64]`, while observations extending to `-70` lead to `[-128, 128]`.

This keeps the fixed-point and interval configuration regular while preventing out-of-domain inputs within the canonical scan. The resulting interval describes the scanned WikiText-2 observations, not a global mathematical bound on SiLU or all possible LLaMA activations.
