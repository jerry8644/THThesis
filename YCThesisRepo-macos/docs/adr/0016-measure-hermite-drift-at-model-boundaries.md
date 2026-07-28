# Measure Hermite drift at four model boundaries

The paired evaluation records error at exact-versus-Hermite SiLU, the resulting SwiGLU product, the MLP down-projection output, and final language-model output. Primary conclusions use token-weighted NLL, perplexity, next-token ranking, and LAMBADA last-word accuracy, while layerwise errors, logits error, KL divergence, and Top-k overlap explain how the observed model-level change developed. This extends YCRepo's model-level comparison without treating a tiny activation error as sufficient evidence of unchanged model quality.
