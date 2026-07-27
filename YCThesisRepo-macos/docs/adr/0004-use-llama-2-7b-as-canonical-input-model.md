# Use LLaMA-2-7B as the canonical activation-input model

The main SiLU experiment will use LLaMA-2-7B as the canonical source of native gate-projection inputs. It is the most defensible literature-aligned choice because it is the reliable common LLaMA benchmark across zkLLM, ZKTorch, and VeriLoRA, uses SwiGLU natively, and avoids the model-label and reproducibility problems surrounding VeriLoRA's claimed LLaMA-3.2-11B experiment.

This decision does not place the full LLaMA model inside the proof boundary. The model supplies representative activation inputs; the Production Proof Run continues to prove only the standalone Hermite-LUT SiLU computation.

Smaller LLaMA models may be used for development checks, but results from them must not replace the canonical LLaMA-2-7B experiment.
