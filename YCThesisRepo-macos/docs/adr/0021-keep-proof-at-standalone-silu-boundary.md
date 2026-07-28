# Keep the proof at the standalone SiLU boundary

The extension evaluates error through the full SwiGLU product, MLP output, and LLaMA language-model outputs, but each budget's MockProver and Production Proof Run continues to prove only the circuit-faithful Hermite-LUT SiLU computation. This matches YCRepo's separation of model-level evaluation from activation proof. Proving up-projection, gated multiplication, down-projection, or the full model would require a separate ZKML architecture and must not be implied by the SwiGLU evaluation results.
