# Extract unquantized FP32 LLaMA activations

The canonical activation scan and extraction will run LLaMA-2-7B without 4-bit or 8-bit weight quantization, use FP32 model execution, and save the captured pre-SiLU gate-projection values as float32.

This mirrors YCRepo's GPT-2 pipeline, which loads the model without low-bit quantization or mixed-precision controls and explicitly converts captured GELU inputs to float32. Only after extraction does the Hermite-LUT pipeline apply its configured fixed-point conversion for witness and circuit use.

Separating model execution precision from circuit fixed-point quantization prevents model-quantization drift from being misreported as SiLU approximation error. The FP32 choice prioritizes methodological continuity over extraction speed.
