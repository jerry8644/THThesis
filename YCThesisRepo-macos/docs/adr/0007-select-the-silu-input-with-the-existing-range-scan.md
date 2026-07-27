# Select the SiLU input with the existing range-scan method

The canonical SiLU experiment will preserve YCRepo's sample-and-layer selection method rather than reusing the GPT-2 result. The LLaMA-2-7B extraction pipeline will scan every usable WikiText-2 sample under the fixed 16-token cap, observe the pre-SiLU gate-projection tensor at every transformer layer, and select the sample/layer pair with the largest `max(input) - min(input)`.

The same scan will record the global minimum and maximum across all examined sample/layer tensors for LUT-domain construction.

The resulting pair becomes the Observed-Range Stress Input for the SiLU experiment. The previous GPT-2 result, sample 120 at layer 2, is not carried forward because changing the tokenizer, weights, architecture, and activation invalidates its status as the widest-range case.

This preserves the experimental method while allowing the selected sample and layer to change. The selection supports a claim about widest observed input range within the scanned WikiText-2 corpus; it does not establish representativeness or maximum Hermite approximation error.
