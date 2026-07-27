# Cap the canonical input at 16 tokens

The canonical LLaMA-2-7B activation extraction will use a maximum input length of 16 tokens and will retain the complete gate-projection tensor for the selected layer.

LLaMA-2-7B produces 11,008 scalar SiLU inputs per token, so this yields 176,128 inputs. That is close to, but does not exceed, the existing YCRepo canonical workload of 196,608 GPT-2 GELU inputs. Eight tokens would reduce the workload to less than half of the prior experiment, while 32 tokens would increase it to roughly 1.8 times the prior workload and could force a larger Halo2 row domain.

Sixteen is therefore an engineering-port workload choice, not a claim that 16-token contexts represent general LLaMA usage or that powers of two are required for token length.
