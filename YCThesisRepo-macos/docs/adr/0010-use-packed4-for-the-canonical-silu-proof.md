# Use packed4 for the canonical SiLU proof

The canonical budget-32768 SiLU Production Proof Run will use the packed4 circuit layout.

In YCThesis's budget-32768 experiment, packed2 has a slightly lower measured proving time, while packed4 reduces the proving parameter from `k = 17` to `k = 16` and is the layout used for the thesis's principal high-precision comparison. Packed8 and packed16 are dominated by the 32,768-row lookup tables and add circuit-width and proof-size overhead without reducing `k`.

Packed4 is selected for experimental continuity, not as a claim that it will remain the fastest layout after the activation, input tensor, and LUT domain change to SiLU.
