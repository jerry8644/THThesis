# Use budget 32768 for the canonical SiLU proof

The SiLU canonical experiment will use a Hermite-LUT interval budget of 32,768.

YCThesis uses budget 512 as its small-table model-stability setting and budget 32,768 as its principal high-precision setting for same-table-size accuracy, same-accuracy table-size analysis, and measured Halo2 proving-cost evaluation. Budget 8192 appears in the configuration table but is not the basis of the thesis's principal findings.

Budget 32,768 is carried forward to align the SiLU Engineering Port with the thesis's high-precision experiment. This does not claim that 32,768 is universally optimal for SiLU; the LUT domain and fixed-point scales must still be regenerated from the selected LLaMA-2-7B input.
