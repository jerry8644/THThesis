# Prove standalone SiLU only

The SiLU proof boundary covers the standalone SiLU function evaluated on gate-projection inputs from a Native SiLU Model. Gated-branch multiplication, linear projections, and the rest of the model remain outside the Halo2 circuit; including them would turn the engineering port into a broader gated-MLP or full-inference proof project.
