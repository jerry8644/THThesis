# Evaluate SiLU approximation on native SiLU models

The primary study will evaluate Hermite-LUT SiLU approximation on models originally trained with SiLU and on their observed activation-input distributions. GPT-2/GELU artifacts may remain as prior-work context or controls, but replacing GPT-2's GELU with SiLU will not serve as the main experiment because it would conflate activation replacement with approximation error and weaken model-level conclusions.
