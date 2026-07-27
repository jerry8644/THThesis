# Use WikiText-2 for the SiLU engineering port

The current SiLU Engineering Port will use the WikiText-2 raw-v1 test split
(`wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw`) for development and for its
canonical experiment. It will preserve file order and treat each
non-whitespace line as one sample, matching the existing YCRepo scan. C4
evaluation is not part of the completion criteria.

This preserves the existing YCRepo dataset preparation, prompt filtering, activation extraction, and experiment packaging workflow, reducing simultaneous changes while the model and activation are migrated from GPT-2/GELU to LLaMA-2-7B/SiLU.

WikiText-2 is selected for engineering continuity and reproducibility, not because it represents LLaMA-2's training distribution. Future work may add C4 without invalidating the engineering-port result.
