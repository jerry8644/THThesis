# Use the LLaMA-2-7B base checkpoint

The canonical activation-input model will be the pretrained base checkpoint `meta-llama/Llama-2-7b-hf`, not `meta-llama/Llama-2-7b-chat-hf`.

The base checkpoint aligns with the explicit model identifier in the zkLLM artifact. The chat checkpoint has additional supervised fine-tuning and preference-alignment updates that preserve the architecture but change weights and therefore change the observed pre-SiLU activation distribution.

Using the base model maximizes comparability with the reviewed ZK literature and avoids adding chat-specific post-training as an uncontrolled variable.

The canonical artifact must come from the official gated Hugging Face repository after license acceptance and must be cached locally for reproducible `local_files_only` experiment runs. Unofficial mirrors are not accepted as substitutes for the canonical checkpoint.
