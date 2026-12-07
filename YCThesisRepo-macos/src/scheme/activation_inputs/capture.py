from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _gpt2_activation_layers(model):
    return [block.mlp.act for block in model.h]


def _pythia_activation_layers(model):
    return [block.mlp.act for block in model.layers]


def _llama_activation_layers(model):
    return [block.mlp.act_fn for block in model.layers]


MODEL_SETTINGS = {
    "gpt2": {"activation": "gelu", "layers": _gpt2_activation_layers},
    "pythia-70m": {"activation": "gelu", "layers": _pythia_activation_layers},
    "Llama-3.2-1B": {"activation": "silu", "layers": _llama_activation_layers},
}


def capture_activation_inputs(model_name, context_tokens, selected_positions):
    """Run a local model and return selected activation inputs in token, layer, channel order."""
    import torch
    from transformers import AutoModelForCausalLM

    settings = MODEL_SETTINGS[model_name]
    model = AutoModelForCausalLM.from_pretrained(
        MODELS_DIR / model_name,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).base_model.eval()
    model_tokens = context_tokens
    model_positions = selected_positions
    if model.config.model_type == "llama":
        model_tokens = [model.config.bos_token_id, *context_tokens]
        model_positions = [position + 1 for position in selected_positions]

    token_ids = torch.tensor([model_tokens], dtype=torch.long)
    layer_values = []

    def collect_inputs(_activation, args):
        layer_values.append(args[0][0, model_positions].tolist())

    activation_layers = settings["layers"](model)
    hooks = [
        layer.register_forward_pre_hook(collect_inputs) for layer in activation_layers
    ]
    try:
        with torch.inference_mode():
            model(input_ids=token_ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()

    return [
        {
            "position": position,
            "layers": [
                {"layer": layer, "values": values[token_index]}
                for layer, values in enumerate(layer_values)
            ],
        }
        for token_index, position in enumerate(selected_positions)
    ]
