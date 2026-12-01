from pathlib import Path

import torch
from transformers import AutoModel


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _gpt2_activation_layers(model):
    return [block.mlp.act for block in model.h]


_ACTIVATION_LAYERS = {"gpt2": _gpt2_activation_layers}


def capture_activation_inputs(model_name, context_tokens, selected_positions):
    """Run a local model and return selected activation inputs in token, layer, channel order."""
    get_activation_layers = _ACTIVATION_LAYERS[model_name]
    model = AutoModel.from_pretrained(
        MODELS_DIR / model_name,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    token_ids = torch.tensor([context_tokens], dtype=torch.long)
    layer_values = []

    def collect_inputs(_activation, args):
        layer_values.append(args[0][0, selected_positions].tolist())

    hooks = [layer.register_forward_pre_hook(collect_inputs) for layer in get_activation_layers(model)]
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
