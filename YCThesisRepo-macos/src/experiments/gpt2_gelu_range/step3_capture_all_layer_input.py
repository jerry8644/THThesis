import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
captured = {}


def make_capture_hook(layer_index):
    def capture_gelu_input(module, inputs):
        gelu_input = inputs[0].detach()
        captured[layer_index] = gelu_input

    return capture_gelu_input


hook_handles = []

for layer_index, block in enumerate(model.transformer.h):
    gelu = block.mlp.act
    hook = gelu.register_forward_pre_hook(make_capture_hook(layer_index))
    hook_handles.append(hook)

text = "The meaning of life is"
encoded = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    model(**encoded)

for hook_handle in hook_handles:
    hook_handle.remove()

for layer_index in range(len(model.transformer.h)):
    gelu_input = captured[layer_index]
    print(
        "Layer",
        layer_index,
        "shape",
        gelu_input.shape,
        "min",
        gelu_input.min().item(),
        "max",
        gelu_input.max().item(),
    )
