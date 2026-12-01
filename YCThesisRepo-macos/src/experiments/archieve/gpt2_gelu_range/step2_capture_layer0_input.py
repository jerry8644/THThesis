import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
captured = {}


def capture_gelu_input(module, inputs):
    gelu_input = inputs[0].detach()
    captured["layer0"] = gelu_input


layer_0_gelu = model.transformer.h[0].mlp.act
hook_handle = layer_0_gelu.register_forward_pre_hook(capture_gelu_input)
text = "The meaning of life is"
encoded = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    model(**encoded)

hook_handle.remove()
gelu_input = captured["layer0"]

print("GELU input shape:", gelu_input.shape)
