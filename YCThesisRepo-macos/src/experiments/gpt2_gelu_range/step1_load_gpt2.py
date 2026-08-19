from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


MODEL_NAME = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

print("Transformer layers", len(model.transformer.h))
print("Layer 0 activation", model.transformer.h[0].mlp.act)
print("Configured activation:", model.config.activation_function)