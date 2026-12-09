from transformers import AutoTokenizer

from .capture import MODEL_SETTINGS, MODELS_DIR, capture_activation_inputs
from .input_range import check_input_range as check_input_range
from .input_range import check_quantized_input_range as check_quantized_input_range
from .quantization import _quantize_half_away_from_zero, _quantize_nearest_even
from .token_selection import select_dataset_segment


_DATASET_PATHS = {
    "wikitext2_test": MODELS_DIR.parent / "dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw",
}


def activation_input_paths(config):
    return MODELS_DIR / config["model"], _DATASET_PATHS[config["input_source"]["dataset"]]


def prepare_activation_inputs(config, rng):
    """Return the activation input record, or None if the dataset is too short."""
    model_name = config["model"]
    activation_name = MODEL_SETTINGS[model_name]["activation"]
    input_source = config["input_source"]
    dataset_name = input_source["dataset"]
    token_count = input_source["token_count"]

    model_path, dataset_path = activation_input_paths(config)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    selection = select_dataset_segment(dataset_path, tokenizer, token_count, rng)
    if selection is None:
        return None

    paragraph_index, context_tokens, selected_positions = selection
    tokens = capture_activation_inputs(model_name, context_tokens, selected_positions)
    return {
        "schema_version": 1,
        "model": model_name,
        "activation": activation_name,
        "input_source": {"dataset": dataset_name, "paragraph_index": paragraph_index},
        "tokens": tokens,
    }


def _quantize_activation_inputs(activation_inputs, framework):
    framework_name = framework["name"]
    if framework_name in ("th", "yc"):
        return _quantize_nearest_even(activation_inputs, framework)
    if framework_name in ("zktorch", "zktorch_direct_map"):
        return _quantize_half_away_from_zero(activation_inputs, framework)
    raise KeyError(framework_name)


def check_and_quantize_inputs(activation_inputs, framework, lower, upper, *, table):
    input_range = check_input_range(activation_inputs or {"tokens": []}, lower, upper)
    if not input_range["within_range"]:
        raise ValueError("Activation inputs do not fit the configured input range")

    quantized_inputs = _quantize_activation_inputs(activation_inputs, framework)
    quantized_range = check_quantized_input_range(quantized_inputs, table)
    if not quantized_range["within_range"]:
        raise ValueError("Quantized activation inputs do not fit the lookup table")

    return quantized_inputs, input_range, quantized_range
