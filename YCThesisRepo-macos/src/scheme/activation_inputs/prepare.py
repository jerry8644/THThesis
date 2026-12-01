from transformers import AutoTokenizer

from .capture import MODELS_DIR, capture_activation_inputs
from .token_selection import read_dataset_paragraphs, select_dataset_segment


_DATASET_PATHS = {
    "wikitext2_test": MODELS_DIR.parent / "dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw",
}
_ACTIVATION_NAMES = {"gpt2": "gelu"}


def prepare_activation_inputs(config, rng):
    """Return the activation input record, or None if the dataset is too short."""
    model_name = config["model"]
    activation_name = _ACTIVATION_NAMES[model_name]
    input_source = config["input_source"]
    dataset_name = input_source["dataset"]
    token_count = input_source["token_count"]

    paragraphs = read_dataset_paragraphs(_DATASET_PATHS[dataset_name])
    tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR / model_name, local_files_only=True)
    selection = select_dataset_segment(paragraphs, tokenizer, token_count, rng)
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
