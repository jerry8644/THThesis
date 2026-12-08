from pathlib import Path


def _select_token_positions(tokens, token_count, rng):
    """Sample from a segment with at least token_count tokens.

    context_tokens: Tokens the model reads, from the start of the segment
        through the last selected token.
    selected_positions: Zero-based positions whose activation inputs are saved.
    """
    start = rng.randrange(len(tokens) - token_count + 1)
    end = start + token_count

    context_tokens = tokens[:end]
    selected_positions = list(range(start, end))
    return context_tokens, selected_positions


def select_dataset_segment(dataset_path, tokenizer, token_count, rng):
    """Read a line-based dataset and return the paragraph index, context tokens, and positions.

    paragraph_index starts at zero after skipping blanks and headings marked
    with =. Return None if no paragraph has enough tokens.
    """
    paragraphs = []
    with Path(dataset_path).open(encoding="utf-8") as dataset:
        for line in dataset:
            paragraph = line.strip()
            if paragraph and not (paragraph.startswith("=") and paragraph.endswith("=")):
                paragraphs.append(paragraph)

    paragraph_indices = list(range(len(paragraphs)))
    rng.shuffle(paragraph_indices)
    for paragraph_index in paragraph_indices:
        tokens = tokenizer.encode(paragraphs[paragraph_index], add_special_tokens=False)
        if len(tokens) >= token_count:
            context_tokens, selected_positions = _select_token_positions(tokens, token_count, rng)
            return paragraph_index, context_tokens, selected_positions

    return None
