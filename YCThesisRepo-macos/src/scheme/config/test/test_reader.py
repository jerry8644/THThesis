import json

from config.reader import read_config


def test_reads_original_values_with_comments(tmp_path):
    config = tmp_path / "example.jsonc"
    config.write_text(
        """{
  // TH experiment
  "framework": { "name": "th", "activation_per_row": 2, "conversion_per_row": 4 },
  "model": "gpt2", // Local model
  "input_source": { "dataset": "wikitext2_test", "token_count": 1 }
}
""",
        encoding="utf-8",
    )

    assert read_config(config) == {
        "framework": {"name": "th", "activation_per_row": 2, "conversion_per_row": 4},
        "model": "gpt2",
        "input_source": {"dataset": "wikitext2_test", "token_count": 1},
    }
