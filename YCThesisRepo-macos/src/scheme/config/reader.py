import json
import re
from pathlib import Path


_STRING_OR_COMMENT = re.compile(r'("(?:[^"\\\r\n]|\\[^\r\n])*")|//[^\r\n]*')


def read_config(path):
    """Read a JSON configuration with // comments."""
    return parse_config(Path(path).read_text(encoding="utf-8-sig"))


def parse_config(text):
    text = _STRING_OR_COMMENT.sub(lambda match: match.group(1) or "", text)
    return json.loads(text)
