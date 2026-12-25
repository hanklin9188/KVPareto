import os
from pathlib import Path

from snapshot import tokens_from_file
from tokenizers import Tokenizer

OUT = Path(os.environ["OUT"])


def ids(split, n):
    t = Tokenizer.from_file(os.environ["LARGE"] + "/tokenizer.json")

    class Encoder:
        def encode(self, text, **kw):
            return t.encode(text, **kw).ids

    return tokens_from_file(
        Path(os.environ["DATA"]) / f"wikitext-{split}.arrow", Encoder(), n
    ).tolist()
