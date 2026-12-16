"""Rebuild the trace from Azure's first 16 conversation requests and local tokens."""

import csv
import json
import os
import sys
from datetime import datetime
from itertools import islice
from pathlib import Path

from tokenizers import Tokenizer

from snapshot import tokens_from_file

root = Path(os.environ["OUT"])
if "--tokens-only" not in sys.argv:
    with open(os.environ["TRACE"]) as f:
        rows = list(islice(csv.reader(f), 1, 17))
    origin = datetime.fromisoformat(rows[0][0])
    trace = [
        [(datetime.fromisoformat(t) - origin).total_seconds(), int(n), int(m)]
        for t, n, m in rows
    ]
    assert len(trace) == 16 and sum(x[2] for x in trace) == 1284
    (root / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
tok = Tokenizer.from_file(os.environ["LARGE"] + "/tokenizer.json")


class Encoder:
    def encode(self, s, add_special_tokens):
        return tok.encode(s, add_special_tokens=add_special_tokens).ids


ids = tokens_from_file(
    Path(os.environ["DATA"]) / "wikitext-test.arrow",
    Encoder(),
    int(os.getenv("TRACE_TOKENS", "40960")),
)
(root / "llama.ids").write_text(json.dumps(ids.tolist()))
