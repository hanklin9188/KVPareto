from pathlib import Path

import torch


def tokens_from_file(path, tokenizer, count):
    if Path(path).suffix == ".arrow":
        import pyarrow as pa

        with pa.memory_map(str(path), "r") as source:
            texts = pa.ipc.open_stream(source).read_all()["text"].to_pylist()
    else:
        texts = Path(path).read_text().splitlines()
    tokens = []
    for text in texts:
        if text and text.strip():
            tokens.extend(tokenizer.encode(text + "\n", add_special_tokens=False))
        if len(tokens) >= count:
            break
    if len(tokens) < count:
        raise ValueError("Not enough tokens")
    return torch.tensor(tokens[:count], device="cuda", dtype=torch.long)
