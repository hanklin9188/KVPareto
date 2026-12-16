import sys
from pathlib import Path

from nanovllm import LLM
from transformers import AutoConfig

from layer_native import DATA, B, N, timed
from layer_native import quality as replay
from layer_solver import capture, plan
from output_probe import probe
from output_select import catalogue, choose
from portable_search import quality, save
from snapshot import tokens_from_file


def main():
    model, path = sys.argv[1:]
    root = Path(path)
    if (root / "locked.json").exists():
        raise FileExistsError(root / "locked.json")
    n = AutoConfig.from_pretrained(model).num_hidden_layers
    rows = catalogue(n)
    root.mkdir(parents=True, exist_ok=True)
    plan(root, "fixed", rows[1])
    engine = LLM(
        model,
        max_num_seqs=B,
        max_model_len=N,
        max_num_batched_tokens=B * N,
        metric_stream=True,
        metric_cache=str(root / "fixed"),
    )
    ids = tokens_from_file(
        DATA / "wikitext-validation.arrow", engine.tokenizer, 16 * (N + 1)
    ).view(16, -1)[8:, : N - 127]
    losses = []
    for prompt in ids.tolist():
        losses.append(probe(engine, prompt, rows))
        print("probe", len(losses), losses[-1][:2], flush=True)
    save(root / "losses.json", losses)
    index = choose(losses, n)
    plan(root, "swap", rows[index])
    from output_select import accept

    def evaluate(mode, split):
        capture(engine, root, mode)
        t = timed(engine, split)
        replay(engine, root, mode, split)
        q = quality(root / split, mode, 2, N)
        print(mode, split, t["tps"], q["kl"], q["delta_pct"], flush=True)
        return {**t, **q}

    validation = {k: evaluate(k, "validation") for k in ("fixed", "swap")}
    save(
        root / "locked.json",
        {"index": index, "choice": accept(validation), "validation": validation},
    )
    save(root / "test.json", {k: evaluate(k, "test") for k in ("swap", "fixed")})


if __name__ == "__main__":
    main()
