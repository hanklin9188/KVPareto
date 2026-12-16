"""Re-evaluate a newly selected layout on the same 128 retrieval prompts."""

import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

from calibration import N, digest, setup
from native_loop import read, save
from qc_design import design
from qc_measure import retrieval
from retrieval_probe import probes


@torch.inference_mode()
def main():
    args, model, tokens = setup()
    root = args.out
    key = read(root / "reserve.json")["winner"]
    if key is None:
        return
    state = torch.load(root / "geometry.pt", map_location="cuda", weights_only=True)
    assert state["hash"] == digest(tokens("validation", N))
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    indices = [*range(40, 104), *range(136, 200)]
    table = design()
    # Existing QC test predictions already cover the original finalists.
    known = read(Path(__file__).parent / "results/qc/test.json")["retrieval"][0][
        "answers"
    ]
    needed = {key, read(root / "locked.json")["winner"]} - set(known) - {None}
    plans = {k: table[k] for k in sorted(needed)}
    if not plans:
        return
    results = []
    for i, ids, target in probes(
        Path(os.getenv("LONG_DIR", "../../artifacts/mixed")), tok, indices
    ):
        answer = retrieval(
            model, tok, torch.tensor(ids, device="cuda"), target, state["layers"], plans
        )
        results.append({"index": i, **answer})
        torch.cuda.empty_cache()
        print("retrieval", i, flush=True)
    assert len(results) == len(indices)
    save(root / "retrieval.json", results)


if __name__ == "__main__":
    main()
