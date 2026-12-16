"""Native API validation, first tail position, last tail position and reuse."""

import sys

import torch

from nanovllm import LLM, SamplingParams


def main():
    llm = LLM(
        sys.argv[1],
        metric_cache=sys.argv[2],
        metric_mma=True,
        max_num_seqs=2,
        max_model_len=1024,
        max_num_batched_tokens=2048,
    )
    valid = SamplingParams(max_tokens=3, ignore_eos=True)
    for lengths, sp in [
        ([768], valid),
        ([768, 769], valid),
        ([767, 767], valid),
        ([1023, 1023], valid),
        ([768, 768], SamplingParams(max_tokens=2)),
    ]:
        try:
            llm.generate([[100] * n for n in lengths], sp, use_tqdm=False)
        except ValueError:
            assert llm.is_finished()
        else:
            raise AssertionError(lengths)

    def run(length):
        torch.manual_seed(123)
        result = llm.generate([[i] * length for i in (105, 106)], valid, use_tqdm=False)
        assert all(len(r["token_ids"]) == 3 for r in result)
        return result

    first = run(768)
    run(1022)
    assert run(768) == first
    print("Native validation and graph reuse passed")


if __name__ == "__main__":
    main()
