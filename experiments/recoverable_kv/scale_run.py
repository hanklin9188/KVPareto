"""Open-loop, token-ID based generation. One backend and checkpoint per process."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path


class Nano:
    def __init__(self, path, arm, batch=4, budget=0.9):
        from nanovllm import LLM, SamplingParams

        self.params = SamplingParams
        e = self.e = LLM(
            path,
            max_model_len=8192,
            max_num_seqs=batch,
            max_num_batched_tokens=8192,
            exact_batch_cache=True,
            gpu_memory_utilization=budget,
            kv_policy={
                "packed": "k8v8",
                "exit": "k8v8",
                "qc7": "qc7",
                "k_off": "k8v8",
                "q_off": "qc7",
            }.get(arm),
            kv_schedule="offline"
            if arm in ("dense", "k_off", "q_off")
            else "interactive",
            kv_early_exit=arm in ("exit", "qc7", "k_off", "q_off"),
        )
        e.model_runner.sampler = lambda logits, temps: logits.argmax(-1)
        self.events = []
        self.map = {}
        post = e.scheduler.postprocess

        def emit(seqs, tokens, prefill):
            post(seqs, tokens, prefill)
            self.events.extend(
                (self.map[s.seq_id], token)
                for s, token in zip(seqs, tokens, strict=True)
            )

        e.scheduler.postprocess = emit

    def submit(self, i, p, n):
        self.e.add_request(p, self.params(max_tokens=n, ignore_eos=True))
        self.map[self.e.scheduler.waiting[-1].seq_id] = i

    def step(self):
        self.events.clear()
        self.e.step()
        return self.events

    def reset(self):
        self.e.scheduler.block_manager.hash_to_block_id.clear()


class VLLM:
    def __init__(self, path, batch=4, fp8=False, audit=False, weight_fp8=False):
        from vllm import LLM, SamplingParams

        self.params = SamplingParams
        self.llm = LLM(
            model=path,
            dtype="bfloat16",
            max_model_len=8192,
            max_num_seqs=batch,
            max_num_batched_tokens=8192,
            enable_prefix_caching=False,
            **(
                {"logits_processors": ["flagship_processors:VTeacher"]} if audit else {}
            ),
            **({"kv_cache_dtype": "fp8"} if fp8 else {}),
            **({"quantization": "fp8"} if weight_fp8 else {}),
            gpu_memory_utilization=0.88,
            language_model_only=True,
            compilation_config={
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": sorted(
                    {n for n in [1, 2, 4, 8, batch] if n <= batch}
                ),
                "mode": 0,
            },
        )
        self.e = self.llm.llm_engine

    def submit(self, i, p, n):
        from vllm.sampling_params import RequestOutputKind

        self.e.add_request(
            str(i),
            {"prompt_token_ids": p},
            self.params(
                max_tokens=n,
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
            ),
        )

    def step(self):
        return [
            (int(x.request_id), t)
            for x in self.e.step()
            for t in x.outputs[0].token_ids
        ]

    def reset(self):
        pass


def replay(engine, rows, ids):
    engine.reset()
    prompts = []
    at = 0
    for _, n, _ in rows:
        prompts.append(ids[at : at + n])
        assert len(prompts[-1]) == n
        at += n
    times = [[] for _ in rows]
    tokens = [[] for _ in rows]
    sent = []
    active = set()
    start = time.perf_counter()
    while len(sent) < len(rows) or active:
        while (
            len(sent) < len(rows) and time.perf_counter() - start >= rows[len(sent)][0]
        ):
            i = len(sent)
            sent.append(time.perf_counter() - start)
            active.add(i)
            engine.submit(i, prompts[i], rows[i][2])
        if not active:
            time.sleep(max(0, rows[len(sent)][0] - (time.perf_counter() - start)))
            continue
        events = engine.step()
        now = time.perf_counter() - start
        for i, t in events:
            assert i in active
            times[i].append(now)
            tokens[i].append(t)
            if len(tokens[i]) == rows[i][2]:
                active.remove(i)
    return {
        "seconds": now,
        "times": times,
        "sent": sent,
        "first": [t[0] for t in tokens],
        "hash": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def main():
    model, arm = sys.argv[1:]
    if model != "llama":
        raise ValueError("Use llama")
    path = os.environ["LARGE"]
    root = Path(os.environ["OUT"])
    ids = json.loads((root / (model + ".ids")).read_text())
    trace = json.loads((root / "trace.json").read_text())
    fixed = [[0, 8064, 128]] * 4
    workloads = {
        "fixed": fixed,
        "azure": trace,
        "burst": [[t / 4, n, m] for t, n, m in trace],
    }
    if arm == "vllm":
        e = VLLM(path)
    elif arm in ("sglang", "trt"):
        from scale_async import Async

        e = Async(arm, path)
    else:
        e = Nano(path, arm)
    result = {
        "model": model,
        "revision": Path(path).name,
        "arm": arm,
        "inputs": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "runs": {},
    }
    for mode, rows in workloads.items():
        if mode != "fixed" and arm in ("dense", "packed"):
            continue
        if mode != "burst":
            replay(e, rows if mode == "fixed" else [[0, n, 3] for _, n, _ in rows], ids)
        runs = result["runs"][mode] = []
        for _ in range(3 if mode == "fixed" else 1):
            r = replay(e, rows, ids)
            runs.append(r)
            print(
                model,
                arm,
                mode,
                r["seconds"],
                sum(m for _, _, m in rows) / r["seconds"],
                r["first"][:4],
                flush=True,
            )
            (root / f"{model}_{arm}.json").write_text(json.dumps(result) + "\n")

    if arm in ("sglang", "trt"):
        e.close()
    elif os.environ.get("LLAMA_AUDIT") == "1":
        import torch
        from scale_quality import score

        torch.set_num_threads(6)
        score(e.e, root, model, arm)


if __name__ == "__main__":
    main()
