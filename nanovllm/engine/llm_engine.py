import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.metric_config = config if config.metric_cache else None
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if self.metric_config and self.metric_config.metric_stream:
            if (not prompt or type(sampling_params.max_tokens) is not int
                    or sampling_params.max_tokens < 1
                    or len(prompt) + sampling_params.max_tokens - 1 > self.metric_config.max_model_len):
                raise ValueError("Request exceeds the streaming KV window or has invalid lengths")
        elif self.metric_config:
            cfg = self.metric_config
            queued = self.scheduler.waiting
            if self.scheduler.running or len(queued) >= cfg.max_num_seqs:
                raise ValueError("Metric cache only accepts one fixed batch at a time")
            if not (type(sampling_params.max_tokens) is int
                    and cfg.max_model_len - 256 <= len(prompt) < cfg.max_model_len
                    and 1 <= sampling_params.max_tokens <= cfg.max_model_len - len(prompt) + 1):
                raise ValueError("Metric cache requires all decode writes in the final page")
            if cfg.max_num_seqs > 1 and not sampling_params.ignore_eos:
                raise ValueError("Batched metric cache requires ignore_eos=True")
            if queued and (len(queued[0]), queued[0].max_tokens) != (len(prompt), sampling_params.max_tokens):
                raise ValueError("Metric batch needs equal prompt and generation lengths")
            self.scheduler.block_manager.hash_to_block_id.clear()
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        if (self.metric_config and not self.metric_config.metric_stream
                and self.scheduler.waiting and len(self.scheduler.waiting) != self.metric_config.max_num_seqs):
            raise ValueError("Metric cache requires exactly max_num_seqs requests")
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if self.metric_config:
            if not self.is_finished() or len(sampling_params) != len(prompts):
                raise ValueError("Use generate on an idle engine with matching sampling parameters")
            if not self.metric_config.metric_stream and len(prompts) != self.metric_config.max_num_seqs:
                raise ValueError("Supply a full fixed batch or enable metric_stream")
        try:
            for prompt, sp in zip(prompts, sampling_params):
                self.add_request(prompt, sp)
        except ValueError:
            if self.metric_config:
                self.scheduler.waiting.clear()
            raise
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
