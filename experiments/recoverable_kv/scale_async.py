"""Adapt official streaming Python APIs to the common open-loop driver."""

import asyncio


class Async:
    def __init__(self, arm, path, batch=4, audit=False, weight_fp8=False):
        self.arm = arm
        self.audit = audit
        self.tasks = []
        self.events = []
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        if arm == "sglang":
            from sglang import Engine

            self.engine = Engine(
                model_path=path,
                **({"quantization": "fp8"} if weight_fp8 else {}),
                context_length=8192,
                dtype="bfloat16",
                max_running_requests=batch,
                chunked_prefill_size=8192,
                max_prefill_tokens=8192,
                disable_radix_cache=True,
                **({"enable_custom_logit_processor": True} if audit else {}),
                mem_fraction_static=0.88,
                skip_tokenizer_init=True,
                stream_interval=1,
                cuda_graph_max_bs_decode=batch,
                cuda_graph_backend_prefill="disabled",
                attention_backend="triton",
                sampling_backend="pytorch",
            )
        else:
            from tensorrt_llm import LLM, SamplingParams
            from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

            self.params = SamplingParams
            self.engine = LLM(
                model=path,
                backend="pytorch",
                dtype="bfloat16",
                max_batch_size=batch,
                max_seq_len=8192,
                max_num_tokens=8192,
                skip_tokenizer_init=True,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, max_tokens=8192 * batch
                ),
                cuda_graph_config=CudaGraphConfig(
                    batch_sizes=list(range(1, batch + 1))
                ),
            )

    async def consume(self, i, p, n):
        if self.arm == "sglang":
            kwargs = {}
            if self.audit:
                from flagship_processors import STeacher

                kwargs["custom_logit_processor"] = STeacher.to_str()
            stream = await self.engine.async_generate(
                **kwargs,
                input_ids=p,
                sampling_params={
                    "max_new_tokens": n,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                stream=True,
            )
        else:
            kwargs = {}
            if self.audit:
                from flagship_processors import TRTTeacher

                kwargs["logits_processor"] = TRTTeacher()
            stream = self.engine.generate_async(
                p,
                sampling_params=self.params(
                    **kwargs,
                    max_tokens=n,
                    ignore_eos=True,
                    temperature=0,
                    detokenize=False,
                    end_id=128001,
                    pad_id=128001,
                ),
                streaming=True,
            )
        count = 0
        async for item in stream:
            ids = (
                item["output_ids"]
                if self.arm == "sglang"
                else item.outputs[0].token_ids
            )
            for token in ids[count:]:
                self.events.append((i, int(token)))
                count += 1
        assert count == n, (i, count, n)

    def submit(self, i, p, n):
        self.tasks.append(self.loop.create_task(self.consume(i, p, n)))

    def step(self):
        self.loop.run_until_complete(asyncio.sleep(0.0001))
        for task in self.tasks:
            if task.done():
                task.result()
        events, self.events = self.events, []
        return events

    def reset(self):
        if self.tasks:
            self.loop.run_until_complete(asyncio.gather(*self.tasks))
            self.tasks.clear()
        assert not self.events

    def close(self):
        self.reset()
        self.engine.shutdown()
        pending = asyncio.all_tasks(self.loop)
        for task in pending:
            task.cancel()
        self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        self.loop.close()
