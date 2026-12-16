# KVPareto

[繁體中文](README.zh-TW.md) · [Run locally](#run-locally) · [Measurements](experiments/recoverable_kv/LIVE.md) · [Research history](RESEARCH.md) · [Figures](docs/figures)

**KVPareto serves more long prompts on one GPU by compressing KV pages and reading them directly during CUDA Graph replay.** This [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) fork exposes the QC7 layout through `LLM.generate`.

![At batch 8, BF16 CUDA Graph delivers 309.54 tok/s and QC7 delivers 391.70. At batch 24, direct addressing raises QC7 from 431.41 to 440.75 tok/s.](assets/research/live-results.svg)

**What improved?** At batch 8, QC7 raised throughput **26.54%** over BF16 CUDA Graph and reduced peak PyTorch allocation from 8.58 to 5.33 GiB. At batch 24, the new reader added **2.16%** over the same QC7 layout. The earlier 431.77 tok/s offline run is documented [here](experiments/recoverable_kv/INTERLEAVE.md).

**Quality check.** At batch 8, teacher-forced PPL was 22.7813 for BF16 and 22.7237 for QC7, with KL 0.000995 and 98.14% top-1 agreement over 1,024 positions. This small WikiText-2 sample cannot establish a quality gain. At batch 24, switching readers preserved all 3,072 measured log-probability vectors exactly. [Raw results](experiments/recoverable_kv/results/live)

## How QC7 works

[Quality-constrained search](experiments/recoverable_kv/QC.md) selects where to aggregate similar keys. The remaining 25 layers store complete history pages in INT8 and keep the first and latest pages in BF16. Their reader derives addresses from slot, KV head and page, avoiding two metadata loads. It skips empty slots and dequantizes inside attention.

![QC7 data path and full-batch Nsight measurement. The 25 attention kernels fall from 18.01 to 16.59 ms per step.](assets/research/live-architecture.svg)

## Choose a schedule

| Batch 24 | Output tok/s ↑ | P95 first token ↓ | Worst token gap ↓ |
|---|---:|---:|---:|
| Offline | **440.75** | **4.14 s** | 3,882 ms |
| Interactive | 406.07 | 5.28 s | **80.09 ms** |

Interactive mode pauses prefill to serve ready requests. It costs 7.87% throughput. In each trial only 7 of 24 simultaneous requests met both a 1.5 s first-token limit and a 100 ms gap limit. Rates and P95 are medians of three warmed trials. Worst gap spans all three.

## Run locally

Use Python 3.10–3.12, a CUDA GPU, compatible PyTorch and FlashAttention, and local Qwen3-0.6B BF16 weights. Install with `pip install -e .` in a separate environment.

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", kv_policy="qc7", kv_schedule="offline")
outputs = llm.generate(["Why compress a KV cache?"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

Set `kv_schedule="interactive"` for interleaving. QC7 defaults to four slots and an 8,192-token window. Set `max_num_seqs=24` to reproduce the large run with sufficient memory. QC7 uses one GPU and ships its calibrated projections. Omitting `kv_policy` keeps the original dense path.

[Reproduce](experiments/recoverable_kv/live_runs.sh) · [Experiment index](experiments/recoverable_kv) · [Upstream guide](UPSTREAM.md) · [MIT license](LICENSE)
