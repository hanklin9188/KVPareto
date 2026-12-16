# KVPareto

[繁體中文](README.zh-TW.md) · [Run locally](#run-locally) · [Measurements](experiments/recoverable_kv/LIVE.md) · [Research history](RESEARCH.md) · [Figures](docs/figures)

**KVPareto serves more long prompts on one GPU by compressing KV pages and reading them directly during CUDA Graph replay.** This [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) fork exposes the QC7 layout through `LLM.generate`.

![Four matched CUDA Graph configurations at batch 8. QC7 with Token × Layer scheduling reached 365.80 tok/s.](assets/research/live-four-way.svg)

**QC7 drove the throughput gain at batch 8.** With Token × Layer scheduling held fixed, QC7 improved throughput by **23.47%**. Against the original BF16 CUDA Graph, the combined gain was **16.69%** with **31.50%** lower peak PyTorch allocation. Early Exit skips idle slots and showed no additional speedup here.

**Scheduling kept tokens flowing.** Compared with the original graph, the third configuration cut the longest pause from 1,057 to 68 ms. P95 time to first token increased by 180 ms. Requests with first token within 1.5 s and every subsequent gap within 100 ms rose from 2/8 to 7/8.

[Token timelines](assets/research/live-four-timeline.svg) · [Four-way study and quality](experiments/recoverable_kv/FOUR.md) · [Raw data](experiments/recoverable_kv/results/four_way)

## How QC7 works on Qwen3-0.6B

[Quality-constrained search](experiments/recoverable_kv/QC.md) selects where to aggregate similar keys. The remaining 25 layers store complete history pages in INT8 and keep the first and latest pages in BF16. Their reader derives addresses from slot, KV head and page, avoiding two metadata loads. It skips empty slots and dequantizes inside attention.

![QC7 data path and full-batch Nsight measurement. The 25 attention kernels fall from 18.01 to 16.59 ms per step.](assets/research/live-architecture.svg)

## Choose a schedule

| Batch 24 | Output tok/s ↑ | P95 first token ↓ | Worst token gap ↓ |
|---|---:|---:|---:|
| Offline | **440.75** | **4.14 s** | 3,882 ms |
| Interactive | 406.07 | 5.28 s | **80.09 ms** |

Interactive mode pauses prefill to serve ready requests. It costs 7.87% throughput. In each trial only 7 of 24 simultaneous requests met both a 1.5 s first-token limit and a 100 ms gap limit. Rates and P95 are medians of three warmed trials. Worst gap spans all three.

## Llama 3.2-3B · Recalibrated QC7

**QC7 saves another 6.95% of KV storage over K8/V8 with the same scheduling and idle-slot exit.** On four 8K requests the median throughput gain was 1.59% with overlapping run ranges. K8/V8 was faster at 4× arrivals. Held-out QC7 PPL rose 0.264% over BF16 with KL of 0.001849.

![Llama per-layer layout, KV storage, throughput and quality](assets/research/live-llama-qc7.svg)

[Calibration, MILP and usage](experiments/recoverable_kv/LLAMA_QC.md) · [Nsight Systems profile](experiments/recoverable_kv/LLAMA_PROFILE.md) · [Raw measurements](experiments/recoverable_kv/results/llama_qc)

### Earlier K8/V8 comparison with official engines (separate runs)

On four 8K requests, scheduled K8/V8 reached **116.77 tok/s** versus **112.11** for vLLM. At 4× Azure arrivals, vLLM delivered more tokens per second. KVPareto met both latency limits on **13/16** requests versus **10/16** for vLLM. Each dynamic workload is a single short replay.

[Compare vLLM, SGLang and TensorRT-LLM](experiments/recoverable_kv/SCALE.md) · [Latency tables](experiments/recoverable_kv/SCALE_TABLES.md)

## Run locally

Use Python 3.10–3.12, a CUDA GPU, compatible PyTorch and FlashAttention, and local Qwen3-0.6B BF16 weights. Install with `pip install -e .` in a separate environment.

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", kv_policy="qc7", kv_schedule="offline")
outputs = llm.generate(["Why compress a KV cache?"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

Both BF16 and QC7 support `kv_schedule="interactive"`. For row three set `max_num_seqs=8` and `kv_early_exit=False`. Row four uses the default `True`. QC7 defaults to four slots and an 8,192-token window. Set `max_num_seqs=24` to reproduce the large run with sufficient memory. QC7 uses one GPU and ships its calibrated projections. Omitting `kv_policy` keeps the original dense path.

[Batch 8](experiments/recoverable_kv/four_runs.sh) · [Batch 24](experiments/recoverable_kv/live_runs.sh) · [Experiment index](experiments/recoverable_kv) · [Upstream guide](UPSTREAM.md) · [MIT license](LICENSE)
