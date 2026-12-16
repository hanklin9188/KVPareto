# KVPareto

[繁體中文](README.zh-TW.md) · [Benchmark protocol](experiments/recoverable_kv/FLAGSHIP.md) · [All metrics](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [CSV](experiments/recoverable_kv/results/flagship/summary.csv) · [Run locally](#run-locally) · [Research history](RESEARCH.md)

KVPareto compresses KV history for long prompts and reads it directly inside CUDA Graph attention. This [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) fork ships a uniform K8/V8 reader, a calibrated QC7 layout and a scheduler that interleaves prefill and decode.

## Llama 3.2-3B on one RTX 4080 SUPER

**At batch 8, K8/V8 Offline reached 141.58 output tok/s, up 10.54% from the original BF16 CUDA Graph.** QC7 Offline reached 141.13 with 23.0% lower sampled peak GPU memory than BF16. vLLM FP8 KV reached 141.44. The five-run ranges of these three compressed configurations overlap.

![End-to-end and steady decode rates, sampled device peak and KV pool by batch](assets/research/curves/overview.svg)

[All nine configurations](experiments/recoverable_kv/CURVES.md) · [20-page PDF](assets/research/curves/benchmark.pdf) · [Original end-to-end comparison](assets/research/live-flagship.svg)

Two warmups and five timed cohorts per configuration. Each request has 8,064 input and 128 greedy output tokens. Rates include prefill, KV packing and generation. Only the original BF16 engine refused batch 12. vLLM BF16 and TensorRT-LLM each delivered four first tokens after another request had finished, SGLang five. vLLM FP8 and all four compressed KVPareto configurations served that batch without late starts.

[Per-trial timings and quality](experiments/recoverable_kv/results/flagship) · [Timing, memory, SLO and GPU tables](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [Benchmark scripts](experiments/recoverable_kv/flagship.sh)

**After prefill**, batch 8 QC7 Offline delivered 469.65 tok/s versus 354.44 for BF16 (+32.5%) and 475.91 for vLLM FP8. QC7 reserved 3,617 MiB of KV versus 7,168 MiB for BF16. [64-step decode chart and worker memory measurements](experiments/recoverable_kv/RESIDENCY.md)

## Three design decisions

![Calibration, packing and graph execution with the 28-layer Llama layout](assets/research/live-flagship-architecture.svg)

**Algorithm · Which layers can shrink?** A quality-constrained MILP chose ten layers for aggregation. At batch 12, QC7 saves another 405 MiB of persistent KV over K8/V8 with nearly identical offline throughput. The trade-off is visible on 512 teacher-forced predictions. Offline PPL was 5.95281 for BF16, 5.95294 for K8/V8 and 5.98185 for QC7. [Calibration and retrieval limits](experiments/recoverable_kv/LLAMA_QC.md)

**GPU computing · What gets faster?** Packed readers dequantize inside attention. In a separate batch-four profile, QC7 reduced KV reading and reduction from 5.82 to 3.13 ms per full decode replay versus BF16. MLP projections still took 6.55 ms. [Layer-by-layer Nsight analysis](experiments/recoverable_kv/LLAMA_PROFILE.md)

**ML systems · Who waits?** At batch 4, QC7 Interactive cut the worst token gap from 1,919 to 200 ms compared with QC7 Offline. P95 first-token latency rose from 2.41 to 2.62 s and throughput fell from 118.42 to 113.73 tok/s. Every engine missed the combined 1.5 s first-token and 100 ms gap target at this load.

![Latency trade-offs for all nine systems at batch four](assets/research/live-flagship-latency.svg)

**Dynamic requests** use a separate Azure arrival replay. The earlier K8/V8 engine comparison and the QC7 replay each contain 16 requests per arrival rate. [Azure results](experiments/recoverable_kv/SCALE.md) · [QC7 replay](experiments/recoverable_kv/LLAMA_QC.md#native-execution)

## Run locally

Install with `pip install -e .` in a separate Python 3.10–3.12 environment with compatible CUDA, PyTorch and FlashAttention. Supply local BF16 weights.

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Llama-3.2-3B", kv_policy="qc7", kv_schedule="interactive",
          max_num_seqs=4, max_model_len=8192)
print(llm.generate(["Why compress a KV cache?"], SamplingParams(max_tokens=128)))
```

Use `kv_policy="k8v8"` for uniform quantization or omit the policy for BF16. Set `kv_schedule="offline"` for prefill priority. The [benchmark](experiments/recoverable_kv/FLAGSHIP.md#reproduce) uses a separate greedy streaming driver.

## Cross-model supplement

Earlier Qwen3-0.6B experiments measured a **16.69%** end-to-end gain over BF16 at batch 8 with a model-specific QC7 layout. The [four-way comparison](experiments/recoverable_kv/FOUR.md), [batch 24 study](experiments/recoverable_kv/LIVE.md) and [architecture](assets/research/live-architecture.svg) keep their original protocols.

[Experiment index](experiments/recoverable_kv) · [Figures](docs/figures) · [Upstream guide](UPSTREAM.md) · [MIT license](LICENSE)
