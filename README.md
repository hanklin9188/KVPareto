# KVPareto : Hardware-Aware LLM Inference Optimization

[繁體中文](README.zh-TW.md) · [Benchmark protocol](experiments/recoverable_kv/FLAGSHIP.md) · [All metrics](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [CSV](experiments/recoverable_kv/results/flagship/summary.csv) · [Run locally](#run-locally) · [Research history](RESEARCH.md)

KVPareto compresses KV history for long prompts and reads it directly inside CUDA Graph attention. This [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) fork ships a uniform K8/V8 reader, a calibrated QC7 layout and a scheduler that interleaves prefill and decode.


## Architecture

![Calibration, packing and graph execution with the 28-layer Llama layout](assets/research/live-flagship-architecture.svg)

**Dynamic requests** use a separate Azure arrival replay. The earlier engine comparison and the QC7 replay each contain 16 requests per arrival rate. [Azure results](experiments/recoverable_kv/SCALE.md) · [QC7 replay](experiments/recoverable_kv/LLAMA_QC.md#native-execution)

[Phase 2 protocol](experiments/transformer_pareto/phase2/) · [URTC vs open-source engines](experiments/transformer_pareto/results/unified/) · [Weight and KV compression experiments](experiments/transformer_pareto/RESULTS.md) · [Reproduction](experiments/transformer_pareto/README.md)

## Llama 3.2-3B on one RTX 4080 SUPER

Each fixed-batch request uses 8,064 input tokens and 128 outputs. Two warmups precede five trials. Rates are medians and worst gaps are maxima. Quality and Nsight use separate runs.

[Eight-figure PDF](assets/research/findings/findings.pdf) · [Full chart gallery](experiments/recoverable_kv/CURVES.md) · [Architecture](#architecture)

### 1. Interleaving cut the worst pause by 96.98%

![Interleaving cut the worst pause by 96.98%](assets/research/findings/gap.svg)

At batch 12, the longest gap between tokens fell from 7,061 ms with QC7 Offline to **214 ms** with QC7 Interactive. vLLM FP8 recorded 670 ms. Interleaving cost 6.26% in throughput and raised P95 time to first token from 7.26 to 8.12 seconds. [Measurements](experiments/recoverable_kv/FLAGSHIP_TABLES.md)

### 2. QC7 used 49.54% less KV capacity than BF16

![QC7 used 49.54% less KV capacity than BF16](assets/research/findings/kv.svg)

At batch 8, both QC7 modes reserved **3,617 MiB** against 7,168 MiB for BF16. vLLM FP8 assigned 3,584 MiB from a 7,624 MiB pool. Unused capacity reflects engine policy. Sampled device memory fell 23.0% for QC7 Offline versus BF16. [Measurements](experiments/recoverable_kv/RESIDENCY_TABLES.md)

### 3. How much did perplexity change?

![How much did perplexity change?](assets/research/findings/quality.svg)

With identical target tokens, PPL rose from 5.95281 for BF16 to **5.98185** for both QC7 modes. SGLang measured 5.95469 and vLLM FP8 measured 5.98702. This short sample cannot establish a general quality ranking. [Measurements](experiments/recoverable_kv/FLAGSHIP_TABLES.md#teacher-forced-quality)

### 4. KV reads and reduction took 46.31% less GPU time

![KV reads and reduction took 46.31% less GPU time](assets/research/findings/kernel.svg)

At batch 4, the native KV kernels fell from 5.822 to **3.126 ms** per full replay. Total kernel time fell 17.15%. This breakdown covers the two native paths shown. Figure 6 compares complete replay spans across engines. [Measurements](experiments/recoverable_kv/LLAMA_PROFILE.md)

### 5. Steady decode improved 32.5% over BF16

![Steady decode improved 32.5% over BF16](assets/research/findings/decode.svg)

At batch 8, QC7 Offline reached **469.65 tok/s** versus 354.44 for BF16 and 475.91 for vLLM FP8. Timing covers 64 steps after all prompts finish prefill. SGLang served batch 8 in waves, so its line ends at batch 4. Including prefill and packing reduced the QC7 gain to 10.2%. [Measurements](experiments/recoverable_kv/RESIDENCY.md)

### 6. How long does a CUDA Graph replay take?

![How long does a CUDA Graph replay take?](assets/research/findings/replay.svg)

At batch 4, QC7 Offline recorded a median of **12.30 ms**, close to vLLM FP8 at 12.17 ms. BF16 recorded 14.84 ms. Nsight measures the span from the first kernel start to the last kernel finish. Engines capture different work in their graphs. [Measurements](experiments/recoverable_kv/FLAGSHIP.md)

### 7. QC7 Offline reached 150.27 tok/s at batch 12

![QC7 Offline reached 150.27 tok/s at batch 12](assets/research/findings/serving.svg)

vLLM FP8 reached **149.81 tok/s**. The five-run ranges overlap. The original BF16 engine exceeded its memory budget. vLLM BF16, TensorRT-LLM and SGLang completed the submitted workload in waves, including queue time. [Measurements](experiments/recoverable_kv/FLAGSHIP_TABLES.md#batch-12)

### 8. The pooled PPL increase hides variation between windows

![The pooled PPL increase hides variation between windows](assets/research/findings/windows.svg)

A separate reference evaluation scored 1,536 positions across 12 WikiText-2 test windows. PPL rose **0.264%**, from 5.18860 to 5.20227. The pooled change uses the mean negative log likelihood. This sample differs from the seven-engine test in Figure 3. [Measurements](experiments/recoverable_kv/LLAMA_QC.md#frozen-quality-checks)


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
