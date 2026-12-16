<img src="assets/research/overview.svg" width="100%" alt="Recoverable KV Graph. Compact versus BF16 at 16K and batch 4 on RTX 4080 SUPER. End-to-end throughput up 13.70%, decode up 37.91%, KV memory down 42.63%.">

[繁體中文](README.zh-TW.md) · [Full results](experiments/recoverable_kv/FULL.md) · [Raw measurements](experiments/recoverable_kv/results/full) · [Run locally](#run-locally) · [Figure sources](docs/figures)

**How much faster can a fixed CUDA Graph run if attention reads fewer KV bytes?** This [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) research fork selects a cache format for each Qwen3-0.6B layer offline. During inference, Triton kernels pack completed pages and unpack them inside attention. Both the BF16 baseline and the compressed runs use CUDA Graph replay.

## Results at a glance

At 16K, **Compact increased throughput from 131.63 to 149.65 generated tokens/s** including prefill. Decode alone rose from 270.46 to 372.98 tokens/s. Time to first token increased from 2.014 to 2.039 seconds.

<img src="assets/research/performance.svg" width="100%" alt="BF16, Adaptive and Compact performance at 8K and 16K. Compact leads on throughput and uses the least KV memory at both lengths.">

| Compact vs BF16 | End-to-end | Decode | KV footprint | P95 decode step |
|---|---:|---:|---:|---:|
| 8K | +11.16% | +19.98% | −40.81% | 8.94 → 7.50 ms |
| 16K | **+13.70%** | **+37.91%** | **−42.63%** | **15.10 → 11.08 ms** |

One RTX 4080 SUPER, BF16 model weights, four requests, 128 output tokens each. Each input fills the window minus 128 tokens. Medians cover three runs after warm-up. End-to-end timing includes scheduling, prefill, packing and decode. It excludes model loading, compilation and graph capture. KV figures exclude reader scratch and model weights. [Timing code](experiments/recoverable_kv/serve_bench.py) · [16K baseline](experiments/recoverable_kv/results/full/serving_16384_4_dense.json) · [16K Compact](experiments/recoverable_kv/results/full/serving_16384_4_compact.json)

**Capacity at 8K.** A 3,584 MiB budget for KV and reader scratch fit four BF16 requests. [Compact served six](experiments/recoverable_kv/results/full/serving_8192_6_compact.json) in 3,224.86 MiB at 350.14 tokens/s. This comparison changes batch size and excludes prefill workspace.

## How the cache works

<img src="assets/research/architecture.svg" width="100%" alt="Offline calibration scores 1,400 layer candidates. The solver fixes the cache layout. At runtime prefill and decode write BF16 edges and packed history for the CUDA Graph attention reader.">

1. **Choose the layout offline.** [Calibration](experiments/recoverable_kv/mixed_calibrate.py) evaluates 50 options for each of 28 layers and estimates GPU costs using timings from one representative layer. A [constrained solver](experiments/recoverable_kv/mixed_plan.py) chooses key and value precision, value rank and recent-page protection under memory and GPU reader-time limits.
2. **Pack once per page.** [Streaming kernels](nanovllm/recoverable/stream.py) keep the first page and a rolling tail in BF16. When a 256-token page leaves the tail, the kernel quantizes keys per channel and full-width values per token, separately for each KV head.
3. **Read directly during replay.** The [attention kernel](nanovllm/recoverable/kernels.py) unpacks codes into BF16 for Tensor Core multiplication and combines page outputs. Requests keep stable buffer addresses through continuous batching.

### Why the selected plan keeps all 128 channels

An [eight-book PG-19 diagnostic](experiments/recoverable_kv/PRIORITIES.md) compared two value formats with the same 512 raw code bits per token per head. Rank-64 INT8 yielded **34.0622 PPL**. Full-width INT4 yielded **33.0990**, close to BF16 at **33.0720**. Metadata and compute costs differ. We added full-width options to the search and let each layer choose.

<img src="assets/research/layers.svg" width="100%" alt="Compact allocation across 28 layers. Only layers 5 and 27 use INT4 values. Five layers protect three extra BF16 pages.">

[Compact](experiments/recoverable_kv/results/full/compact.json) uses INT8 values in 25 layers, INT4 in layers 5 and 27, and BF16 in layer 21. Five layers protect 768 additional recent tokens. [Adaptive](experiments/recoverable_kv/results/full/adaptive.json) allows more memory and keeps 12 layers entirely in BF16. Simply changing eight layers to full-width INT4 values reached [280.95 tokens/s at 8K](experiments/recoverable_kv/results/full/serving_8192_4_direct.json), below BF16 at 283.39.

<details>
<summary><strong>How the Metric Head influences the search</strong></summary>

<img src="assets/research/metric.svg" width="100%" alt="The Metric Head projects attention error onto a shared basis, weights the directions by the query, then adds a squared error floor.">

The [Metric Head](experiments/recoverable_kv/unified.py) scores the difference between compressed and dense attention outputs. Compact and Adaptive minimize the sum of the larger of two normalized errors per layer, one from the Metric Head and one from the output projection. Scoring runs during calibration. The deployed full-width plans need no learned basis at decode time.

On 16 additional PG-19 excerpts, Adaptive's PPL was 0.0108% lower than scoring by output projection alone. The paired bootstrap interval ranged from −0.0435% to +0.0206%. The experiment leaves the Metric Head's independent benefit unresolved. [Paired analysis](experiments/recoverable_kv/book_intervals.py)

</details>

## Quality and trade-offs

| Evaluation | BF16 | Adaptive | Compact |
|---|---:|---:|---:|
| WikiText-2 raw · full test PPL ↓ | 19.1674 | 19.1679 | 19.1698 |
| C4 · 65,536 predictions PPL ↓ | 30.3585 | 30.3537 | 30.3519 |
| PG-19 · 16 additional excerpts PPL ↓ | 26.3513 | 26.3527 | 26.3565 |
| LongBench · passage retrieval ↑ | **71.53** | 66.67 | 64.58 |
| Needle · exact matches ↑ | 6/45 | 6/45 | 6/45 |

**Retrieval is the main caveat.** Compact lost points on two of 24 passage-retrieval prompts. All three plans solved the same six needle prompts. Prefer BF16 for retrieval-sensitive workloads until you validate on representative documents. Corpus PPL uses blocked teacher forcing with reconstructed pages. Generation and throughput use the native engine. [All tasks, sample sizes and limitations](experiments/recoverable_kv/FULL.md)

## Does the Metric Head improve the plan?

A [matched ablation](experiments/recoverable_kv/PREDICTIVE.md) changed only the layer scoring rule. Across 60 additional PG-19 excerpts, the PPL difference was −0.00203% (95% paired interval −0.01565% to +0.01108%). The head solved 56/96 paragraph questions versus 57/96 without it. **An independent benefit remains unproven.**

The new Guarded plan adds a retrieval constraint to a Fisher-based search. Compared with the unconstrained predictive objective, average margin drift fell 10.5% on 64 separate questions, with the same 37 correct answers. The interval for the drift difference includes zero. [Measurements and audit](experiments/recoverable_kv/results/predictive)

<img src="assets/research/predictive.svg" width="100%" alt="Calibration risk, observed drift and the paired PPL difference">

## Run locally

Use Python 3.10–3.12, a compatible NVIDIA GPU, FlashAttention and local Qwen3-0.6B BF16 weights. From the repository root, install with `pip install -e .`. Streaming uses one GPU, 256-token pages and no prefix sharing.

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/Qwen3-0.6B",
    metric_cache="experiments/recoverable_kv/results/full/compact",
    metric_stream=True,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=32768,
)
prompt = "Summarize this document.\n" + "Example text. " * 500
print(llm.generate([prompt], SamplingParams(max_tokens=128))[0]["text"])
```

To verify published numbers on CPU with Python alone, run the following from the repository root.

```bash
cd experiments/recoverable_kv
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
```

[GPU reproduction](experiments/recoverable_kv/FULL.md#重現) · [Experiment runner](experiments/recoverable_kv/run_full.sh) · [Upstream guide](UPSTREAM.md) · [MIT license](LICENSE)

<details>
<summary>Earlier experiments and implementation notes</summary>

- [Metric Head kernels](experiments/metric_head/README.md) · [Packed reader](experiments/recoverable_kv/README.md) · [Routing](experiments/recoverable_kv/ROUTING.md)
- [Layer allocation](experiments/recoverable_kv/DEPTH.md) · [Multi-request decode](experiments/recoverable_kv/SCALE.md) · [Unified scoring](experiments/recoverable_kv/UNIFIED.md)
- [KL supervision](experiments/recoverable_kv/KL_SERVING.md) · [Streaming](experiments/recoverable_kv/QUANT.md) · [Mixed precision](experiments/recoverable_kv/MIXED.md) · [Rank ablation](experiments/recoverable_kv/PRIORITIES.md)

</details>
