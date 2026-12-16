> Earlier research runs · [Current serving results](README.md)

<img src="assets/research/overview.svg" width="100%" alt="KVPareto · QC 31 vs BF16 CUDA Graph at 8K. End-to-end throughput +22.80%, decode +40.89%, resident KV −49.11%.">

[Project home](README.md) · [繁體中文](RESEARCH.zh-TW.md) · [Run locally](#run-locally) · [Research index](experiments/recoverable_kv) · [Raw data](experiments/recoverable_kv/results) · [Figure sources](docs/figures)

## KVPareto · Quality-constrained GPU search

**QC 31 raises end-to-end throughput from 271.2 to 333.1 tokens/s over BF16 CUDA Graph.** Both paths use CUDA Graph replay in this [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) fork. The baseline keeps uncompressed BF16 keys and values. KVPareto selects layer groups offline and packs KV pages with fused Triton kernels.

| 8K · batch 4 | End-to-end ↑ | Decode ↑ | KV MiB ↓ | Native PPL ↓ | KL ↓ |
|---|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | 271.2 tok/s | 432.7 tok/s | 3,584 | 16.6579 | 0 |
| Compact | 319.5 tok/s | 568.1 tok/s | 2,121 | 16.6195 | 0.00130 |
| **QC MILP · 31** | **333.1 tok/s** | **609.6 tok/s** | **1,824** | **16.7349** | **0.00159** |
| GPU Tight | 382.3 tok/s | 804.6 tok/s | 1,075 | 17.8501 | 0.08272 |

<img src="assets/research/frontier.svg" width="100%" alt="BF16 CUDA Graph reaches 271.2 tokens/s and QC 31 reaches 333.1. QC 31 ends at KL 0.00159 against BF16, below the 0.002 target.">

[BF16](experiments/recoverable_kv/results/qc/serving_8192_4_dense.json) ran in one process and each other layout in three. Dots show process medians from three timed batches after warm-up. Bars show the median across processes. Each request uses 8,064 input and 128 output tokens. Timing includes prefill, packing and decode, excluding graph capture. KL is the cumulative mean over four fixed sequences. BF16 has zero self-KL, outside the log scale. [QC 31 run](experiments/recoverable_kv/results/qc/serving_8192_4_qc.json) · [All comparisons](experiments/recoverable_kv/results/qc/summary.json)

**System gain vs search gain.** The 22.80% speedup includes the entire cache implementation. Relative to Compact, QC 31 adds 4.25% throughput and saves another 14.02% of resident KV.

**Quality limits.** Native PPL rose 0.462% vs BF16 and 0.694% vs Compact. The stricter 0.5% limit applies to both. On 128 retrieval prompts, QC 31 lost 3 of Compact’s 78 correct answers and GPU Tight lost 41. The one-sided 95% upper bound for QC 31 was 9.64%, above the 5% target. BF16 retrieval was not measured in this run.

### Skipping empty slots in a 24-request CUDA Graph

**[Active-request study](experiments/recoverable_kv/ACTIVE.md)** · [Kernel timings](experiments/recoverable_kv/results/active_graph/attention.json) · [Streaming API](experiments/recoverable_kv/active_serve.py)

At 4,032 tokens × 14 layers, skipping attention for empty slots raised median throughput from **335.86 to 389.38 tokens/s (+15.94%)** against a same-run QC7 baseline. All 3,072 forced top-1 predictions matched the original QC7. Seven of 24 requests met both latency limits in each trial. P95 first-token time was still 5.51 s.

<img src="assets/research/active.svg" width="100%" alt="Single-request graph replay time and decode attention cost by active request count.">

### How much throughput buys smoother generation?

Holding QC7 and batch 24 fixed, decoding once after each two-prompt wave reduced the median longest pause from **3,867 to 372 ms** for **2.22%** less throughput. With 2,016-token chunks all 24 requests stayed below 100 ms between tokens. Only 5 also received the first token within 1.5 seconds.

[Scheduling study](experiments/recoverable_kv/INTERLEAVE.md) · [Token traces](experiments/recoverable_kv/results/interleave) · [Streaming interface](experiments/recoverable_kv/interleave_serve.py)

<img src="assets/research/interleave.svg" width="100%" alt="Throughput and token gaps across seven QC7 schedules.">

**[Layer scheduling](experiments/recoverable_kv/UNIFIED.md)** with 4,032-token chunks and a decode step every 14 layers reached **345.80 tok/s**. The worst gap in three runs was 83.63 ms. Six of 24 requests met both latency limits, up from five with the previous 2,016-token schedule. All 3,072 forced positions matched QC7 top-1. P95 first-token time remained 5.92 s.

### Which configuration survives a larger batch?

At batch 8, **QC7 delivered 392.22 tok/s vs 322.07 for BF16 CUDA Graph (+21.78%)**. QC31 was faster but missed the stress KL limit. At batch 24, QC7 reached 431.37 tok/s with a 3.95 second maximum gap between tokens. Use this configuration for offline work.

[Capacity and kernel experiments](experiments/recoverable_kv/EXECUTION.md) · [Measured profiles](experiments/recoverable_kv/results/execution/summary.json) · [Exact graph verification](experiments/recoverable_kv/results/execution/verification.json)

<details>
<summary>Throughput, memory and the delay before token two</summary>

<img src="assets/research/execution.svg" width="100%" alt="Throughput, peak reserved memory and QC31 token gaps by batch size.">

</details>

### Does final-logit sensitivity transfer to decode?

Eight probe positions predicted lower KL in all four models. Only Llama 3.2 3B improved mean KL on the first native test. No exchange cleared the validation gate. [Probe design, native replays and 3B follow-up](experiments/recoverable_kv/OUTPUT.md) · [Per-layer effects](experiments/recoverable_kv/results/output/summary.json)

### Can layer-wise precision beat a fixed split?

On **Llama 3.2 3B at 4K**, the selected layout saved **53.65%** of resident KV and reached **188.66 tok/s** versus **184.74** for BF16 CUDA Graph. Fixed K8/V4 reached 187.93 tok/s at the same KV size and had lower KL. The 0.39% throughput gap is too small to establish a search advantage. At equal storage, fixed K8/V4 had lower mean test KL on all four models.

[Four-model study](experiments/recoverable_kv/LAYER.md) · [Native measurements](experiments/recoverable_kv/results/layer) · [MILP](experiments/recoverable_kv/layer_solver.py)

<details>
<summary>Layer assignments and equal-storage KL</summary>

<img src="assets/research/layer.svg" width="100%" alt="Layer-wise K and V bit assignments and mean test KL versus fixed K8/V4.">

</details>

### Does K8/V4 transfer across native kernels?

At equal KV storage, K8/V4 reduced validation KL by **5.6–9.3×** versus K4/V8. Against each model’s BF16 CUDA Graph, K8/V4 saved **56.7–57.5%** of KV and raised throughput **3.1–5.3%**. Llama and Qwen passed the language checks. SmolLM2 failed both stress limits. The paragraph probe had too few BF16 hits to clear the retrieval gate on any model.

[Three-model experiment](experiments/recoverable_kv/PORTABLE.md) · [Raw runs](experiments/recoverable_kv/results/portable) · [Adaptive search](experiments/recoverable_kv/portable_lazy.py)

<img src="assets/research/portable.svg" width="100%" alt="Native throughput, equal-storage validation KL and worst test PPL across three models.">

### What changed after testing native batches?

[Native CUDA Graph search](experiments/recoverable_kv/LOOP.md) found that QC 31 exceeded the KL limit in one batch despite a passing mean. A stricter validation run selected **QC 7**. Relative to matched BF16 runs, it gained **16.06%** end-to-end in the exploratory test and **19.49%** on additional text, using **47.41% less KV**. It retained all 78 Compact hits on the reused retrieval sample. These measurements are separate from the headline run.

<details>
<summary>Sparse interactions and transfer across three models</summary>

<img src="assets/research/loop.svg" width="100%" alt="Linear models predicted unseen layouts best. QC 7 met the KL target in both extra batches. K8/V4 met the KL target on three models in a separate 2K test.">

V, T and C denote validation, test and confirmation batches. The earlier 8K interaction study used Qwen3 alone. The 2K comparison measures reconstructed KV quality for Qwen3, Llama 3.2 and SmolLM2.

</details>

## Why layer interactions matter

<img src="assets/research/qc_pipeline.svg" width="100%" alt="Measure 64 combinations and GPU Tight, constrain quality, minimize GPU cost and verify the chosen layout.">

Adding single-group errors misclassified **21 of 64** layouts. Including pairwise interactions still missed 15. Measuring all six groups jointly allowed the solver to encode 29 failures with **nine linear constraints**.

<details>
<summary>Inspect all 64 layouts and one exclusion rule</summary>

<img src="assets/research/search.svg" width="100%" alt="All 64 combinations of six layer groups. One constraint excludes the eight outlined combinations while retaining layout 9.">

Layout 8 failed calibration. Turning on another group made layout 9 pass. A rule rejecting every superset would discard it. Nine constraints preserve all 35 passing layouts in the measured grid. QC 31 minimized estimated GPU cost among them. The native audit above tests whether that choice generalizes.

</details>

[Proof](experiments/recoverable_kv/QC_THEORY.md) · [Solver](experiments/recoverable_kv/qc_solve.py) · [Audit and ablations](experiments/recoverable_kv/QC.md) · [Raw runs](experiments/recoverable_kv/results/qc)

### Adaptive MILP search

**Calibration time fell from 110.30 to 23.60 seconds** across two GPU runs in opposite order. The solver queried GPU Tight, 63 and 31, plus the required Compact and BF16 references. It found the same QC 31 layout as exhaustive calibration. These savings apply to offline selection only.

<details>
<summary>Why a monotone rule must misclassify at least 15 of the 64 measured layouts</summary>

<img src="assets/research/adaptive.svg" width="100%" alt="Interaction orders, query counts across KL limits and error on withheld layouts.">

Fifteen disjoint failure-to-pass pairs force at least 15 mistakes under a monotone assumption. A matching repair attains that bound. Active sampling did not consistently outperform random sampling on unseen layouts, so predictions never exclude unmeasured candidates.

</details>

[Proof and experiments](experiments/recoverable_kv/ADAPTIVE.md) · [GPU search](experiments/recoverable_kv/adaptive_search.py) · [Timing records](experiments/recoverable_kv/results/adaptive/timing.json)

## Compact at 8K and 16K

A separate benchmark compares the full-width Compact cache with BF16. Both use CUDA Graph replay. At 16K, **throughput rose from 131.63 to 149.65 tokens/s** including prefill. Resident KV fell from 7,168 to 4,112 MiB. The trade-off was a 25 ms increase in time to first token.

<img src="assets/research/performance.svg" width="100%" alt="Throughput and resident KV for BF16, Adaptive and Compact at batch 4. Compact leads at both context lengths.">

| Compact vs BF16 | End-to-end | Decode | Resident KV | P95 decode step |
|---|---:|---:|---:|---:|
| 8K | +11.16% | +19.98% | −40.81% | 8.94 → 7.50 ms |
| 16K | **+13.70%** | **+37.91%** | **−42.63%** | 15.10 → 11.08 ms |

One RTX 4080 SUPER, Qwen3-0.6B BF16 weights, four requests, 128 output tokens each. Median of three runs after warm-up. Timing includes scheduling, prefill, packing and decode. Loading, compilation and graph capture are excluded. KV excludes reader scratch. [Benchmark protocol](experiments/recoverable_kv/FULL.md) · [16K BF16](experiments/recoverable_kv/results/full/serving_16384_4_dense.json) · [16K Compact](experiments/recoverable_kv/results/full/serving_16384_4_compact.json)

## From layer selection to attention

The diagram shows the Compact runtime. QC 31 adds [fused aggregation](experiments/recoverable_kv/FUSED.md) on selected layers and evaluates whole layouts before replay.

<img src="assets/research/architecture.svg" width="100%" alt="Offline calibration and MILP fix a per-layer layout. Prefill and decode write a paged cache with a BF16 first page and tail, and attention unpacks history during graph replay.">

1. **Allocate precision.** [Calibration](experiments/recoverable_kv/mixed_calibrate.py) scores 17 formats for each of 28 layers. A [mixed-integer solver](experiments/recoverable_kv/mixed_plan.py) selects key bits, value bits and protected pages under memory and reader-time limits.
2. **Pack once.** [Streaming kernels](nanovllm/recoverable/stream.py) quantize keys per channel and values per token as each page leaves the BF16 tail. Both retain all 128 channels.
3. **Read in place.** [Triton attention](nanovllm/recoverable/kernels.py) unpacks codes for BF16 Tensor Core multiplication. Buffer addresses stay fixed during replay.

<details>
<summary>Inspect the 28-layer Compact layout and capacity test</summary>

<img src="assets/research/layers.svg" width="100%" alt="INT4 values in layers 5 and 27. Five layers protect three extra recent pages.">

[Compact](experiments/recoverable_kv/results/full/compact.json) uses INT4 values in just two layers. Five layers protect an extra 768 recent tokens. At 8K, a 3,584 MiB budget for KV and reader scratch fit four BF16 requests or [six Compact requests](experiments/recoverable_kv/results/full/serving_8192_6_compact.json). This separate test changes batch size and excludes prefill workspace.

</details>

## What quality survives compression?

Compact kept full WikiText-2 perplexity close to BF16. It lost points on two of 24 LongBench passage-retrieval prompts. **Use BF16 for retrieval-sensitive workloads** until you validate on representative documents.

| Evaluation | BF16 | Adaptive | Compact |
|---|---:|---:|---:|
| WikiText-2 raw · full test PPL ↓ | 19.1674 | 19.1679 | 19.1698 |
| C4 · 65,536 predictions PPL ↓ | 30.3585 | 30.3537 | 30.3519 |
| PG-19 · 16 additional excerpts PPL ↓ | 26.3513 | 26.3527 | 26.3565 |
| LongBench · passage retrieval score ↑ | 71.53 | 66.67 | 64.58 |
| Needle · exact matches ↑ | 6/45 | 6/45 | 6/45 |

Corpus PPL uses reconstructed pages with teacher forcing. Generation and timing use the native engine. [Methods and limitations](experiments/recoverable_kv/FULL.md)

## Run locally

```bash
git clone https://github.com/hanklin9188/KVPareto.git
cd KVPareto
```

Use a clean environment with Python 3.10–3.12, a compatible NVIDIA GPU, FlashAttention and local Qwen3-0.6B BF16 weights. From the repository root, install with `pip install -e .`. The package retains the upstream `nanovllm` import. Streaming uses one GPU, 256-token pages and no prefix sharing.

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

With NumPy and SciPy installed, verify the QC decision and Compact measurements on CPU from the repository root.

```bash
cd experiments/recoverable_kv
python report_qc.py results/qc > /tmp/kvpareto-qc.json
diff results/qc/summary.json /tmp/kvpareto-qc.json
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
```

[GPU reproduction](experiments/recoverable_kv/FULL.md#重現) · [Experiment runner](experiments/recoverable_kv/run_full.sh) · [Upstream guide](UPSTREAM.md) · [MIT license](LICENSE)
