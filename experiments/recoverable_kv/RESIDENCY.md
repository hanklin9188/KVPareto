# Llama 3.2-3B · Decode throughput and KV memory

[Benchmark curves](CURVES.md) · [Measurements](RESIDENCY_TABLES.md) · [CSV](results/residency/summary.csv) · [JSON](results/residency/summary.json) · [End-to-end benchmark](FLAGSHIP.md)

![Throughput over 64 consecutive steps without prefill](../../assets/research/live-residency.svg)

On one RTX 4080 SUPER, QC7 Offline at batch 8 delivered **469.65 tok/s** after prefill, up **32.5%** over BF16 at 354.44. The separate memory run measured 480.83 and 367.83 tok/s respectively. End-to-end throughput improved by about 10% because the request also pays for prefill and packing.

At batch 8, QC7 Offline reduced KV capacity by **49.5%** and sampled device peak by **23.0%** versus BF16. vLLM FP8 served the same eight requests at 475.91 tok/s with 3,584 MiB assigned from a 7,624 MiB pool. Unused pool capacity helps explain the difference between assigned bytes and device usage.

## What the clock measures

The fixed cohort has no arrivals after submission. Each 8,064-token prompt produces one token from prefill and 127 more from decode. The [original trial timelines](results/flagship) contain timestamps at the engine API. For each trial, wait until **every request has produced a first token**. Ignore all deliveries up to and including that instant. For each still-generating request locate its sixth and seventieth subsequent deliveries. Start at the latest sixth delivery and end at the latest seventieth. This window covers 64 decode steps after settling. The same offsets apply everywhere.

The [analyzer](residency_report.py) rejects a changing active set. Each included request must still be generating at the end and all other requests must have finished before the start. Throughput is 64 times active requests divided by elapsed seconds. It includes sampling, scheduling and host delivery during these steps. This is a steady decode rate at the serving API. For GPU timing alone see the [Nsight tables](FLAGSHIP_TABLES.md).

The first rate uses the median of the original five trials. A second pass replays the same workload with worker memory probes and reports its own five-trial median in the repeat column. Both passes have two warmups. The two runs are kept separate because profiling can affect host scheduling and GPU clocks. The earlier streaming measure starts when the **first** request emits a token and can include other requests' prefill. It remains available for latency analysis.

### When requests queue

A submitted batch can exceed the engine's resident token capacity. In these cases the tables give only the measured final-wave rate and its active count. That rate cannot stand in for the submitted batch's full-concurrency decode throughput. The original BF16 baseline failed its capacity check again at B12. No throughput is assigned to it.

## Memory measurement

Each configuration runs in a fresh process with the same checkpoint, input IDs, cache policy and batch limits as the [fixed-batch study](FLAGSHIP.md). All reported peaks are maxima across the five measurement trials. Model loading and graph capture precede them.

| Metric | Scope |
|---|---|
| Device peak | NVML device-wide memory in use, sampled on a separate thread with a 1 ms wait. Actual mean spacing and the longest interval are reported. This includes context and other GPU allocations. Very short changes between samples can still be missed. |
| Torch allocated | Peak bytes occupied by live allocations tracked by the GPU worker's PyTorch allocator. Its peak counters reset after warmup and immediately before every cohort. |
| Torch reserved | Peak allocator pool size, including cached memory. Both allocator peaks are event-based. CUDA allocations made outside PyTorch can be absent. |
| KV pool | Tensor storage sizes deduplicated by backing address for vLLM and SGLang, GPU pool quota for TensorRT-LLM V2. Native compressed caches include data, scales and persistent cache metadata. Scratch, graph workspaces and model weights are excluded. |
| Peak assigned KV | Largest observed allocation of KV slots or blocks, including page rounding. It counts assigned space even if a page is only partly written. It does not count data traffic. |

Across 175 trials, NVML returned 904,614 readings. The median of the 35 configuration-level mean spacings (each summarized by its five-trial median) was 1.19 ms. The longest gap was 714.18 ms. A sensitivity check retained only trials with no observed spacing above 10 ms. This left 159 trials with at least three per configuration. All 35 sampled peaks stayed identical. The CSV includes the retained counts and recalculated peaks. This check cannot rule out a missed transient.

These quantities overlap. Adding them would double count memory. Preallocated KV slots occupy GPU memory even when the scheduler has no requests assigned to them.

## Worker instrumentation

The [worker probes](residency_hooks/kv_worker.py) are activated only by the [memory runner](residency.sh). They wrap allocation calls in the engine process and leave the installed packages unchanged. A file handshake resets and reads the allocator counters outside each trial. The [measurement records](results/residency) preserve tensor sizes, per-trial counters, output hashes and timestamps. Pool and assigned sizes are reported in MiB.

| Engine | Pool measurement | Assignment measurement |
|---|---|---|
| nano-vLLM BF16 | Dense KV tensor bytes | All fixed slots resident at peak |
| KVPareto | Per-layer persistent cache tensors | All fixed slots resident at peak |
| vLLM BF16 and FP8 | Actual KV storage from the model runner | After slot allocation, subtract free blocks and the null block from the physical block count |
| TensorRT-LLM | V2 GPU quota after warmup, including any padding | Peak used blocks times the sum of per-block tensor bytes across 28 layers. Layer views overlap in virtual memory so their storage lengths cannot be added. |
| SGLang | K and V buffer storage including alignment and padding | After token allocation, count occupied slots and multiply by the measured tensor row size |

## Reproduction

Use the separate Python environments, CUDA settings and local inputs from the [original study](FLAGSHIP.md#reproduce). The probes target the recorded engine versions. Run on an otherwise idle GPU 0. Use a fresh output directory for each full run.

```bash
cd experiments/recoverable_kv
export OUT=../../artifacts/residency
bash residency.sh dense k_off q_off exit qc7
bash residency.sh vllm fp8 trt sglang
```

Use `python residency_report.py "$OUT"` to publish a completed pass in a separate checkout. To verify the committed measurements and regenerate the tables and chart without a GPU, run the following commands.

```bash
python residency_report.py
python residency_figures.py
python -m unittest test_residency
```
