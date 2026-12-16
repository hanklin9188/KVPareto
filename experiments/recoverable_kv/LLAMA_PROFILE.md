# Llama 3.2-3B · Where QC7 saves time

[Serving results](LLAMA_QC.md) · [Trace extracts](results/llama_profile) · [Summary](results/llama_profile/summary.json) · [Capture](llama_profile.sh) · [Analysis](llama_trace.py)

**QC7 cut KV read and reduction time by 46.31% against BF16 and 4.66% against K8/V8.** The latter saved 0.153 ms in a full four-request replay. The MLP alone took 6.55 ms. At this batch size, increasing the number of requests sharing the same projections deserves a test before further reducing KV precision.

![Decode kernel time and per-layer KV reader latency](../../assets/research/live-llama-profile.svg)

## Full graphs

Mean summed GPU kernel durations in milliseconds per decode replay. Both compressed arms used Token × Layer scheduling and idle-slot exit. The original BF16 arm used offline scheduling.

| Component | BF16 | K8/V8 | QC7 |
|---|---:|---:|---:|
| Gate and up projection | 4.287 | 4.385 | 4.374 |
| Down projection | 2.172 | 2.178 | 2.176 |
| QKV and output projections | 2.235 | 2.252 | 2.246 |
| KV read and reduction | 5.822 | 3.278 | 3.126 |
| Cache update | 0.031 | 0.070 | 0.073 |
| Other graph kernels | 0.201 | 0.224 | 0.224 |
| **All graph kernels** | **14.747** | **12.387** | **12.219** |
| First kernel start to last kernel end | 14.807 | 12.463 | 12.299 |
| Full replays / all replays | 127/127 | 115/139 | 115/139 |

QC7 reduced full graph kernel time by **17.15% vs BF16** and **1.36% vs K8/V8**. MLP projections accounted for 53.60% of QC7 kernel time. The attention row includes the reader and final reduction. Projection, cache write and other kernel times are separate. The graph excludes the output vocabulary projection and sampling. See [unprofiled throughput](LLAMA_QC.md) for application performance.

## Which layers benefit?

Each row compares the same zero-based layers in both schedules. Durations exclude the reduction. The two 128-vector layouts have different precision and BF16 retention, so their difference cannot isolate the effect of V4.

| History vectors / page | Layer IDs | K8/V8 µs per layer | QC7 µs per layer |
|---|---|---:|---:|
| 224 | 3, 16, 17, 19, 25, 27 | 113.4 | 105.7 |
| 192 | 7, 21 | 113.4 | 92.2 |
| 128 with three extra BF16 pages and V4 | 4 | 113.6 | 94.1 |
| 128 with V8 | 11 | 113.3 | 69.4 |

The QC7 reader launches used 256 threads and 72 KiB of dynamic shared memory per block. Nsight Systems recorded 192 registers per thread for full K8/V8 pages and 203–209 for grouped readers. These are launch attributes. They do not establish realized occupancy, bandwidth saturation or register spilling.

## All four requests

| Summed kernels, ms per run | BF16 | K8/V8 | QC7 |
|---|---:|---:|---:|
| Prefill steps | 2411.20 | 2428.26 | 2427.48 |
| Decode graphs, all active counts | 1872.93 | 1685.84 | 1663.87 |
| Other decode kernels | 155.10 | 171.25 | 171.10 |

Prefill accounted for 56.95% of QC7 kernel time. Prefill CUTLASS GEMMs took 1,795.35 ms, FlashAttention took 475.21 ms and the explicit `_seal` kernels took 11.39 ms. Even eliminating that entire kernel would recover only 0.27% of measured kernel time. This upper bound covers just that kernel.

QC7 graph kernel time rose from 10.05 to 10.79, 11.50 and 12.22 ms as active slots increased from one to four. The one-slot steps still used 82% of the full graph time. The smaller groups each have eight observations during ramp-up and drain. A useful next experiment is to sweep batch capacity under the same arrival trace and latency limits while measuring projection time per generated token.

## Measurement and limits

One warmed Nsight Systems 2025.6.3 capture per arm on an RTX 4080 SUPER under WSL2. Each process ran the [same Llama base checkpoint and WikiText-2 inputs](LLAMA_QC.md) with four simultaneous 8,064-token prompts and 128 greedy outputs each. Each prompt produced its first token at prefill. The traces account for 508 further token emissions per arm. Replays within one run are correlated. Small time differences need independent repetitions.

The analyzer joins NVTX steps to CUDA runtime calls by thread and timestamp, then to kernels by correlation ID. It checks every kernel was assigned, verifies one graph launch per decode step, and checks 28 readers, 28 reductions and 112 CUTLASS projection calls in layer order. Grid dimensions validate projection order for this build. Other kernel names or tilings can require an updated parser. JSON extracts store per-replay nanoseconds, per-layer reads and launch attributes in grid XYZ, block XYZ, registers per thread and dynamic shared bytes order. GPU kernel sums exclude CPU work, memory copies and gaps.

**Nsight Compute 2025.4.1** returned `ERR_NVGPUCTRPERM` for both the performance-counter request and a LaunchStats-only retry. No hardware-counter values are reported. The host must grant NVIDIA performance-counter access before the Compute pass can complete.

## Reproduction

From this directory with the [Llama environment](LLAMA_QC.md#run), put nsys and ncu on PATH. Use a fresh OUT directory. Keep SQLite and binary reports local.

```bash
export LARGE=/path/to/Llama-3.2-3B
export DATA=/path/to/wikitext-2-raw-v1/arrow-directory
export OUT=../../artifacts/llama_profile
bash llama_profile.sh
# On a counter-enabled host, target four reader launches at full occupancy of the request slots.
bash llama_profile.sh compute qc7
bash llama_profile.sh compute exit
bash llama_profile.sh compute dense
```

Run `python llama_trace.py` and `python llama_profile_figure.py` to regenerate the summary and SVG from the committed extracts without a GPU.
