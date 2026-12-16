# Llama 3.2-3B · Fixed batches

[Benchmark curves](CURVES.md) · [All metrics](FLAGSHIP_TABLES.md) · [CSV](results/flagship/summary.csv) · [Raw timings](results/flagship) · [QC7 calibration](LLAMA_QC.md) · [Separate Azure replay](SCALE.md)

[Steady decode and memory](RESIDENCY.md) isolates 64 steps after prefill and reports allocator peaks and measured KV pools separately from the streaming rates, 20 ms samples and capacity estimates below.

![End-to-end throughput across four batch sizes](../../assets/research/live-flagship.svg)

## Main findings

| Comparison | Observed result |
|---|---|
| GPU computing at B8 | K8/V8 Offline improves E2E throughput by 10.54% over BF16. QC7 Offline improves it by 10.18% while reducing sampled device peak by 23.0%. |
| Algorithm at B12 | QC7 Offline saves 405.21 MiB of KV vs K8/V8 Offline. Their throughput differs by 0.01 tok/s. The QC7 PPL increase is 0.488% vs BF16 on the independent streaming quality pass. |
| Service at B12 | QC7 Interactive reduces the maximum gap from 7.06 s to 214 ms vs QC7 Offline. It gives up 6.3% of throughput and raises TTFT P95 by 854 ms. |
| External comparison | K8/V8 Offline and vLLM FP8 reach 141.58 and 141.44 tok/s at B8. Their timing ranges overlap at B8 and B12. The results give no clear speed advantage over FP8. |

All nine configurations pass the combined SLO at B1. Every larger tested batch has a median of zero qualifying requests. At B12, four vLLM BF16 and TensorRT-LLM requests and five SGLang requests begin streaming after a different request finishes. Their observed throughput includes this effect. vLLM FP8 reserves a larger pool than the requested batch. Peak device memory comparisons reflect allocation policy as well as compression.

## How to read the comparisons

- **Algorithm.** Compare QC7 to K8/V8 in the same scheduling mode. QC7 selects a model-specific layout by minimizing a measured cost estimate subject to memory and calibration limits. Ten of the 28 layers reduce the number of stored history vectors. Eighteen retain all history vectors in K8/V8. See the [search space, constraints and frozen quality checks](LLAMA_QC.md).
- **GPU computing.** Compare the two offline compressed paths with the original BF16 CUDA Graph. All three prioritize prefill. The compressed readers use fixed request slots, dequantize inside attention and skip empty slots. The [earlier layer profile](LLAMA_PROFILE.md) separates projection time from attention.
- **ML systems.** Compare scheduling modes within each layout. Interactive scheduling interleaves decode with chunks of 4,032 prompt tokens and 14 layers. Compare the complete systems with vLLM, TensorRT-LLM and SGLang at the same submitted load. These implementations have different graph capture policies, memory allocators and APIs.

![First-token latency, worst pause and SLO passes at batch four](../../assets/research/live-flagship-latency.svg)

## Measurement contract

One RTX 4080 SUPER 16 GB under WSL2. All arms use the same local Meta Llama 3.2-3B **base** checkpoint at revision `13afe5124825b4f3751f836b40dafda64c1ed062`, BF16 model weights, one GPU and an 8,192-token context limit. Inputs are consecutive disjoint 8,064-token slices starting at the beginning of WikiText-2 raw test. Each batch takes the first B slices. All requests arrive together. Greedy generation ignores EOS and produces 128 tokens per request. Prefix reuse is disabled. The baseline clears its block lookup before each cohort and no two prompts share their first block.

Each engine and batch size starts a fresh process. Two complete warmups precede five measured cohorts. Batch is offered concurrency. A memory-limited engine may serve them in waves. A completed trial is retained even if some requests started streaming after others finished. Memory refusal is shown as OOM with a reason in the linked record. At batch 8 the BF16 allocator initially refused the job under its default 90% memory ceiling. Allowing the full device budget admitted B8. B12 still required 384 blocks with 290 budgeted, so the allocator rejected it before a CUDA allocation. The test uses host timestamps at the streaming API, including enqueue, scheduling, prefill, packing, sampling and decode. Loading, tokenization, text conversion and graph capture are excluded. Events returned together share a timestamp. The asynchronous adapters poll streams through an event loop. All comparisons are specific to these versions and settings.

| Arm | Fixed configuration |
|---|---|
| BF16 CUDA Graph | nano-vLLM exact batch KV allocation and offline scheduling |
| K8/V8 and QC7 | Same allocation length, fixed graph size B, Early Exit enabled in both schedules |
| vLLM 0.26.0 | V1, 0.88 GPU memory target, full decode graph mode, compilation mode 0, prefix cache off. FP8 KV uses FlashInfer E4M3 with default scaling |
| TensorRT-LLM 1.3.0 | PyTorch backend, graph sizes 1 through B, requested KV token budget B × 8,192, block reuse off |
| SGLang 1.0.0 | Triton attention, PyTorch sampling, graph limit B, prefill graphs disabled, radix cache off, static memory fraction 0.88 |

### Timing and memory

Each metric is calculated per cohort, then summarized across five trials. The tables link to individual timestamps and hashes. The min–max range describes run variability. Repeated runs on the same prompts do not establish statistical significance across workloads.

| Metric | Calculation |
|---|---|
| E2E throughput | All 128B output tokens divided by elapsed time from common arrival to final delivery |
| Streaming throughput | 127B subsequent tokens divided by time from the earliest first token to final delivery. Includes competing prefill and queue time after streaming starts |
| TTFT and TPOT | Mean time from arrival to first token and mean of (last token time − first token time) / 127 across requests |
| P95 latency | 95th percentile across requests in each run. A separate column gives P95 first-token time |
| Worst gap | Largest interval between two consecutive deliveries for one request across all five trials |
| SLO and goodput | First token within 1.5 s and every later gap at most 100 ms. Count qualifying requests and divide by elapsed seconds. Good tokens/s counts all 128 tokens of each qualifying request |
| Late starts | Number of requests with first token at or after the earliest completion. This records delivery order at the client |
| Peak GPU | Largest device-wide NVML used-memory sample across the five trials, sampled every 20 ms and at boundaries. Includes allocator reservations and other device allocations. Short peaks can be missed |
| KV demand | Persistent storage for B full 8K slots. Native tensors include scales and metadata. BF16 and FP8 payload estimates use 28 layers × 8 KV heads × 128 channels × two tensors × bytes per element. Scratch and model weights are excluded |
| KV pool | Native allocated tensor sizes or reported primary token capacity times KV payload bytes per token. An engine may reserve more than the offered load or admit fewer slots. External pool estimates exclude metadata |

### Quality and GPU checks

A separate batch-one quality run feeds four common prompts one at a time. The reference continuation contains the next 128 corpus tokens for each prompt. Each engine saves the vocabulary scores before forcing each reference token. The harness checks the generated token hash against that continuation. PPL is the exponential of mean negative log probability. KL is the mean across 512 positions of BF16-to-engine divergence over the full vocabulary. Top-1 measures argmax agreement. This is a short suffix test. It cannot establish general task quality or quality at every concurrency. The [held-out reference study](LLAMA_QC.md) uses different positions.

Nsight Systems runs separately after a warmup. A host NVTX range isolates one additional cohort. Kernel time sums recorded GPU kernel durations across that range. Replay time spans the first kernel start through the last kernel end for each graph launch, grouped by process and correlation ID. Kernel sums and replay spans overlap and must not be added. External engines can capture different operations or use different graph sizes. Kernel totals include prefill. The parser rejects captures with over 50 ms missing at either range boundary. SGLang runs an additional unscored request after the NVTX range to flush profiling buffers before its worker exits. A replay span excludes enqueue time and graph work outside its first and last kernels. No hardware counters are inferred.

### Dynamic arrivals

The [Azure experiment](SCALE.md) and [QC7 extension](LLAMA_QC.md#native-execution) retain their own request lengths, arrival times, concurrency and trial counts. Their measurements are excluded from the fixed-batch ranking.

The 35 completed configurations contributed 175 timed cohorts and 5,109 observed graph launches in separate profiling runs. Each trace matched at least one timed token-output hash for its configuration. vLLM FP8 at B8 and B12 each produced two distinct output hashes across the five greedy trials. All other completed configurations produced one each. We retained every timed trial. The separate forced-token comparison controls the continuation across engines.

### FP8 validation

An initial vLLM 0.26.0 attempt with `calculate_kv_scales=True` produced PPL 6,997.54 and 1.95% top-1 agreement on this setup. The [diagnostic record](results/flagship/fp8_diagnostic.json) preserves that failed check. The published FP8 row uses the official default scale setting throughout. We reran the quality pass, two warmups and five measured trials at every batch size after changing it. These observations do not establish a cause or generalize to other FP8 backends.

## Reproduce

Start in `experiments/recoverable_kv`. Use local weights, WikiText-2 Arrow files and separate Python environments for each official engine. Configure compatible CUDA 13 build tools, the appropriate library paths and Open MPI for TensorRT-LLM. The original machine used Open MPI 4.1.8 and Nsight Systems 2025.6.3. FlashInfer for FP8 required matching CUDA 13.0 headers, compiler, CRT and NVVM. The WSL2 vLLM run used pinned memory. All engines run serially on GPU 0.

```bash
export LARGE=/path/to/Llama-3.2-3B DATA=/path/to/wikitext-2-raw-arrow-directory
export GPU=/path/to/nanovllm/bin/python VL=/path/to/vllm/bin/python
export SG=/path/to/sglang/bin/python TRT=/path/to/tensorrt-llm/bin/python
export OUT=../../artifacts/flagship
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export OMPI_MCA_btl_tcp_if_include=eth0 OMPI_MCA_oob_tcp_if_include=eth0
arms=(dense k_off q_off exit qc7 vllm fp8 trt sglang)
bash flagship.sh "${arms[@]}"
bash flagship_aux.sh quality "${arms[@]}"
bash flagship_aux.sh profile "${arms[@]}"
```

Each command accepts individual arm names to allow different shell environments. Run dense quality first. Choose a fresh OUT directory to avoid reusing earlier successful runs. Keep local traces, token IDs and scores in OUT. To publish a new complete dataset, run `python flagship_report.py "$OUT"` in a separate checkout. To regenerate the published tables and graphics on CPU from the committed records, run the following commands.

```bash
python flagship_report.py
python flagship_tables.py
python flagship_figure.py
python -m unittest test_flagship
```
