# Llama 3.2-3B · KVPareto, vLLM, SGLang and TensorRT-LLM

[Project](../../README.md) · [Reproduction](scale_runs.sh) · [Latency tables](SCALE_TABLES.md) · [Raw timelines](results/scale) · [Separate Llama QC7 experiment](LLAMA_QC.md)

**KVPareto led on four long prompts. vLLM led in throughput under bursty arrivals.** The strongest evidence for the scheduler is the reduction in long pauses. The strongest evidence for compression is the throughput gain at a fixed schedule.

## Long prompts

![Llama 3.2-3B on four simultaneous long prompts](../../assets/research/live-scale-fixed.svg)

Scheduled K8/V8 with idle-slot exit reached **116.77 tok/s**, 3.75% above the native BF16 baseline and 4.16% above vLLM. Its first-token P95 was 2.50 s versus 2.42 s for vLLM. Scheduling alone reduced the worst token gap from 1,826 to 185 ms. At the same schedule, K8/V8 raised throughput from 110.04 to 115.90 tok/s. The extra 0.75% with Exit is within the observed run ranges.

## Do requests keep moving as new ones arrive?

![Throughput and requests meeting both latency limits at two arrival rates](../../assets/research/live-scale-trace.svg)

KVPareto completed all 16 requests with four slots. At 4× arrivals, 14 requests began streaming after a completion while another stream was live. KVPareto delivered **211.29 tok/s**, 2.28% below vLLM. Its worst gap was 91 ms versus 157 ms for vLLM. It met both latency limits on 13 requests versus 10 for vLLM. This short replay includes an initial quiet period and cannot establish sustained capacity.

Maximum submission lag at 4× was 12 ms for KVPareto, 46 ms for vLLM, 1.8 ms for SGLang and 0.9 ms for TensorRT-LLM. The scheduled arrival clock charges this delay to latency. Differences in polling and submission granularity can affect these measurements.

## What was ported?

- **Llama 3.2-3B** uses the [native engine](../../nanovllm/recoverable/interactive.py). Its 28 full-attention layers can use K8/V8 with a BF16 first page and rolling tail. In the scheduled setting each slice covers up to 4,032 tokens and 14 layers.
- **T × L** gives ready requests a decode step between prefill slices. Unfinished prompts keep their slots. **Exit** skips empty attention slots during graph replay. The two K8/V8 variants differ only in this check. Both use the shared [packed reader](../../nanovllm/recoverable/kernels.py). Neither reuses QC7's model-specific aggregation projections. The first four rows isolate scheduling, compression and early exit within KVPareto.

## Measurement contract

One RTX 4080 SUPER, 16 GiB, WSL2, TP=1, BF16 checkpoint weights, greedy sampling, EOS ignored, maximum four live requests and 8,192 tokens per sequence. All runs use identical prompt IDs across engines. Snapshot revisions and SHA-256 hashes of the input token buffers are stored in the JSON. Each engine runs on the GPU separately. No repeated prompt prefix reuse, network, input tokenization or output text decoding is included.

[The driver](scale_run.py) starts the wall clock before the first submission and stops when the final token IDs are observed by the Python client. Timing includes queueing, prefill, packing, scheduling and decode. Setup and warmup are excluded. Engine APIs, internal IPC, graph capture shapes, cache reservation and CUDA software stacks vary. These are deployment comparisons under one workload and resource ceiling. They do not isolate kernel speed or establish the best possible tuning for any engine.

- **Fixed** submits four prompts of 8,064 tokens at time zero and generates 128 tokens each. One identical warmup precedes three measured cohorts. Rate and P95 use the median of three trial statistics. Worst gap spans all three trials.
- **Trace** replays the first 16 consecutive rows of the [Azure conversation trace](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_conv.csv), preserving relative arrival times to microsecond precision and both token counts. **4×** divides arrival times by four. A short untimed mixed-length warmup precedes these runs. Each rate has one measured replay, so small differences are uncertain. The trace supplies lengths and timing. The token content comes from WikiText-2 test. This experiment does not measure a live network service.
- **Latency** starts at the scheduled arrival, including any delay before the next submission opportunity. The driver submits due work between engine steps. Each raw file records actual submission times and per-token delivery times. Python clients can observe several tokens in one response. A request passes if its first token arrives within 1.5 s and every subsequent gap is at most 100 ms. A refill counts a request that starts streaming after an earlier completion while another response is still streaming. This is an observable sign of continuous batching. It does not directly count GPU slot transitions.

Trace credit under [CC BY](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE) goes to Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, [Splitwise, ISCA 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md). The [derived trace](results/scale/trace.json) contains relative seconds, context tokens and generated tokens.

## Quality and reproducibility

A separate [teacher-forced check](scale_quality.py) uses the next 128 WikiText-2 tokens after each of the four prompts. This is a 512-position spot check against KVPareto's BF16 baseline. It does not measure full-corpus PPL, long-range retrieval or the quality of the official engines.

| Llama 3.2-3B | PPL | Mean KL from BF16 | Top-1 match |
|---|---:|---:|---:|
| [BF16](results/scale/quality_llama_dense.json) | 5.96695 | 0 | 100% |
| [Scheduled K8/V8 + Exit](results/scale/quality_llama_exit.json) | 5.97020 | 0.000492 | 98.83% |

| Engine | Runtime | Measured settings |
|---|---|---|
| KVPareto | PyTorch 2.8.0+cu128 | Native Llama graph, exact four-slot capacity, greedy token selection in the harness |
| vLLM 0.26.0 | PyTorch 2.11.0+cu130 | Full decode graphs, Inductor off, FlashInfer sampler off, prefix cache off, GPU utilization target 0.88 |
| SGLang 1.0.0 | PyTorch 2.14.1 | Decode graphs, prefill graphs off, Triton attention, PyTorch sampling, radix cache off, static fraction 0.88 |
| TensorRT-LLM 1.3.0 | PyTorch 2.14.0 | PyTorch backend, decode graphs 1–4, 32,768 KV tokens, block reuse off |

Use separate environments for these releases. Supply their Python executables via the variables below. The official engines use unmodified Python packages and the [streaming adapters](scale_async.py). This WSL2 run used pinned memory for vLLM, Open MPI 4.1.8 bound to eth0 for TensorRT-LLM, and CUDA 13 build tools for the official engines. Set CUDA and MPI paths for the local installation. The individual arm argument lets each engine run in its own environment.

```bash
cd experiments/recoverable_kv
export LARGE=/path/to/Llama-3.2-3B DATA=/directory/containing/wikitext-test.arrow
export OUT=../../artifacts/llama-bench
export GPU=/path/to/nanovllm/bin/python VL=/path/to/vllm/bin/python
export SG=/path/to/sglang/bin/python TRT=/path/to/tensorrt-llm/bin/python
export OMPI_MCA_btl_tcp_if_include=eth0 OMPI_MCA_oob_tcp_if_include=eth0
bash scale_runs.sh dense layer packed exit
bash scale_runs.sh vllm sglang trt
for arm in dense exit; do
  PYTHONPATH=../.. "$GPU" scale_quality.py llama "$arm"
done

# Rebuild tables and figures offline from the committed traces
python scale_report.py
python scale_figures.py
```

To use the Llama path in nano-vLLM, set `kv_policy="k8v8"`, `kv_schedule="interactive"`, `max_num_seqs=4` and `max_model_len=8192`. Use `kv_early_exit=False` to run the third configuration. The benchmark replaces sampling with greedy selection and calls the step API for timed arrivals.
