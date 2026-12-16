# Llama 3.2-3B · QC7 calibration and serving

[Project](../../README.md) · [Results](results/llama_qc/summary.json) · [MILP decision](results/llama_qc/decision.json) · [Reproduce QC7](llama_qc_runs.sh) · [Nsight Systems profile](LLAMA_PROFILE.md)

**QC7 saves another 135.07 MiB of KV storage over scheduled K8/V8 at four 8K slots.** The median throughput gain was 1.59% with overlapping three-run ranges. K8/V8 had lower KL and higher throughput in the burst replay. Use QC7 when KV capacity matters and confirm quality on the target workload.

![Per-layer layout and measured CUDA Graph results](../../assets/research/live-llama-qc7.svg)

## Native execution

One RTX 4080 SUPER 16 GB under WSL2, Llama-3.2-3B base at `13afe5124825b4f3751f836b40dafda64c1ed062`. Four simultaneous prompts each have 8,064 input tokens and 128 greedy output tokens. One warmup precedes three timed runs. Timing covers prefill, packing and decode through the engine, excluding tokenization, model load and graph capture. KV counts cover allocated cache data and metadata, excluding weights, scratch and the 320 KiB projection file.

| CUDA Graph | Output tok/s range | Median | KV MiB | Native PPL | KL from BF16 |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 113.85–114.03 | 113.92 | 3584.00 | 5.96695 | 0 |
| Scheduled K8/V8 | 115.36–116.83 | 115.45 | 1943.70 | 5.97020 | 0.000492 |
| Scheduled QC7 | 115.57–117.55 | 117.28 | 1808.63 | 5.97986 | 0.001438 |

Both compressed arms use Token × Layer scheduling and idle-slot Early Exit. Against the original BF16 graph the combined change saves **49.54%** of KV storage and improves median throughput **2.95%**. The comparison with K8/V8 isolates the layout change. Native quality uses a separate teacher-forced pass over 512 positions with the same prompts.

| Azure replay | K8/V8 tok/s | QC7 tok/s | K8/V8 → QC7 P95 TTFT | Requests meeting both limits, each arm |
|---|---:|---:|---:|---:|
| Original arrivals | 103.02 | 103.10 | 304 → 247 ms | 16/16 |
| 4× arrivals | 209.53 | 206.87 | 1736 → 1850 ms | 12/16 |

Each replay uses one 16-request slice with a 1.5 s first-token limit and 100 ms limit on every subsequent gap. See [trace protocol and earlier official engine study](SCALE.md). That study used K8/V8. No external engines were retimed here.

## From queries to a deployable layout

1. **Fit query geometry.** [Calibration](llama_calibrate.py) takes the last 256 post-RoPE queries from each of two 8,192-token WikiText-2 train windows. For each KV head pool its three query heads into a matrix Q with m = 1,536 rows. Project keys with QᵀR / √(128m) for a Gaussian matrix R with 16 columns. The expected squared projected distance divided by 16 estimates the mean squared change in scaled attention logits. The sign bits give the hash. This approximation guides grouping. Final output quality determines eligibility.
2. **Screen layers.** On validation windows 0–1, compare four alternatives at each of 28 layers against K8/V8 everywhere. [Search](llama_search.py) assigns the lowest worst incremental KL among unused layers to six switches in the order below. Within a page, the native kernel sorts by hash and merges adjacent pairs, preserving group size in attention through a log multiplicity term.
3. **Measure interactions.** Evaluate all 64 combinations on validation windows 2–7. The reference evaluator expands compressed history by multiplicity, reruns the last 256 input positions and scores the last 128 predictions per window. Measure joint effects directly so a combination can fail even when each individual change passes.
4. **Minimize estimated GPU time.** For each layer layout use the median of pack time plus 127 decode steps over profiles at layers 0, 13 and 27. Sum these costs across layers. The [MILP](qc_solve.py) limits KV to 60% of BF16, PPL increase to 0.5% over the better of BF16 and K8/V8, mean BF16-to-candidate KL to 0.002 nats and loss of K8/V8 retrieval hits to 5%. Check language constraints on the full calibration set and each leave-one-window-out mean. Three cuts exclude exactly the failing combinations. Enumeration verifies the lowest estimated cost among 50 feasible plans. The search covers this menu only and timing estimates omit model computation outside the KV kernels.

| Bit | Layers, zero-based | History vectors per 256 | Precision | Selected |
|---:|---|---:|---|---|
| 0 | 11 | 128 | K8/V8 | yes |
| 1 | 4 | 128 | K8/V4 with three extra BF16 pages | yes |
| 2 | 20, 23 | 192 | K8/V8 | no |
| 3 | 7, 21 | 192 | K8/V8 | yes |
| 4 | 16, 19, 3 | 224 | K8/V8 | yes |
| 5 | 17, 27, 25 | 224 | K8/V8 | yes |

QC7 names the policy family. **Mask 59** aggregates ten layers, keeps full K8/V8 history in eighteen and retains BF16 edges. Calibration KL was 0.001617, reaching 0.001695 across the leave-one-out checks. Enabling all switches raised mean KL to 0.002231 and failed the limit.

## Frozen quality checks

WikiText-2 test windows 8–19 use the same reference evaluator, with 1,536 scored positions. This sample is separate from the native run and covers part of the test split.

| Layout | PPL | KL from BF16 | Adapted retrieval |
|---|---:|---:|---:|
| BF16 | 5.18860 | 0 | 4/32 |
| K8/V8 | 5.19773 | 0.000632 | 4/32 |
| QC7 | 5.20227 | 0.001849 | 4/32 |

QC7 increases PPL by 0.264% over BF16. KL is close to the limit. The adapted LongBench passage retrieval task truncates each of 30 paragraphs to 220 tokens and scores a forced choice among 30 labels. QC7 preserved 2/2 K8/V8 hits on calibration items 24–39 and 4/4 on test items 40–71. These denominators are too small to establish a 5% population risk bound.

Both compressed engines recovered **24/24** synthetic three-digit needles at four depths in 8,064 tokens. The [test](llama_needle.py) forces one space before the greedy answer so compressed decode must read the cache. This checks simple recall only.

## Run

Use the [local installation](../../README.md#run-locally) with Llama base weights. The package includes the selected projections and their checksum.

```python
from nanovllm import LLM, SamplingParams

model = LLM("/path/to/Llama-3.2-3B", kv_policy="qc7", kv_schedule="interactive",
            max_num_seqs=4, max_model_len=8192)
print(model.generate(["What is a KV cache?"], SamplingParams(max_tokens=128)))
```

From this directory, regenerate the summary and figure on CPU with `python llama_report.py`. To rerun the MILP from the archived measurements without loading model weights, use the experiment environment with SciPy and PyTorch.

```bash
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
audit=$(mktemp -d)
cp results/llama_qc/{screen,profile,cal}.json "$audit/"
OUT="$audit" python llama_search.py
cmp "$audit/decision.json" results/llama_qc/decision.json
```

To repeat calibration and GPU tests, use a checkout where the runner can replace the Llama projection asset. Install SciPy with MILP support and the experiment dependencies. The runner fetches the Azure CSV unless TRACE points to a local copy.

```bash
export LARGE=/path/to/Llama-3.2-3B
export DATA=/path/to/wikitext-2-raw-v1/arrow-directory
export LONG_DIR=/path/to/directory-containing-long.zip
bash llama_qc_runs.sh
```

The output defaults to `../../artifacts/llama_qc`. Hardware timings can change the chosen plan. [Committed measurements](results/llama_qc) preserve the inputs to the reported decision.
