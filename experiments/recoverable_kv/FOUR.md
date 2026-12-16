# KVPareto · What changes when we interleave prefill and decode?

[Overview](../../README.md) · [繁體中文](../../README.zh-TW.md) · [Raw timelines and quality](results/four_way) · [Batch 24 and offline runs](LIVE.md)

![Four matched CUDA Graph runs](../../assets/research/live-four-way.svg)

**QC7 with Token × Layer scheduling reached 365.80 output tok/s.** Relative to the original BF16 CUDA Graph it gained 16.69%, cut peak PyTorch allocation by 31.50% and reduced the longest stall by 93.58%. P95 time to first token rose by 180 ms. The choice depends on whether a user values a prompt start or continuous output.

| Graph | Three trials in order (tok/s) | Earliest token | P95 gap | Met both limits |
|---|---|---:|---:|---:|
| A · BF16 | 313.47 / 310.86 / 316.39 | 346 ms | 15.25 ms | 2/8 |
| B · BF16 + Token × Layer | 296.15 / 297.50 / 296.27 | 182 ms | 63.01 ms | 7/8 |
| C · QC7 + Token × Layer | 367.79 / 365.80 / 357.14 | 181 ms | 61.69 ms | 7/8 |
| D · C + Early Exit | 362.36 / 363.20 / 362.22 | 183 ms | 61.37 ms | 7/8 |

Both limits apply per request, with first token within 1.5 s and every subsequent gap within 100 ms. Values after the three rates are medians across trials. P95 gap pools 1,016 intervals per trial. A few long pauses can disappear in that percentile.

![Tick marks show each of eight requests progressing through 128 output tokens](../../assets/research/live-four-timeline.svg)

- **A → B · Scheduling costs 5.49% throughput.** A prefills two prompts per wave. The first pair waits over a second for token two. B stages one prompt at a time and lets ready requests decode between slices of 4,032 tokens × 14 layers. Its BF16 staging buffer adds memory pressure. All scheduled variants hold one unfinished prompt out of decode until all 28 layers finish both chunks.
- **B → C · QC7 gains 23.47%.** The compressed backend includes direct page addressing, in-attention dequantization and slot mapping. This comparison measures their combined effect. Both engines use the same scheduler and replay width.
- **C → D · Early Exit changes throughput by −0.94%.** Only the empty-slot checks in QC7 attention change. All active requests still execute all layers. The ranges overlap, so three runs do not establish a speed benefit or regression. Once all slots are busy there is no empty work to skip.

## Quality on identical continuations

| Graph | PPL | Mean KL from A | Top-1 match |
|---|---:|---:|---:|
| A | 22.7813 | 0 | 100% |
| B | 22.7813 | ≈0 | 100% |
| C | 22.7237 | 0.000995 | 98.14% |
| D | 22.7237 | 0.000995 | 98.14% |

An untimed teacher-forced pass scores 1,024 positions using the complete vocabulary. C and D are exactly equal in FP32 log probabilities. B differs slightly from A, with a raw mean KL of −7.24 × 10⁻¹² from numerical roundoff. This small WikiText-2 sample cannot establish an overall quality improvement.

## Protocol and reproduction

One RTX 4080 SUPER, PyTorch 2.8.0+cu128, Qwen3-0.6B BF16 weights. Eight simultaneous requests fit all four configurations. A 24-slot dense KV cache alone would require 21 GiB. The [24-slot throughput record](LIVE.md) is a separate experiment.

Each arm runs in its own process, A through D in order. The benchmark pins decode replay to eight slots, including partially occupied steps, and allocates capacity for 8 × 8,192 tokens. Each trial starts with a fresh scheduler and no cached prefixes. The first eight 8,193-token blocks from WikiText-2 test supply 8,064 prompt tokens and 128 teacher targets each. Timed generation samples at temperature 1 with EOS ignored. Different scheduling orders can consume random draws differently.

Wall time covers synchronous `LLM.generate` through final device synchronization, including prefill, packing, scheduling, sampling and output decoding. Loading, graph capture, input tokenization and the warmup (seed 42) are excluded. Seeds 43–45 supply the medians. Peak allocation and worst gap take the maximum over all three runs. Timestamps mark scheduler receipt of tokens on the host, excluding network delivery. Fixed order and limited repetitions make small differences uncertain.

```bash
cd experiments/recoverable_kv
export MODEL=/path/to/Qwen3-0.6B
export DATA=/directory/containing/wikitext-test.arrow
export OUT=../../artifacts/four
bash four_runs.sh
# Regenerate the published figures from the committed JSON with NumPy
python four_report.py
```

The [driver](four_bench.py) also exercises 11 mixed-length prompts in eight slots for B–D after timing. Local teacher tensors stay under `OUT`. [Summary](results/four_way/summary.json) · [Report generator](four_report.py) · [Shared scheduler](../../nanovllm/recoverable/interactive.py)
