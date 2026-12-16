# Recoverable KV Graph

A Qwen3 research prototype built on [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm). It selects a value-cache rank and correction budget for each transformer layer, then replays a fixed CUDA Graph with GPU-selected page corrections. The native LLM.generate API supports optional fixed-batch and streaming metric caches. The separate research decoder remains available for controlled comparisons.

## Full-width streaming KV

[Native INT4/INT8 kernels, per-layer search and results](experiments/recoverable_kv/FULL.md) cover a rolling BF16 window and packed values with no rank reduction. On Qwen3-0.6B, RTX 4080 SUPER, batch 4 and 16K, the compact plan measured 149.65 generated tokens/s including prefill versus 131.63 with dense CUDA Graph replay. The workload's KV footprint fell from 7,168 to 4,112 MiB before reader scratch space. The numbers are medians of three warmed runs with 128 output tokens per request. See the report for quality trade-offs and the [inference configurations](experiments/recoverable_kv/results/full).

## Mixed-precision K/V

[PG-19 diagnostics](experiments/recoverable_kv/PRIORITIES.md) compare rank reduction, full-width INT4 values and an extended BF16 window on two sets of book excerpts. Those early diagnostics used a quality simulation. The newer full-width study above includes the native reader.

[Configuration, full WikiText-2 PPL and six evaluations](experiments/recoverable_kv/MIXED.md) cover per-layer key precision, value precision and rank selection. At 8K and batch 4 the mixed configuration used 2,935.78 MiB of KV versus 3,584 MiB for BF16. It saved another 251.25 MiB over the matched V-only configuration, with 0.84% lower measured end-to-end throughput. Full WikiText-2 PPL rose from 19.1674 to 19.1780. The PG-19 sample showed a larger increase of 3.11%.

## Streaming and quantization

[Streaming guide and benchmark data](experiments/recoverable_kv/QUANT.md) cover fused page compression, incremental rollover, continuous batching and packed INT8/INT4 value codes. On the 16K batch-4 run, INT8 generated 137.62 tokens/s versus 131.48 for dense KV and 136.16 for streaming BF16. The [inference parameters](experiments/recoverable_kv/results/quant/checkpoint) can be used with a local Qwen3-0.6B model.

## Fixed-batch native serving

[KL supervision, Tensor Core kernels and end-to-end benchmarks](experiments/recoverable_kv/KL_SERVING.md) cover prefill, packing, scheduling and sampling. At batch 4 and a 16K window the KL version measured 135.27 generated tokens/s versus 132.49 with dense KV. BF16 MMA measured 134.81. These small differences may vary by run.

## Earlier decode-only results

On an RTX 4080 SUPER with Qwen3-0.6B BF16, the layer-wise configuration at batch 4 and 16,384 tokens reduced KV storage from 7,168 to 6,371 MiB and increased decode throughput from 255.17 to 275.22 tokens/s. The fused variant reached 275.34 tokens/s. Fusion had no consistent advantage across the tested shapes.

Measurements cover 128 greedy decode steps after prefill. They exclude packing, graph capture and serving overhead. Teacher-forced perplexity rose from 12.749 to 12.828 with the unfused configuration. Results are approximate and workload-specific.

## Explore the experiments

- [Unified metric for compression, allocation and routing, with matched benchmarks](experiments/recoverable_kv/UNIFIED.md)
- [Multi-request benchmarks and fusion](experiments/recoverable_kv/SCALE.md)
- [All-layer calibration and decoding](experiments/recoverable_kv/DEPTH.md)
- [Metric Head and routing ablations](experiments/recoverable_kv/ROUTING.md)
- [Packed KV reader and correctness checks](experiments/recoverable_kv/README.md)
- [Metric Head kernels](experiments/metric_head/README.md)

Inspect the recorded data with Python alone.

```bash
cd experiments/recoverable_kv
python report_depth.py results/depth
python report_scale.py results/depth/scale.json
```

For GPU experiments install the project locally with `pip install -e .` and install PyArrow. See the linked instructions for model and dataset paths. Model weights, source datasets and private research materials are excluded.

[Upstream documentation](UPSTREAM.md) · [MIT license](LICENSE)
