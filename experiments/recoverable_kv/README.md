# KVPareto research index

[Benchmark curves](CURVES.md) · [English](../../README.md) · [繁體中文](../../README.zh-TW.md) · [Figure sources](../../docs/figures) · [All runs](results)

## Transformer compression

[Joint weight and KV experiments](../transformer_pareto/README.md) · [Ablation results](../transformer_pareto/RESULTS.md)

## Llama 3.2-3B serving

[Steady decode and memory](RESIDENCY.md) · [All configurations](RESIDENCY_TABLES.md) · [Memory trials](results/residency)

[Fixed-batch benchmark](FLAGSHIP.md) · [Nine configurations](FLAGSHIP_TABLES.md) · [Trial records](results/flagship) · [Reproduce](flagship.sh)

[QC7 calibration and MILP](LLAMA_QC.md) · [Decision and measurements](results/llama_qc) · [Reproduce QC7](llama_qc_runs.sh) · [Nsight Systems profile](LLAMA_PROFILE.md)

[Official engine comparison](SCALE.md) · [Continuous batching](SCALE_TABLES.md) · [Timelines](results/scale) · [Reproduce](scale_runs.sh)

## Matched CUDA Graph experiments

[BF16, Token × Layer, QC7 and Early Exit](FOUR.md) · [Timelines](results/four_way) · [Reproduce](four_runs.sh)

## QC7 serving API

[Full-load results](LIVE.md) · [Matched BF16 baseline](results/live) · [Reproduce](live_runs.sh) · [Previous studies](../../RESEARCH.md)

## Active requests and CUDA Graphs

[Graph buckets and empty slots](ACTIVE.md) · [Ablations](results/active_graph) · [Reproduce](active_runs.sh) · [Streaming API](active_serve.py)

## QC7 layer scheduling

[Decode every 14 layers during prefill](UNIFIED.md) · [Reproduce](unified_runs.sh) · [Timelines](results/unified_execution) · [Streaming API](unified_serve.py)

[Nsight Systems profile](NSIGHT.md) · [Kernel timings](results/unified_execution/nsight.json)

![QC7 schedule comparison](../../assets/research/unified.svg)

## QC7 prefill and decode interleaving

[Seven schedules](INTERLEAVE.md) · [Reproduce](interleave_runs.sh) · [All timelines](results/interleave)

![QC7 batch 24 interleaving](../../assets/research/interleave.svg)

## Execution planning at 8K

[QC31 kernel ablations, capacity and QC7 verification](EXECUTION.md) · [Runner](execution_all.sh) · [Data](results/execution)

![Throughput, memory and token latency](../../assets/research/execution.svg)

## End-to-end output sensitivity

[Equal-cost exchanges and ablation](OUTPUT.md) · [Layer effects](results/output/summary.json) · [GPU probes](output_probe.py)

![Predicted and native KL changes](../../assets/research/output.svg)

## Layer-wise precision at 4K

[Four models including Llama 3.2 3B](LAYER.md) · [Measurements](results/layer) · [Runner](layer_runs.sh)

![Layer allocation and matched-storage KL](../../assets/research/layer.svg)

## Three-model native CUDA Graph calibration

[Study and limitations](PORTABLE.md) · [Native runs](results/portable) · [Reproduce](portable_runs.sh) · [Lazy MILP](portable_lazy.py)

![Throughput, equal-storage validation KL and worst test PPL](../../assets/research/portable.svg)

## Native quality checks and model transfer

[Native search and cross-model study](LOOP.md) · [Measurements](results/loop) · [Runner](loop_runs.sh)

QC 31 exceeded the KL target in one native batch. An exploratory 0.0016 validation limit selected QC 7, which preserved all 78 Compact retrieval hits on reused prompts. Two further batches passed both language limits. Full-layer K8/V4 also passed all 12 blocks in the separate 2K reconstructed-cache study.

![Sparse prediction error, native batch drift and three-model quality](../../assets/research/loop.svg)

## Main result

[Quality-constrained GPU search](QC.md) tests six interacting layer groups. Against BF16 CUDA Graph at 8K, QC 31 gains 22.80% end-to-end throughput and 40.89% decode throughput while reducing resident KV by 49.11%. The incremental gain over Compact is 4.25% end-to-end, with PPL above the Compact-relative limit. [Mathematical derivation](QC_THEORY.md) · [Solver](qc_solve.py) · [Decision](results/qc/decision.json) · [Audit](results/qc/summary.json)

![Native performance and cumulative KL](../../assets/research/frontier.svg)

## Adaptive MILP search

[Calibration study](ADAPTIVE.md) · [GPU measurements](results/adaptive) · [Solver](adaptive_search.py) · [Interaction analysis](adaptive_study.py)

The same QC 31 layout was recovered in three queries plus Compact calibration. Average calibration time fell from 110.30 to 23.60 seconds over two runs in opposite order. A monotone classifier must mislabel at least 15 of the 64 measured combinations.

![Interaction order, query budget and prediction error](../../assets/research/adaptive.svg)

## Experiment history

Each row uses its own controls. Compare timings within a study.

| Study | Finding | Data |
|---|---|---|
| [Mixed precision and serving](FULL.md) | Compact gains 13.70% end-to-end over BF16 at 16K. Saved layouts from revision `87070b0` support replay. | [Full benchmark](results/full) |
| [Predictive quality](PREDICTIVE.md) | Guarded reduced average margin drift by 10.5% with unchanged accuracy. The interval includes zero. | [Retrieval](results/predictive) |
| [Hash aggregation](HASH.md) | Fewer vectors, but INT8 had lower KL in all eight blocks. | [Hash](results/hash) |
| [Selective aggregation](SELECTIVE.md) | Grouping four layers reduced KV by 49.31 MiB and throughput by 3.41%. | [Selective](results/selective) |
| [Fused packing](FUSED.md) | At fixed KV size, Tight packing fell from 304.22 to 15.14 ms. The original ran in one process, fused in three. | [Fused](results/fused) |
| [Joint calibration](QC.md) | Nine constraints preserve 35 measured layouts. Retrieval uncertainty remains above target. | [Joint](results/qc) |

## Compact implementation

- [Calibrate](mixed_calibrate.py) per-layer output error and GPU costs for 17 layouts.
- [Select](mixed_plan.py) key and value precision and BF16 page protection under memory and reader-time limits.
- [Export](export_stream.py) the selected layout to allocation.json for the [streaming runtime](../../nanovllm/recoverable).
- [Audit](retrieval_audit.py) paired retrieval losses against BF16 before deployment.
