# KVPareto research index

[English](../../README.md) · [繁體中文](../../README.zh-TW.md) · [Figure sources](../../docs/figures) · [All runs](results)

## Main result

[Quality-constrained GPU search](QC.md) tests six interacting layer groups. QC 31 improves 8K throughput by 4.25% over Compact but misses the native PPL limit. [Mathematical derivation](QC_THEORY.md) · [Solver](qc_solve.py) · [Decision](results/qc/decision.json) · [Audit](results/qc/summary.json)

![Native performance and cumulative KL](../../assets/research/frontier.svg)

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
