# Full-width mixed-precision KV cache

[Quality-constrained GPU search](QC.md) · [Non-monotone interactions and MILP proof](QC_THEORY.md)

[Serving results and GPU replay](FULL.md) · [Predictive quality and retrieval risk](PREDICTIVE.md)

- [Calibrate](mixed_calibrate.py) per-layer output error and GPU costs for 17 layouts.
- [Select](mixed_plan.py) key and value precision and BF16 page protection under memory and reader-time limits.
- [Export](export_stream.py) the selected layout to allocation.json for the [streaming runtime](../../nanovllm/recoverable).
- [Audit](retrieval_audit.py) paired retrieval losses against BF16 before deployment.

[Offline hash aggregation study](HASH.md) compares page grouping, quality and byte budgets across 41 configurations.

[Selective aggregation](SELECTIVE.md) follows the quality gate with a fixed-batch Triton and CUDA Graph benchmark.

[GPU-aware Tight MILP and fused page writes](FUSED.md) compare the fused kernels and measured-cost allocations against Compact.
