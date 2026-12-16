#!/usr/bin/env bash
# Reuse the fixed-batch serving driver. Separate processes avoid allocator and JIT carryover.
set -euo pipefail
: "${MODEL:?}" "${DATA:?}"
OUT="${OUT:-../../artifacts/fused-replay}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
if [[ "${1:-all}" == all ]]; then
    mkdir -p "$OUT"
    cp -r results/full/compact "$OUT/"
    python selective_fit.py "$MODEL" "$DATA" "$OUT"
    for m in dense compact tight select3 fused3 fused_tight; do
        python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --quality
    done
fi
python fused_calibrate.py "$MODEL" "$DATA" "$OUT"
"$SOLVER_PYTHON" fused_plan.py "$OUT"
for m in quality_tight gpu_tight gpu_select; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --quality
done
for r in 2 3; do
    dir="$OUT/r$r"
    mkdir -p "$dir"
    cp -r "$OUT"/{compact,geometry.pt,gpu_plans.json} "$dir/"
    modes=(gpu_tight fused_tight compact)
    if [[ "$r" == 3 ]]; then modes=(compact fused_tight gpu_tight); fi
    for m in "${modes[@]}"; do
        python serve_bench.py "$MODEL" "$DATA" "$dir" "$m"
    done
done
python test_fused_gpu.py > "$OUT/kernel.txt"
python fused_quality.py "$MODEL" "$DATA" "$OUT"
for r in 2 3; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT/r$r" quality_tight
done
python fused_ablation.py > "$OUT/ablation.json"
"$SOLVER_PYTHON" report_fused.py "$OUT" > "$OUT/summary.json"
