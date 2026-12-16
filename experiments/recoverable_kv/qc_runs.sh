#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?}" "${DATA:?}"
OUT="${OUT:-../../artifacts/qc-replay}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
if [[ "${1:-all}" == all ]]; then
    mkdir -p "$OUT"
    cp -r results/full/compact results/fused/gpu_plans.json "$OUT/"
    python selective_fit.py "$MODEL" "$DATA" "$OUT"
    QC_SPLIT=cal python qc_measure.py "$MODEL" "$DATA" "$OUT"
    "$SOLVER_PYTHON" qc_solve.py "$OUT"
    QC_SPLIT=test python qc_measure.py "$MODEL" "$DATA" "$OUT"
fi
for m in dense compact qc gpu_tight qc_add; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --quality
done
for r in 2 3; do
    dir="$OUT/r$r"
    mkdir -p "$dir"
    cp -r "$OUT"/{compact,geometry.pt,decision.json,gpu_plans.json} "$dir/"
    modes=(gpu_tight qc compact)
    if [[ "$r" == 3 ]]; then modes=(qc compact gpu_tight); fi
    for m in "${modes[@]}"; do
        python serve_bench.py "$MODEL" "$DATA" "$dir" "$m"
    done
done
"$SOLVER_PYTHON" report_qc.py "$OUT" > "$OUT/summary.json"
