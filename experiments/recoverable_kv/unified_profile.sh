#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Qwen3-0.6B}" "${DATA:?WikiText-2 Arrow directory}" "${OUT:?profile directory}"
export MODEL DATA OUT
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
GPU=${GPU:-python}
mkdir -p "$OUT"
if [[ ${1:-} == compute ]]; then
    ncu --profile-from-start off --kernel-name "regex:${FILTER:-flash_fwd|_seal|gemm}" \
        --launch-count 1 --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed \
        -o "$OUT/compute" "$GPU" unified_profile.py tile
    exit
fi
for plan in tile split; do
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o "$OUT/$plan" "$GPU" unified_profile.py "$plan"
done
"$GPU" unified_trace.py "$OUT"
