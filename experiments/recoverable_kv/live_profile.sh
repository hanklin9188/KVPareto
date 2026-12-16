#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$OUT/full" "$GPU" live_bench.py profile
"$GPU" live_trace.py "$OUT/full.sqlite"
