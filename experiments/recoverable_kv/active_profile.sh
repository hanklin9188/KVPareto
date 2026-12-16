#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$OUT/attention" "$GPU" active_profile.py
"$GPU" active_profile.py "$OUT/attention.sqlite"
