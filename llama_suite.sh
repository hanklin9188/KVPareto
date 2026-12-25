#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
if [[ -z ${LLAMA_RUN:-} ]]; then
    shopt -s nullglob
    runs=("$root"/artifacts/transformer-full-20*)
    if (( ${#runs[@]} )); then
        LLAMA_RUN="${runs[-1]}"
    else
        LLAMA_RUN="$root/artifacts/transformer-full-$(date +%Y%m%d-%H%M%S)"
    fi
fi
export OUT=$(realpath -m "$LLAMA_RUN")
export PY="${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}"
export GPU="$PY"
export BATCHES="1 4 8" BUDGET=16000 TTFT=10000
mkdir -p "$root/artifacts"
mkdir -p "$OUT/review"
echo "Report: $OUT/review/index.html"
exec 9>"$root/artifacts/.llama-suite.lock"
flock -n 9 || { echo 'Another suite is running'; exit 1; }
bash experiments/transformer_pareto/run.sh -u suite.py "$@" 2>&1 | tee -a "$OUT/review/run.log"
