#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-quick}
case "$mode" in quick|full) ;; *) echo "Usage: bash unified.sh [quick|full]" >&2; exit 2 ;; esac
export OUT="${UNIFIED_RUN:-$PWD/artifacts/unified-$mode}"
export BATCHES="${BATCHES:-1}" ROUNDS="${ROUNDS:-3}"
mkdir -p "$PWD/artifacts" "$OUT/review"
export OUT="$(realpath "$OUT")"
exec 9>"$PWD/artifacts/.llama-suite.lock"
flock -n 9 || { echo "GPU suite already running"; exit 1; }
echo "Report: $OUT/review/index.html"
bash experiments/transformer_pareto/run.sh -u unified/run.py "$mode" 2>&1 | tee -a "$OUT/review/run.log"
