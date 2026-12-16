#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
export OUT="${OUT:-../../artifacts/four}"
mkdir -p "$OUT"
for arm in bf16 bf16_layer qc7_layer qc7_exit; do
    "${GPU:-python}" four_bench.py "$arm"
done
"${GPU:-python}" four_report.py "$OUT"
