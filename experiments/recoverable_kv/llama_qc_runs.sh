#!/usr/bin/env bash
# Train, calibrate, export a new package asset, then score the frozen layout.
set -euo pipefail
cd "$(dirname "$0")"
: "${LARGE:?Llama-3.2-3B snapshot}" "${DATA:?WikiText-2 Arrow directory}" "${LONG_DIR:?directory containing LongBench long.zip}"
export LARGE DATA LONG_DIR
export OUT="${OUT:-../../artifacts/llama_qc}"
export GPU="${GPU:-python}"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
mkdir -p "$OUT"
for phase in fit cal; do "$GPU" llama_calibrate.py "$phase"; done
"$GPU" llama_export.py "$OUT" ../../nanovllm/recoverable
"$GPU" -m unittest test_llama_qc
export LLAMA_AUDIT=1
bash scale_runs.sh dense qc7 exit
"$GPU" llama_calibrate.py test
for arm in exit qc7; do "$GPU" llama_needle.py "$arm"; done
"$GPU" llama_report.py "$OUT"
