#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B}" "${DATA:?WikiText-2 Arrow folder}" "${OUT:?fresh results folder}"
export MODEL DATA OUT
export GPU="${GPU:-python}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
export QC="${QC:-$OUT/layout}"
mkdir -p "$OUT" "$QC"
if [[ ! -e "$QC/geometry.pt" ]];then
    cp -r results/full/compact "$QC/"
    "$GPU" selective_fit.py "$MODEL" "$DATA" "$QC"
fi
if [[ ! -e "$QC/decision.json" ]];then cp results/qc/decision.json "$QC/";fi
"$GPU" unified_prefill.py
"$GPU" unified_bench.py mixed layer7 split mixed4k tile serial
"$GPU" unified_bench.py pod layer14
"$GPU" unified_bench.py layer10 third adaptive100 adaptive200
"$GPU" unified_bench.py balanced
"$GPU" unified_quality.py tile third mixed mixed4k layer10 serial layer7 layer14 split pod adaptive100 adaptive200 balanced
"$GPU" unified_report.py "$OUT"
