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
"$GPU" interleave_bench.py serial two_waves wave single
"$GPU" interleave_bench.py half quarter eighth
"$GPU" interleave_report.py "$OUT"
"$GPU" interleave_quality.py
