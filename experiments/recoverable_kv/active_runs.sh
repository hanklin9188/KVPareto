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
"$GPU" active_bench.py
"$GPU" active_quality.py
"$GPU" active_report.py "$OUT"
ACTIVE_SMOKE=1 "$GPU" -m unittest test_active
if [[ "${PROFILE:-0}" == 1 ]]; then bash active_profile.sh; fi
