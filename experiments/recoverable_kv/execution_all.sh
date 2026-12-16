#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?new working directory}" "${MODEL:?Qwen3-0.6B}" "${DATA:?WikiText-2 raw Arrow directory}"
export OUT MODEL DATA
export GPU="${GPU:-python}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
export QC="${QC:-$OUT/layout}"
mkdir -p "$QC" "$OUT"
if [[ ! -f "$QC/geometry.pt" ]]; then
    cp -r results/full/compact "$QC/"
    "$GPU" selective_fit.py "$MODEL" "$DATA" "$QC"
fi
if [[ ! -f "$QC/decision.json" ]]; then cp results/qc/decision.json "$QC/";fi
"$GPU" execution_check.py | tee "$OUT/check.txt"
bash execution_runs.sh dense qc
for mode in dense qc joint scaled int8 rope scaled_rope qc7; do
    if [[ ! -f "$OUT/ablation/$mode/run.json" ]];then
        "$GPU" execution_trial.py "$mode"
    fi
done
for pair in qc7:8:4 qc7:24:2 qc:8:2 dense:8:2;do
    IFS=: read -r mode b w <<< "$pair"
    if [[ ! -f "$OUT/${mode}_${b}_${w}/run.json" ]];then
        "$GPU" execution_bench.py "$mode" "$b" "$w"
    fi
done
"$GPU" execution_policy.py
