#!/usr/bin/env bash
# Run from this directory. MODEL, DATA and OUT may be absolute paths.
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B directory}" "${DATA:?WikiText Arrow directory}"
OUT="${OUT:-../../artifacts/mixed}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
export PYTHONPATH="$(cd ../.. && pwd):${PYTHONPATH:-}"
python fetch_eval.py "$OUT"
if [[ "${RECALIBRATE:-0}" == 1 ]]; then
    python mixed_calibrate.py "$MODEL" "$DATA" "$OUT"
    "$SOLVER_PYTHON" mixed_plan.py "$OUT"
    "$SOLVER_PYTHON" mixed_frontier.py "$OUT"
    "$SOLVER_PYTHON" mixed_plan.py "$OUT" --objective metric
    python export_stream.py "$OUT/../kl" "$OUT/checkpoint" "$OUT/allocation.json"
    python export_stream.py "$OUT/../kl" "$OUT/metric" "$OUT/metric.json"
else
    mkdir -p "$OUT/checkpoint" "$OUT/metric"
    cp results/mixed/checkpoint/* "$OUT/checkpoint/"
    cp results/mixed/metric/* "$OUT/metric/"
    cp results/mixed/{candidates,allocation,metric,frontier}.json "$OUT/"
fi
python variants.py "$OUT"
python test_stream.py
python test_continuous.py "$MODEL" "$OUT/checkpoint" mixed
python hellaswag.py "$MODEL" "$OUT"
for mode in dense mixed vonly metric; do
    python corpus_eval.py "$MODEL" "$DATA" "$OUT" "$mode"
done
for mode in dense mixed vonly; do
    python long_eval.py "$MODEL" "$OUT" "$mode"
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$mode" --length 8192 --quality
done
python report_mixed.py "$OUT"
