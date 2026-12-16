#!/usr/bin/env bash
# Run from experiments/recoverable_kv, with a separate output directory per study.
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B directory}" "${DATA:?WikiText raw Arrow directory}"
P="${P:-../../artifacts/predictive-replay}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
export PYTHONPATH="$(cd ../.. && pwd):${PYTHONPATH:-}"
python fetch_eval.py "$P"
cp -r results/full/compact "$P/"
if [[ "${RECALIBRATE:-0}" == 1 ]]; then
    python predictive_calibrate.py "$MODEL" "$DATA" "$P"
    "$SOLVER_PYTHON" predictive_plan.py "$P"
    for m in predictive guarded; do
        python export_stream.py "$P/../kl" "$P/$m" "$P/$m.json"
    done
else
    cp -r results/predictive/{sensitivities.json,predictive.json,guarded.json,predictive,guarded} "$P/"
fi
for m in dense compact predictive guarded; do
    python serve_bench.py "$MODEL" "$DATA" "$P" "$m" --length 8192 --quality
    python retrieval_probe.py "$MODEL" "$P" "$m"
done
for m in predictive guarded; do
    python corpus_eval.py "$MODEL" "$DATA" "$P" "$m"
    python long_eval.py "$MODEL" "$P" "$m" --passage-only
done
python predictive_validate.py "$MODEL" "$DATA" "$P"
"$SOLVER_PYTHON" report_predictive.py "$P"
"$SOLVER_PYTHON" head_ablation.py "$P"
if [[ "${RECALIBRATE:-0}" == 1 ]]; then
    python export_stream.py "$P/../kl" "$P/nohead" "$P/nohead.json"
else
    cp -r results/predictive/nohead "$P/"
fi
python ablate_pg.py "$MODEL" "$P" head
for m in compact nohead; do
    python retrieval_probe.py "$MODEL" "$P" "$m" --head
done
"$SOLVER_PYTHON" report_head.py "$P"
