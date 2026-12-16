#!/usr/bin/env bash
# Run inside experiments/recoverable_kv. Requires a local Qwen3-0.6B and WikiText Arrow files.
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B directory}" "${DATA:?WikiText raw Arrow directory}"
OUT="${OUT:-../../artifacts/full-replay}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
export PYTHONPATH="$(cd ../.. && pwd):${PYTHONPATH:-}"
python fetch_eval.py "$OUT"
mkdir -p "$OUT/checkpoint"
cp results/mixed/checkpoint/* "$OUT/checkpoint/"
python full_plans.py "$OUT"
if [[ "${RECALIBRATE:-0}" == 1 ]]; then
    FULL_WIDTH=1 python mixed_calibrate.py "$MODEL" "$DATA" "$OUT"
    "$SOLVER_PYTHON" full_search.py "$OUT"
    for m in adaptive projected metric_full compact; do
        python export_stream.py "$OUT/../kl" "$OUT/$m" "$OUT/$m.json"
    done
else
    cp results/full/{candidates,adaptive,projected,metric_full,compact}.json "$OUT/"
    for m in adaptive projected metric_full compact; do
        mkdir -p "$OUT/$m"
        cp results/full/"$m"/* "$OUT/$m/"
    done
fi
python test_full.py
python test_stream.py
python test_continuous.py "$MODEL" "$OUT/direct_k" mixed
cp "$OUT/continuous_mixed.json" "$OUT/continuous_direct_k.json"
for n in 8192 16384; do
    for m in dense direct_k adaptive compact direct recent; do
        if [[ $n == 16384 && ( $m == direct || $m == recent ) ]]; then continue; fi
        python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --length "$n" --quality
    done
done
python serve_bench.py "$MODEL" "$DATA" "$OUT" compact --batch 6 --length 8192
for m in dense direct direct_k recent adaptive projected metric_full compact; do
    python corpus_eval.py "$MODEL" "$DATA" "$OUT" "$m"
done
for m in dense adaptive direct_k compact; do
    python long_eval.py "$MODEL" "$OUT" "$m"
done
python ablate_pg.py "$MODEL" "$OUT" full
python report_full.py "$OUT"
python book_intervals.py "$OUT/full_pg.json"
