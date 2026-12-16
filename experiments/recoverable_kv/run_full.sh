#!/usr/bin/env bash
# Run inside experiments/recoverable_kv. Requires a local Qwen3-0.6B and WikiText Arrow files.
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B directory}" "${DATA:?WikiText raw Arrow directory}"
OUT="${OUT:-../../artifacts/full-replay}"
SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
export PYTHONPATH="$(cd ../.. && pwd):${PYTHONPATH:-}"
python fetch_eval.py "$OUT"
cp -r results/full/{candidates.json,adaptive.json,projected.json,compact.json,compact,direct,direct_k,recent,projected,adaptive} "$OUT/"
python test_full.py
python test_continuous.py "$MODEL" "$OUT/direct_k"
for n in 8192 16384; do
    for m in dense direct_k adaptive compact direct recent; do
        if [[ $n == 16384 && ( $m == direct || $m == recent ) ]]; then continue; fi
        python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --length "$n" --quality
    done
done
python serve_bench.py "$MODEL" "$DATA" "$OUT" compact --batch 6 --length 8192
for m in dense direct direct_k recent adaptive projected compact; do
    python corpus_eval.py "$MODEL" "$DATA" "$OUT" "$m"
done
for m in dense adaptive direct_k compact; do
    python long_eval.py "$MODEL" "$OUT" "$m"
done
python ablate_pg.py "$MODEL" "$OUT"
"$SOLVER_PYTHON" report_full.py "$OUT"
"$SOLVER_PYTHON" book_intervals.py "$OUT/full_pg.json"
