#!/usr/bin/env bash
# Run in experiments/recoverable_kv with a fresh output folder.
set -euo pipefail
: "${MODEL:?}" "${DATA:?}" "${LONG_DIR:?directory containing long.zip}"
export OUT="${OUT:-../../artifacts/selective-replay}"
export SOLVER_PYTHON="${SOLVER_PYTHON:-python}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
export SELECTIVE_STUDY="$OUT"
python selective.py "$MODEL" "$DATA" "$OUT"
"$SOLVER_PYTHON" report_selective.py "$OUT" >"$OUT/summary.json"
"$SOLVER_PYTHON" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["select3"]["passed"] else 2)' "$OUT/summary.json"
cp -r results/full/compact "$OUT/"
python selective_fit.py "$MODEL" "$DATA" "$OUT"
python test_selective_gpu.py > "$OUT/kernel.txt"
for m in dense compact select3 select6 select1; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$m" --quality
done
bash repeat_selective.sh
mkdir -p "$OUT"/native/{round2,round3}
cp "$OUT"/{native,serving}_8192*.json "$OUT/native/"
for r in round2 round3; do cp "$OUT/$r"/serving*.json "$OUT/native/$r/"; done
"$SOLVER_PYTHON" selective_benchmark.py "$OUT" > "$OUT/profile.json"
