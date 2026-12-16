#!/usr/bin/env bash
# Use a fresh output directory for each pair of primary and exploratory trials.
set -euo pipefail
: "${MODEL:?}" "${LLAMA:?}" "${SMOL:?}" "${DATA:?}" "${LONG_DIR:?}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
export LONG_DIR
OUT="${OUT:-../../artifacts/loop-replay}"
mkdir -p "$OUT/transfer"
python selective_fit.py "$MODEL" "$DATA" "$OUT"
python native_loop.py "$MODEL" "$DATA" "$OUT"
python native_loop.py "$MODEL" "$DATA" "$OUT" --reserve
python native_loop.py "$MODEL" "$DATA" "$OUT" --confirm
python loop_retrieval.py "$MODEL" "$DATA" "$OUT"
for name in qwen llama smol; do
    case "$name" in
        qwen) weights="$MODEL" ;;
        llama) weights="$LLAMA" ;;
        smol) weights="$SMOL" ;;
    esac
    python transfer_measure.py "$weights" "$DATA" "$OUT/transfer/$name.json"
    python transfer_measure.py "$weights" "$DATA" "$OUT/transfer/$name-stress.json" --stress
done
python loop_report.py "$OUT"
