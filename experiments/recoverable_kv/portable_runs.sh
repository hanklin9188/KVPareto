#!/usr/bin/env bash
# Run in experiments/recoverable_kv. Keep raw teachers outside the repository.
set -euo pipefail
: "${MODEL:?}" "${LLAMA:?}" "${SMOL:?}" "${DATA:?}" "${LONG_DIR:?}"
export MODEL LLAMA SMOL DATA LONG_DIR
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
export OUT="${OUT:-../../artifacts/portable-replay}"
mkdir -p "$OUT"
for mode in dense k8v4 k8v8 k4v4 k4v8; do
    for name in llama smol qwen; do
        case "$name" in
            llama) w="$LLAMA" ;;
            smol) w="$SMOL" ;;
            qwen) w="$MODEL" ;;
        esac
        mkdir -p "$OUT/$name/validation"
        python serve_bench.py "$w" "$DATA" "$OUT/$name/validation" "$mode" --quality --native-split validation
    done
done
python portable_reference.py
python test_full.py | tee "$OUT/ring_tests.txt"
python portable_search.py
for name in llama smol qwen; do
    case "$name" in
        llama) w="$LLAMA" ;;
        smol) w="$SMOL" ;;
        qwen) w="$MODEL" ;;
    esac
    winner=$(python -c 'import sys,json; print(json.load(open(sys.argv[1]))["stress"]["winner"] or "")' "$OUT/$name/locked.json")
    if [[ -n "$winner" ]]; then
        for mode in dense "$winner"; do
            python portable_lookup.py "$w" "$OUT/$name/test" "$mode"
        done
    fi
done
python portable_report.py "$OUT"
