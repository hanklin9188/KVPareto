#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OUT="${OUT:-$PWD/../../artifacts/transformer}"
mode=${1:-quick}
suite=${2:-core}
if [[ ! -s "$OUT/bank.pt" ]]; then
    bash run.sh study.py prepare
fi
for batch in ${BATCHES:-1}; do
    args=(--batch "$batch" --mode "$mode" --suite "$suite")
    bash run.sh study.py search "${args[@]}" --budget "${BUDGET:-16000}" --ttft "${TTFT:-10000}"
    bash run.sh study.py test "${args[@]}" --all-test
    bash run.sh evaluation/report.py "$OUT" "b$batch-$mode"
done
