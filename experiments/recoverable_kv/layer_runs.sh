#!/usr/bin/env bash
# Run from experiments/recoverable_kv with four local model directories.
set -euo pipefail
: "${MODEL:?}" "${LARGE:?}" "${LLAMA:?}" "${SMOL:?}" "${DATA:?}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}" DATA
out="${OUT:-../../artifacts/layer-replay}"
for stage in dense search; do
  for name in qwen large llama smol; do
    case "$name" in
      qwen) weights=$MODEL ;;
      large) weights=$LARGE ;;
      llama) weights=$LLAMA ;;
      smol) weights=$SMOL ;;
    esac
    python layer_native.py "$weights" "$out/$name" "$stage"
  done
done
python layer_report.py "$out"
