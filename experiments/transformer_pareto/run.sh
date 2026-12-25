#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/../recoverable_kv:$PWD/../..:${PYTHONPATH:-}"
export LARGE=${LARGE:-$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.2-3B/snapshots/13afe5124825b4f3751f836b40dafda64c1ed062}
export DATA=${DATA:-$HOME/.cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/4c6a41deac4b4d5d}
export OUT=${OUT:-$PWD/../../artifacts/transformer}
mkdir -p "$OUT"
exec "${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}" "$@"
