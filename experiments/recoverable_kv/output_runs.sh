#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?use a fresh experiment directory}" "${DATA:?}" "${MODEL:?}" "${LLAMA:?}" "${SMOL:?}" "${LARGE:?}"
export DATA
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
for name in qwen llama smol large; do
    case "$name" in
        qwen) weights=$MODEL ;;
        llama) weights=$LLAMA ;;
        smol) weights=$SMOL ;;
        large) weights=$LARGE ;;
    esac
    dir="$OUT/$name"
    if [[ -e "$dir/test.json" && -e "$dir/losses.json" && -e "$dir/locked.json" ]]; then
        echo "Using completed trial $dir"
        continue
    fi
    if [[ -e "$dir/locked.json" ]]; then
        echo "Refusing to replace $dir/locked.json. Use a fresh OUT." >&2
        exit 1
    fi
    if [[ ! -e "$dir/test/block1/teacher_4096.pt" ]];then
        "${GPU:-python}" layer_native.py "$weights" "$dir" dense
    fi
    "${GPU:-python}" output_run.py "$weights" "$dir"
done
"${GPU:-python}" output_report.py "$OUT"
