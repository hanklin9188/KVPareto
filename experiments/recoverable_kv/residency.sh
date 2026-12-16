#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export GPU="${GPU:-python}" OUT="${OUT:-../../artifacts/residency}"
mkdir -p "$OUT"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
if [[ ! -f "$OUT/llama.ids" ]]; then TRACE_TOKENS=98304 "$GPU" scale_trace.py --tokens-only; fi
for arm in "$@"; do
    case "$arm" in
        vllm|fp8) py="$VL";;
        sglang) py="$SG";;
        trt) py="$TRT";;
        *) py="$GPU";;
    esac
    for b in ${BATCHES:-1 4 8 12}; do
        dest="$(realpath "$OUT")/${arm}_$b"
        [[ -s "$dest/ok" ]] && continue
        mkdir -p "$dest"
        echo "$arm $b $(date -Iseconds)"
        if RESIDENCY_ARM="$arm" RESIDENCY_DIR="$dest" PYTHONPATH="$PWD/residency_hooks:$PYTHONPATH" timeout -k 10 400 "$py" residency.py "$arm" "$b" >"$dest/log" 2>&1; then
            echo ok >"$dest/ok"
        else
            tail -c 480 "$dest/log"
        fi
    done
done
