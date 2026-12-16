#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_V1=1 VLLM_USE_FLASHINFER_SAMPLER=0
export GPU="${GPU:-python}" OUT="${OUT:-../../artifacts/flagship}"
mkdir -p "$OUT"
if [[ ! -f "$OUT/llama.ids" ]]; then TRACE_TOKENS=98304 "$GPU" scale_trace.py --tokens-only; fi
for arm in "$@"; do
    case "$arm" in
        vllm|fp8) py="$VL";;
        sglang) py="$SG";;
        trt) py="$TRT";;
        *) py="$GPU";;
    esac
    for b in ${BATCHES:-1 4 8 12}; do
        dest="$OUT/${arm}_$b"
        if [[ -s "$dest.ok" ]]; then continue; fi
        echo "$arm $b $(date -Iseconds)"
        if timeout -k 15 550 "$py" flagship.py "$arm" "$b" >"$dest.log" 2>&1; then echo ok >"$dest.ok"; else tail -c 520 "$dest.log"; fi
    done
done
