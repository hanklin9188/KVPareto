#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_V1=1 VLLM_USE_FLASHINFER_SAMPLER=0
export GPU="${GPU:-python}" OUT="${OUT:-../../artifacts/flagship}"
phase="$1"
shift
for arm in "$@"; do
    case "$arm" in
        vllm|fp8) py="$VL";;
        sglang) py="$SG";;
        trt) py="$TRT";;
        *) py="$GPU";;
    esac
    if [[ $phase == quality ]]; then
        target="$OUT/quality_$arm"
        if [[ -s "$target.json" ]]; then continue; fi
        echo "quality $arm $(date -Iseconds)"
        timeout -k 10 240 "$py" flagship_quality.py "$arm" >"$target.log" 2>&1 || tail -c 640 "$target.log"
    elif [[ $phase == profile ]]; then
        extra=()
        if [[ "$arm" == sglang ]]; then extra=(--cuda-flush-interval=1000); fi
        for b in ${BATCHES:-4 1 8 12}; do
            target="$OUT/capture_${arm}_$b"
            if [[ ! -s "$OUT/${arm}_$b.ok" || -s "$target.ok" ]]; then continue; fi
            echo "profile $arm $b $(date -Iseconds)"
            if timeout -k 10 300 nsys profile "${extra[@]}" --sample=none --cpuctxsw=none --trace=cuda,nvtx \
                --cuda-graph-trace=node --export=sqlite -o "$target" "$py" flagship_trace.py "$arm" "$b" >"$target.log" 2>&1 \
                && "$GPU" flagship_trace.py "$target.sqlite" >>"$target.log" 2>&1; then
                echo ok >"$target.ok"
            else
                tail -c 640 "$target.log"
            fi
        done
    else
        echo "Expected quality or profile" >&2
        exit 1
    fi
done
