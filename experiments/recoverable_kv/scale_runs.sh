#!/usr/bin/env bash
# Independent Python environments keep the engines' native CUDA dependencies separate.
set -euo pipefail
cd "$(dirname "$0")"
: "${LARGE:?Llama-3.2-3B snapshot}" "${DATA:?WikiText arrow directory}"
export LARGE DATA
export OUT="${OUT:-../../artifacts/scale}"
export GPU="${GPU:-python}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$OUT"
if [[ -z ${TRACE:-} ]]; then
    export TRACE="$OUT/AzureLLMInferenceTrace_conv.csv"
    curl -fsSL https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv -o "$TRACE"
fi
export TRACE
if grep -qi microsoft /proc/version; then export VLLM_WSL2_ENABLE_PIN_MEMORY=1; fi
PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}" "$GPU" scale_trace.py
for engine in "${@:-all}"; do
    case "$engine" in
        all) arms=(dense layer packed exit vllm sglang trt);;
        *) arms=("$engine");;
    esac
    for arm in "${arms[@]}"; do
        case "$arm" in
            vllm) py="${VL:?vLLM interpreter}";;
            sglang) py="${SG:?SGLang interpreter}";;
            trt) py="${TRT:?TensorRT-LLM interpreter}";;
            dense|layer|packed|exit|qc7) py="$GPU";;
            *) echo "Unknown arm $arm" >&2; exit 1;;
        esac
        PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}" "$py" scale_run.py llama "$arm"
    done
done
"$GPU" scale_report.py "$OUT"
