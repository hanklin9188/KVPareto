#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${LARGE:?Llama 3.2-3B snapshot}"
export LARGE OUT="${OUT:-../../artifacts/llama_profile}" GPU="${GPU:-python}"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
mkdir -p "$OUT"
if [[ ! -f "$OUT/llama.ids" ]]; then
    : "${DATA:?WikiText-2 Arrow directory}"
    export DATA
    "$GPU" scale_trace.py --tokens-only
fi
if [[ ${1:-} == compute ]]; then
    arm="${2:-qc7}"
    filter="${FILTER:-_attention|_mma_base|flash_fwd_splitkv_kernel}"
    # Step 40 has four active sequences in the fixed QC7 replay.
    timeout -k 5 "${NCU_TIMEOUT:-180}" ncu --profile-from-start off --graph-profiling node \
        --nvtx --nvtx-include 'llama_step_40/' --kernel-name "regex:$filter" --launch-count 4 \
        --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum \
        -o "$OUT/compute_$arm" "$GPU" llama_profile.py "$arm"
    exit
fi
for arm in qc7 exit dense; do
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o "$OUT/$arm" "$GPU" llama_profile.py "$arm"
done
"$GPU" llama_trace.py "$OUT"
