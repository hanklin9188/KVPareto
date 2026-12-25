#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OUT="$(realpath -m "${PHASE2_RUN:-$PWD/artifacts/phase2-full}")"
export PY=${PY:-$HOME/miniconda3/envs/nanovllm/bin/python}
export VL=${VL:-$PWD/artifacts/phase2-env/vllm312/bin/python}
export SG=${SG:-$PWD/artifacts/phase2-env/sglang/bin/python}
export TRT=${TRT:-$PWD/artifacts/phase2-env/trt312/bin/python}
local_nsys="$PWD/artifacts/phase2-env/nsys/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64"
if [[ -x "$local_nsys/nsys" ]]; then export PATH="$local_nsys:$PATH"; fi
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_V1=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WSL2_ENABLE_PIN_MEMORY=1
export OMPI_MCA_btl_tcp_if_include=eth0 OMPI_MCA_oob_tcp_if_include=eth0
mkdir -p "$OUT/review" artifacts
exec 9>artifacts/.llama-suite.lock
flock -n 9 || { echo "GPU suite already running"; exit 1; }
echo "Report: $OUT/review/index.html"
bash experiments/transformer_pareto/run.sh -u -m phase2.run "$@" 2>&1 | tee -a "$OUT/review/run.log"
