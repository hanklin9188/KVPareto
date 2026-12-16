#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?local Qwen3-0.6B}" "${DATA:?directory containing wikitext-test.arrow}" "${OUT:?fresh output directory}"
export MODEL DATA OUT
export GPU="${GPU:-python}"
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
mkdir -p "$OUT"
"$GPU" -m unittest test_live test_active.Addressing
"$GPU" live_bench.py
bash live_profile.sh
"$GPU" live_quality.py
"$GPU" live_interactive.py
"$GPU" live_matched.py bf16
"$GPU" live_matched.py qc7
"$GPU" live_pair.py
"$GPU" live_report.py "$OUT"
