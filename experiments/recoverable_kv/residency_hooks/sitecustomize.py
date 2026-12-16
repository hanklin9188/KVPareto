"""Opt-in probes for the stock single-GPU workers launched by residency.sh only."""

import os

if os.getenv("RESIDENCY_DIR") and os.getenv("RESIDENCY_ARM") in (
    "trt",
    "sglang",
    "vllm",
    "fp8",
):
    from kv_worker import install

    install()
