"""Allocate dense layers and streaming, full-width KV layers for supported grouped-query models."""

import json
from pathlib import Path

import torch

from .packing import PAGE
from .stream import StreamWindow


def read_plan(folder, layers=28):
    spec = json.loads((Path(folder) / "allocation.json").read_text())
    result = list(
        zip(
            spec["plan"],
            spec["key_bits"],
            spec["value_bits"],
            spec.get("delay_pages", [0] * layers),
            strict=True,
        )
    )
    if len(result) != layers:
        raise ValueError(f"Expected {layers} layers")
    for row in result:
        opt, k, v, delay = row
        if (
            any(type(x) != int for x in row)
            or opt not in (0, 7)
            or k not in (4, 8, 16)
            or v not in (4, 8, 16)
            or delay < 0
        ):
            raise ValueError("Expected dense (0) or full-width (7) KV layers")
        if not opt and (k, v, delay) != (16, 16, 0):
            raise ValueError("Dense layers require BF16 and no rolling window")
    return result


def allocate(runner):
    cfg = runner.config
    plan = read_plan(cfg.metric_cache, cfg.hf_config.num_hidden_layers)
    if any(delay + 2 >= cfg.max_model_len // PAGE for _, _, _, delay in plan):
        raise ValueError("Leave at least one page for packed history")
    cfg.num_kvcache_blocks = cfg.max_num_seqs * (cfg.max_model_len // PAGE)
    runner.metric_slots = torch.arange(
        cfg.max_num_seqs, device="cuda", dtype=torch.long
    )
    layers = [m for m in runner.model.modules() if hasattr(m, "k_cache")]
    for m, (opt, kb, vb, delay) in zip(layers, plan, strict=True):
        if opt:
            m.window = StreamWindow(cfg, runner.metric_slots, kb, vb, delay)
        else:
            m.k_cache, m.v_cache = torch.empty(
                2,
                cfg.num_kvcache_blocks,
                PAGE,
                cfg.hf_config.num_key_value_heads,
                cfg.hf_config.head_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
