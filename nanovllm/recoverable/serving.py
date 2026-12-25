"""Allocate dense layers and streaming, full-width KV layers for supported grouped-query models."""

import hashlib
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
    if runner.config.kv_policy == "qc7":
        return allocate_qc7(runner)
    cfg = runner.config
    plan = (
        [(7, 8, 8, 0)] * 28
        if cfg.kv_policy == "k8v8"
        else read_plan(cfg.metric_cache, cfg.hf_config.num_hidden_layers)
    )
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
            if cfg.kv_policy == "k8v8":
                m.window.reader.direct = m.window.reader.linear = True
                m.window.skip_empty = cfg.kv_early_exit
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


def allocate_qc7(runner):
    """Load the model-specific layout before graph capture."""
    from .grouped import FusedWindow

    cfg = runner.config
    cfg.num_kvcache_blocks = cfg.max_num_seqs * (cfg.max_model_len // PAGE)
    slots = runner.metric_slots = torch.arange(cfg.max_num_seqs, device="cuda")
    group = cfg.hf_config.num_attention_heads // 8
    if cfg.hf_config.model_type == "llama":
        manifest = json.loads(Path(__file__).with_name("llama_qc7.json").read_text())
        spec = {int(i): v for i, v in manifest["layers"].items()}
        raw = Path(__file__).with_name("llama_qc7.bf16").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest() != manifest["sha256"]
            or not spec
            or not set(spec) <= set(range(28))
        ):
            raise ValueError("Invalid Llama QC7 asset")
    else:
        spec = {0: (192, 8, 8, 0), 5: (128, 8, 4, 3), 27: (192, 8, 8, 0)}
        raw = Path(__file__).with_name("qc7.bf16").read_bytes()
    sketch = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(
        len(spec), 8, 128, 16
    )
    sketches = dict(zip(sorted(spec), sketch, strict=True))
    override = getattr(runner.model, "research_kv_layout", None)
    if override is not None:
        spec = {i: tuple(override) for i in spec}
    layers = [m for m in runner.model.modules() if hasattr(m, "k_cache")]
    if len(layers) != 28:
        raise ValueError("QC7 expects 28 attention layers")
    for i, layer in enumerate(layers):
        if i in spec:
            w = FusedWindow(slots, spec[i], {"query_hash": sketches[i]}, group=group)
            w.rolling = True
        else:
            w = StreamWindow(cfg, slots, 8, 8)
            w.reader.direct = True
            w.reader.linear = True
        w.skip_empty = cfg.kv_early_exit
        layer.window = w
