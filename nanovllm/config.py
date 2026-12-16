import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    metric_cache: str | None = None
    metric_mma: bool = False
    metric_stream: bool = False
    metric_bits: int = 16

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.metric_bits not in (4, 8, 16) or (self.metric_bits != 16 and not self.metric_stream):
            raise ValueError("Use metric_stream for INT4 or INT8 codes")
        if self.metric_stream and (not self.metric_cache or self.enforce_eager):
            raise ValueError("Streaming needs a metric checkpoint and graph replay")
        if self.metric_mma and not self.metric_cache:
            raise ValueError("metric_mma requires metric_cache")
        if self.metric_cache:
            import torch
            h = self.hf_config
            if (h.model_type, h.num_hidden_layers, h.num_attention_heads, h.num_key_value_heads,
                    h.head_dim, h.dtype) != ("qwen3", 28, 16, 8, 128, torch.bfloat16):
                raise ValueError("Metric cache requires Qwen3-0.6B BF16")
            prefill_rows = 1 if self.metric_stream else self.max_num_seqs
            if (self.tensor_parallel_size != 1 or self.kvcache_block_size != 256
                    or not 1 <= self.max_num_seqs <= 512 or self.max_model_len < 768
                    or self.max_model_len % 256 or self.max_num_batched_tokens < self.max_model_len * prefill_rows):
                raise ValueError("Use TP=1, 256-token blocks, aligned context >=768 and one full prefill batch")
