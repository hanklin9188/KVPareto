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
    exact_batch_cache: bool = False
    metric_cache: str | None = None
    metric_stream: bool = False
    kv_policy: str | None = None
    kv_schedule: str = "offline"
    kv_early_exit: bool = True

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        h = self.hf_config
        if self.kv_schedule not in ("offline", "interactive"):
            raise ValueError("Use offline or interactive")
        if self.kv_schedule == "interactive":
            if (self.metric_cache or self.enforce_eager or h.num_hidden_layers != 28
                    or (h.model_type, h.hidden_size) not in {("qwen3", 1024), ("llama", 3072)}):
                raise ValueError("Interactive scheduling requires Qwen3-0.6B or Llama-3.2-3B CUDA Graph")
            self.exact_batch_cache = True
        if self.kv_policy == "k8v8":
            if self.metric_cache or h.model_type != "llama" or h.hidden_size != 3072 or h.num_hidden_layers != 28:
                raise ValueError("Built-in K8/V8 requires Llama-3.2-3B")
            self.metric_cache = "builtin:k8v8"
            self.metric_stream = True
        elif self.kv_policy is not None:
            if self.kv_policy != "qc7" or self.metric_cache:
                raise ValueError("Use kv_policy='qc7' without a custom metric_cache")
            if ((h.model_type, h.hidden_size, h.num_hidden_layers) not in
                    {("qwen3", 1024, 28), ("llama", 3072, 28)}
                    or not 1536 <= self.max_model_len <= 8192):
                raise ValueError("QC7 requires Qwen3-0.6B or Llama-3.2-3B and context capacity 1536..8192")
            self.metric_cache = "builtin:qc7"
            self.metric_stream = True
        if h.model_type == "llama":
            rope = getattr(h, "rope_scaling", None) or {}
            if (rope.get("rope_type", "default") not in ("default", "llama3")
                    or h.attention_bias or h.mlp_bias or getattr(h, "rope_interleaved", False)):
                raise ValueError("Unsupported Llama attention or rotary embedding")
        if bool(self.metric_cache) != self.metric_stream or (self.metric_stream and self.enforce_eager):
            raise ValueError("Use metric_cache with metric_stream=True and CUDA Graph replay")
        if self.metric_cache or self.kv_schedule == "interactive":
            import torch
            h = self.hf_config
            shape = (h.model_type, h.num_hidden_layers, h.num_attention_heads,
                     h.num_key_value_heads, h.head_dim)
            if h.dtype != torch.bfloat16 or shape not in {
                    ("qwen3", 28, 16, 8, 128), ("llama", 16, 32, 8, 64),
                    ("llama", 32, 15, 5, 64), ("llama", 28, 24, 8, 128)}:
                raise ValueError(f"Unsupported packed BF16 geometry {shape}")
            if (self.tensor_parallel_size != 1 or self.kvcache_block_size != 256
                    or not 1 <= self.max_num_seqs <= 512 or self.max_model_len < 768
                    or self.max_model_len % 256 or self.max_num_batched_tokens < self.max_model_len):
                raise ValueError("Use TP=1, 256-token blocks, aligned context >=768 and one full prefill batch")
