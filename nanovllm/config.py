import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PretrainedConfig
else:
    # Keep runtime annotations resolvable without importing transformers for CPU-only use.
    PretrainedConfig = Any


@dataclass
class Config:
    model: str | None  # None is reserved for CPU scheduling simulations.
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 40960
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: "PretrainedConfig | None" = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    chunked_prefill: bool = False
    adaptive_batching: bool = False
    dynamic_chunked_prefill: bool = False
    enable_metrics: bool = False

    def __post_init__(self):
        if self.max_num_batched_tokens < 1 or self.max_num_seqs < 1 or self.max_model_len < 2:
            raise ValueError("Token and sequence budgets must be positive and max_model_len >= 2")
        if self.kvcache_block_size <= 0 or self.kvcache_block_size % 256:
            raise ValueError("kvcache_block_size must be a positive multiple of 256")
        if not 1 <= self.tensor_parallel_size <= 8:
            raise ValueError("tensor_parallel_size must be in [1, 8]")
        if self.dynamic_chunked_prefill:
            self.chunked_prefill = True
        if self.model is None:
            if self.tensor_parallel_size != 1 or self.num_kvcache_blocks < 1:
                raise ValueError("Simulation requires TP=1 and a positive number of KV blocks")
            return

        from transformers import AutoConfig

        if not os.path.isdir(self.model):
            raise ValueError(f"Model directory does not exist: {self.model}")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
