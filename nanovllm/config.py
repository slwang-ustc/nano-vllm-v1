import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PretrainedConfig
else:
    # Keep runtime annotations resolvable without importing transformers for CPU-only use.
    PretrainedConfig = Any


def validate_scheduler_limits(max_num_batched_tokens: int, max_num_seqs: int,
                              max_model_len: int, chunked_prefill: bool) -> None:
    """Check resolved limits, including when an idle engine changes policies."""
    if max_num_batched_tokens < 1 or max_num_seqs < 1 or max_model_len < 2:
        raise ValueError("Token and sequence budgets must be positive and max_model_len >= 2")
    if max_num_batched_tokens < max_num_seqs:
        raise ValueError(f"max_num_batched_tokens ({max_num_batched_tokens}) must be >= max_num_seqs ({max_num_seqs})")
    if not chunked_prefill and max_num_batched_tokens < max_model_len:
        raise ValueError(f"max_num_batched_tokens ({max_num_batched_tokens}) must be >= max_model_len "
                         f"({max_model_len}) when chunked_prefill is disabled")


@dataclass
class Config:
    model: str | None  # None is reserved for CPU scheduling simulations.
    max_num_batched_tokens: int | None = None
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
        if self.kvcache_block_size <= 0 or self.kvcache_block_size % 256:
            raise ValueError("kvcache_block_size must be a positive multiple of 256")
        if not 1 <= self.tensor_parallel_size <= 8:
            raise ValueError("tensor_parallel_size must be in [1, 8]")
        if self.dynamic_chunked_prefill:
            self.chunked_prefill = True
        if self.model is None:
            if self.tensor_parallel_size != 1 or self.num_kvcache_blocks < 1:
                raise ValueError("Simulation requires TP=1 and a positive number of KV blocks")
        else:
            from transformers import AutoConfig

            if not os.path.isdir(self.model):
                raise ValueError(f"Model directory does not exist: {self.model}")
            self.hf_config = AutoConfig.from_pretrained(self.model)
            self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

        if self.max_num_batched_tokens is None:
            self.max_num_batched_tokens = max(16384, self.max_num_seqs,
                                              0 if self.chunked_prefill else self.max_model_len)
        validate_scheduler_limits(self.max_num_batched_tokens, self.max_num_seqs,
                                  self.max_model_len, self.chunked_prefill)
