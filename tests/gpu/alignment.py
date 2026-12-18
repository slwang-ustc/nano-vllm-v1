"""Scoped arithmetic controls for an isolated, single-rank eager test worker."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def arithmetic_mode(mode: str):
    """Keep the real model, weights, attention and cache while varying rounding and GEMM shapes."""
    if mode == "native":
        yield
        return
    if mode != "aligned":
        raise ValueError(f"Unknown arithmetic mode: {mode}")

    import torch
    import torch.nn.functional as F
    from nanovllm.layers.activation import SiluAndMul
    from nanovllm.layers.layernorm import RMSNorm
    from nanovllm.layers.linear import MergedColumnParallelLinear, QKVParallelLinear

    def norm(layer, x, residual=None):
        # A separate eager add rounds the sum to the input dtype before RMS.
        state = x if residual is None else residual + x
        values = state.float()
        inv = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + layer.eps)
        output = layer.weight * (values * inv).to(state.dtype)
        return output if residual is None else (output, state)

    def silu_and_mul(layer, x):
        gate, up = x.chunk(2, dim=-1)
        # Keep the intermediate SiLU rounding outside a compiled fusion.
        return F.silu(gate) * up

    def split_projection(layer, x):
        if layer.tp_size != 1:
            raise ValueError("Aligned projections require TP=1")
        if isinstance(layer, QKVParallelLinear):
            kv = layer.num_kv_heads * layer.head_size
            sizes = (layer.num_heads * layer.head_size, kv, kv)
        else:
            sizes = layer.output_sizes
        weights = layer.weight.split(sizes, dim=0)
        biases = layer.bias.split(sizes) if layer.bias is not None else [None] * len(sizes)
        return torch.cat([F.linear(x, w, b) for w, b in zip(weights, biases, strict=True)], dim=-1)

    # The worker is a separate process. Restore inherited methods as well as
    # local ones, including when initialization or comparison fails.
    with ExitStack() as stack:
        for cls, forward in ((RMSNorm, norm), (SiluAndMul, silu_and_mul),
                             (QKVParallelLinear, split_projection), (MergedColumnParallelLinear, split_projection)):
            stack.enter_context(patch.object(cls, "forward", forward))
        yield
