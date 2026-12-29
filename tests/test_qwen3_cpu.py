"""Compare paged Qwen3 logits with a full forward pass on each prompt history.

The two-layer model has deterministic synthetic weights. CPU references replace
the fused kernels, and argmax makes subsequent decode inputs reproducible.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest


class Qwen3CPUTests(unittest.TestCase):
    def test_paged_logits_match_full_recomputation(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("CPU PyTorch required for the Qwen3 reference test")
        # Isolate import-time decorators, kernel replacements and process-group stubs.
        script = Path(__file__).resolve()
        env = dict(os.environ, PYTHONPATH=str(script.parents[1]), PYTHONOPTIMIZE="0",
                   CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none", HF_HUB_OFFLINE="1")
        result = subprocess.run([sys.executable, "-B", str(script), "--cpu-worker"], env=env,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        cases = json.loads(result.stdout)
        self.assertEqual(len(cases), 9)
        self.assertEqual(sum(row["samples"] for row in cases.values()), 96)
        self.assertEqual(cases["same"]["shared"], 1024)
        self.assertEqual(cases["chain"]["shared"], 768)
        self.assertEqual(cases["partial"]["unsampled"], 2)
        self.assertEqual(cases["pressure"]["work"], 770)
        self.assertEqual(cases["restored_copy"]["work"], 768 + 256 + 1 + 1)


def _store_kv(key, value, k_cache, v_cache, slots):
    assert slots.unique().numel() == len(key) == len(slots), "duplicate or missing KV write"
    assert slots.min() >= 0
    k_cache.flatten(0, 1)[slots.long()] = key
    v_cache.flatten(0, 1)[slots.long()] = value


def _attention(q, k, v, *, cu_seqlens_q, cu_seqlens_k, softmax_scale, causal, block_table, **kwargs):
    import torch

    assert causal
    parts = []
    for i in range(len(cu_seqlens_q) - 1):
        start, end = cu_seqlens_q[i:i+2].tolist()
        left, right = cu_seqlens_k[i:i+2].tolist()
        length = right - left
        if block_table is None:
            keys, values = k[left:right], v[left:right]
        else:
            size = k.size(1)
            pages = block_table[i, :(length + size - 1) // size].long()
            assert pages.min() >= 0, "read a padding block"
            keys, values = (cache[pages].flatten(0, 1)[:length] for cache in (k, v))
            assert torch.isfinite(keys).all() and torch.isfinite(values).all(), "read unwritten KV"

        repeats = q.size(1) // keys.size(1)
        keys = keys.repeat_interleave(repeats, dim=1).transpose(0, 1)
        values = values.repeat_interleave(repeats, dim=1).transpose(0, 1)
        scores = q[start:end].transpose(0, 1) @ keys.transpose(1, 2) * softmax_scale
        # Queries cover the suffix of the full context, including in mixed batches.
        queries = end - start
        future = torch.ones(queries, length, dtype=torch.bool).triu(1 + length - queries)
        weights = scores.masked_fill(future, -float("inf")).softmax(-1)
        parts.append((weights @ values).transpose(0, 1))
    return torch.cat(parts)


def _dense_logits(model, seq):
    import torch
    from nanovllm.utils.context import reset_context, set_context

    offsets = torch.tensor([0, len(seq)])
    set_context(offsets, offsets, len(seq), len(seq))
    try:
        hidden = model(torch.tensor(seq.token_ids), torch.arange(len(seq)))
        return torch.nn.functional.linear(hidden[-1], model.lm_head.weight)
    finally:
        reset_context()


def _run_case(runner, reference, requests, budget, blocks, *, chunked=True, adaptive=False, dynamic=False):
    import torch
    from nanovllm.config import Config
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.layers.attention import Attention
    from nanovllm.sampling_params import SamplingParams

    scheduler = Scheduler(Config(None, max_num_batched_tokens=budget, num_kvcache_blocks=blocks,
                                 max_num_seqs=8, max_model_len=1024, chunked_prefill=chunked,
                                 adaptive_batching=adaptive, dynamic_chunked_prefill=dynamic))
    for layer in runner.model.modules():
        if isinstance(layer, Attention):
            shape = (blocks, runner.block_size, layer.num_kv_heads, layer.head_dim)
            layer.k_cache = torch.full(shape, float("nan"))
            layer.v_cache = torch.full(shape, float("nan"))
    for prompt, outputs in requests:
        scheduler.add(Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True)))

    captured = []

    def sample(logits, temperatures):
        captured.append(logits)
        return logits.argmax(-1)

    runner.sampler = sample
    samples = unsampled = work = 0
    for step in range(100):
        if scheduler.is_finished():
            break
        seqs = scheduler.schedule()
        work += sum(seq.num_new_tokens for seq in seqs)
        captured.clear()
        tokens, indices = runner.call("run", seqs)
        assert indices == [i for i, seq in enumerate(seqs) if seq.num_context_tokens == len(seq)]
        assert len(captured) == int(bool(indices)), "unexpected sampling during partial prefill"
        for row, i in enumerate(indices):
            expected = _dense_logits(reference, seqs[i])
            torch.testing.assert_close(captured[0][row], expected, atol=1e-5, rtol=1e-5,
                                       msg=lambda msg: f"step {step}, row {i}: {msg}")
            assert tokens[row] == expected.argmax().item()
        samples += len(indices)
        unsampled += not indices
        scheduler.postprocess(seqs, tokens, indices)
    assert scheduler.is_finished() and not scheduler.block_manager.used_block_ids
    assert samples == sum(count for _, count in requests)
    return dict(samples=samples, unsampled=unsampled, work=work, shared=scheduler.cache_stats["intra_batch_tokens"])


def _cpu_worker():
    import torch

    torch.set_num_threads(1)
    torch.compile = lambda fn: fn
    torch.distributed.get_rank = lambda: 0
    torch.distributed.get_world_size = lambda: 1
    sys.modules["transformers"] = SimpleNamespace(Qwen3Config=SimpleNamespace)
    sys.modules["triton.language"] = SimpleNamespace(constexpr=int)
    sys.modules["triton"] = SimpleNamespace(jit=lambda fn: fn, language=sys.modules["triton.language"])
    sys.modules["flash_attn"] = SimpleNamespace(flash_attn_varlen_func=_attention, flash_attn_with_kvcache=None)
    from nanovllm.engine import model_runner
    from nanovllm.layers import attention
    from nanovllm.models.qwen3 import Qwen3ForCausalLM

    attention.store_kvcache = _store_kv
    model_runner._to_cuda = lambda data, dtype=torch.int32: torch.tensor(data, dtype=dtype, device="cpu")
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    runner.connection = []
    runner.rank = 0
    runner.enforce_eager = True
    runner.block_size = 256
    config = SimpleNamespace(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             max_position_embeddings=1024, vocab_size=1024, attention_bias=False,
                             hidden_act="silu", rms_norm_eps=1e-6, tie_word_embeddings=False)
    runner.model = Qwen3ForCausalLM(config).eval()
    generator = torch.Generator(device="cpu").manual_seed(552)
    with torch.no_grad():
        for param in runner.model.parameters():
            if param.ndim > 1:
                param.normal_(0, 0.08, generator=generator)
    reference = copy.deepcopy(runner.model)  # Never attach a cache to this copy.

    prefix = list(range(512))
    # Decode overwrites the second prompt's copy of the middle block.
    # The last request must reuse the original three blocks and compute one token.
    restored = [(list(range(768)), 2), (prefix, 1), (list(range(769)), 1)]
    common = [(prefix + [600 + i], 3) for i in range(3)]
    chain = [(prefix[:256] + [690], 2), (prefix + [691], 2), (prefix + [692], 2)]
    mixed = common + [(prefix[:n], 3) for n in (255, 256, 257)]
    with torch.inference_mode():
        cases = {
            "same": _run_case(runner, reference, common, 2048, 5, chunked=False),
            "chain": _run_case(runner, reference, chain, 515, 5),
            "partial": _run_case(runner, reference, [(prefix[:300], 2)], 128, 2),
            "pressure": _run_case(runner, reference, [([2] * 256, 2), ([3] * 513, 1)], 1024, 3),
            "restored_copy": _run_case(runner, reference, restored, 1024, 4, chunked=False),
        }
        for adaptive in (False, True):
            for dynamic in (False, True):
                cases[f"adaptive={adaptive},dynamic={dynamic}"] = _run_case(
                    runner, reference, mixed, 300, 6, adaptive=adaptive, dynamic=dynamic)
    print(json.dumps(cases))


if __name__ == "__main__":
    if sys.argv[1:] == ["--cpu-worker"]:
        _cpu_worker()
    else:
        unittest.main()
