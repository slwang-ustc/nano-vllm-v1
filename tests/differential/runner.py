"""Compare runner inputs for identical scheduled batches on CPU, including IPC."""
import ast
from collections import Counter
import pickle
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nanovllm.engine import model_runner
from nanovllm.engine.ipc import StepBatch
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context, set_context

from .reference import BASE, source
from .scheduler import check_legacy_limits


def _cpu(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype, device="cpu")


def _original_runner():
    # Use only the two input-building methods. No distributed setup, device
    # initialization, Triton, model weights or historical package imports.
    tree = ast.parse(source("nanovllm.engine.model_runner"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelRunner")
    methods = {"prepare_model_input", "prepare_block_tables"}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert len(cls.body) == len(methods)

    def tensor(values, *, dtype, pin_memory):
        return SimpleNamespace(cuda=lambda non_blocking: _cpu(values, dtype))

    cpu_torch = SimpleNamespace(tensor=tensor, int32=torch.int32, int64=torch.int64)
    scope = dict(torch=cpu_torch, Sequence=Sequence, set_context=set_context)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), f"{BASE[:7]}:ModelRunner", "exec"), scope)
    return scope["ModelRunner"]()


def _workload(rng, size):
    config = SimpleNamespace(
        kvcache_block_size=size, max_model_len=size * 12, num_kvcache_blocks=rng.randint(8, 20),
        max_num_batched_tokens=rng.randint(size // 3, size * 6), max_num_seqs=rng.randint(1, 10),
        adaptive_batching=rng.choice((False, True)), chunked_prefill=True,
        dynamic_chunked_prefill=rng.choice((False, True)), eos=-1,
    )
    rejected = check_legacy_limits(config)
    config.max_num_seqs = min(config.max_num_seqs, config.max_num_batched_tokens)
    engine = Scheduler(config)
    prefix = [rng.randint(1, 100_000) for _ in range(7 * size)]
    for _ in range(rng.randint(3, 15)):
        length = rng.randint(1, 7 * size)
        shared = min(length, size * rng.choice((1, 2, 3, 4, 0)))
        tokens = prefix[:shared] + [rng.randint(1, 100_000) for _ in range(length - shared)]
        engine.add(Sequence(tokens, SamplingParams(ignore_eos=True, max_tokens=rng.randint(1, min(size, 14)))))
    return engine, rejected


def _compare(rng, old, runner, head, stats):
    size = rng.choice((4, 8, 32, 256, 512))
    engine, rejected = _workload(rng, size)
    stats["rejected_config"] += int(rejected)
    old.block_size = runner.block_size = size
    slots = {}
    for _ in range(10_000):
        if engine.is_finished():
            stats["preemptions"] += engine.preemptions
            stats["intra_tokens"] += engine.cache_stats["intra_batch_tokens"]
            stats["inter_tokens"] += engine.cache_stats["inter_batch_tokens"]
            return
        seqs = engine.schedule()
        batch = pickle.loads(pickle.dumps(StepBatch.from_sequences(seqs)))
        expected = old.prepare_model_input(seqs)
        context = get_context()
        inputs, positions = runner.prepare_model_input(batch)
        current = get_context()
        torch.testing.assert_close((inputs, positions), expected)
        torch.testing.assert_close(vars(current), vars(context))

        tokens = inputs.tolist()
        offsets = current.slot_mapping.tolist()
        assert len(tokens) == len(offsets) == len(set(offsets)), "duplicate or missing KV slot"
        slots.update(zip(offsets, tokens))
        for seq, row in zip(seqs, batch.rows, strict=True):
            history = [slots[row.block_table[i // size] * size + i % size] for i in range(seq.num_context_tokens)]
            assert history == seq.token_ids[:seq.num_context_tokens], "wrong history after IPC"

        # A one-dimensional identity head makes selected hidden rows observable.
        chosen = head(inputs.float().view(-1, 1)).flatten().int().tolist()
        assert chosen == [seq.last_token for seq in seqs if seq.num_context_tokens == len(seq)]
        stats.update(steps=1, rows=len(seqs), tokens=len(tokens), decode_only=int(batch.decode_only),
                     no_sample=int(not chosen), mixed=int(0 < len(chosen) < len(seqs)))
        engine.postprocess(seqs, [rng.randint(1, 100_000) for _ in chosen], batch.sample_indices)
    raise AssertionError("Runner comparison did not finish in 10,000 steps")


@torch.inference_mode()
def run_runner_checks(count):
    # Preserve the audit's single random stream, including its synthetic samples.
    rng = Random(15321)
    old = _original_runner()
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    stats = Counter()
    with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.get_world_size", return_value=1):
        head = ParallelLMHead(1, 1)
        head.weight.fill_(1.0)
    with patch.object(model_runner, "_to_cuda", _cpu):
        for i in range(count):
            try:
                _compare(rng, old, runner, head, stats)
            except Exception as error:
                raise AssertionError(f"Runner workload {i + 1} failed (stream seed 15321): {error}") from error
            finally:
                reset_context()
    return dict(stats)
