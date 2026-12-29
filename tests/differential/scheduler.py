"""Compare admissions, block tables, selected rows and preemption order step by step."""
from collections import Counter
from contextlib import redirect_stdout
from itertools import product
from random import Random
from types import SimpleNamespace
from typing import NamedTuple

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from .reference import RestoringIndex, load_reference


class Request(NamedTuple):
    arrival: int
    length: int
    outputs: int
    token: int


def _config(blocks, limit, budget, chunked=False):
    return SimpleNamespace(kvcache_block_size=256, num_kvcache_blocks=blocks,
                           max_num_seqs=limit, max_num_batched_tokens=budget,
                           max_model_len=4096, eos=-1, chunked_prefill=chunked,
                           adaptive_batching=False, dynamic_chunked_prefill=False)


def static(seed):
    # Draw order and repeated values preserve the workloads from the original audit.
    rng = Random(seed)
    budgets = (128, 255, 256, 257, 384, 512, 768, 1024, 2048)
    lengths = (1, 2, 3, 10, 127, 254, 255, 256, 257, 299, 300, 383, 511, 512, 513, 768, 900, 1024, 1025)
    cfg = _config(rng.randint(1, 16), rng.randint(1, 8), rng.choice(budgets), rng.choice((True, False)))
    requests = [Request(0, rng.choice(lengths), rng.choice((1, 2, 3, 8)), rng.choice((1, 1, 1, 2, 3)))
                for _ in range(rng.randint(1, 8))]
    return cfg, requests


def staggered(seed):
    rng = Random(8_700_000 + seed)
    blocks = rng.randint(3, 8)
    t = rng.choice((255, 256, 257, 258, 382, 510, 511, 512, 513))
    cfg = _config(blocks, rng.randint(2, 6), t)
    requests = []
    for _ in range(rng.randint(2, 9)):
        length = rng.choice((1, 2, 253, 254, 255, 256, 257, t-2, t-1, t, 512, t+1, t+2))
        outputs = rng.choice((1, 2, 3, 4, 5, 8))
        token = rng.choice((1, 1, 1, 1, 1, 2, 3))
        requests.append(Request(rng.randint(0, 6), length, outputs, token))
    return cfg, sorted(requests, key=lambda r: r.arrival)


# A preempted history may recover its prefix from a later decode.
REPLAY_CASES = tuple(product((255, 256, 257), range(250, 255), range(248, 253), range(251, 256), range(3, 8)))


def replay(seed):
    budget, a, b, c, d = REPLAY_CASES[seed]
    return _config(3, 3, budget), [Request(0, a, d, 2), Request(0, b, 9, 1), Request(0, c, 8, 1)]


CASES = {"static": static, "staggered": staggered, "replay": replay}


def check_legacy_limits(cfg):
    """Verify each obsolete fixture is rejected for the right reason before adapting it."""
    if cfg.max_num_batched_tokens < cfg.max_num_seqs:
        required = "max_num_seqs"
    elif not (cfg.chunked_prefill or cfg.dynamic_chunked_prefill) and cfg.max_num_batched_tokens < cfg.max_model_len:
        required = "max_model_len"
    else:
        return False
    try:
        Scheduler(cfg)
    except ValueError as error:
        assert "max_num_batched_tokens" in str(error) and required in str(error), str(error)
        return True
    raise AssertionError(f"Invalid configuration accepted: {cfg}")


class Step(NamedTuple):
    tick: int
    rows: list  # (request index, cached tokens, new tokens, physical block IDs)
    sample_indices: list[int]
    preempted: list[int]


class _PromptTooLong(ValueError):
    """The particular prompt rejected at admission exceeds the physical cache."""


def expected_completion(prompt, outputs, model_len, capacity):
    """Count samples with EOS disabled. The last sample needs no KV slot."""
    count = min(outputs, model_len - prompt, capacity - prompt + 1)
    if count == outputs:
        return count, "max_tokens"
    if count == model_len - prompt:
        return count, "max_model_len"
    return count, "kv_capacity"


def trace(classes, config, requests, *, echo, observed=None, restore_copies=False):
    scheduler, sequence, sampling = classes
    engine = scheduler(config)
    if restore_copies:
        engine.block_manager.hash_to_block_id = RestoringIndex(engine.block_manager)
    capacity = config.kvcache_block_size * config.num_kvcache_blocks
    indices = {} if observed is None else observed
    victims, steps = [], []
    # The pinned scheduler calls preempt() while current V1 calls _preempt().
    preempt_name = "_preempt" if hasattr(engine, "_preempt") else "preempt"
    preempt = getattr(engine, preempt_name)

    def record_victim(seq):
        victims.append(indices[seq])
        preempt(seq)

    setattr(engine, preempt_name, record_victim)
    for tick in range(200):
        for index, req in enumerate(requests):
            if req.arrival == tick:
                seq = sequence([req.token] * req.length, sampling(ignore_eos=True, max_tokens=req.outputs))
                indices[seq] = index
                try:
                    engine.add(seq)
                except ValueError as exc:
                    if req.length > capacity and "KV cache" in str(exc):
                        raise _PromptTooLong(str(exc)) from exc
                    raise
        if engine.is_finished():
            if len(indices) == len(requests):
                assert not engine.block_manager.used_block_ids, "KV blocks remain in use"
                for seq, i in indices.items():
                    req = requests[i]
                    expected = req.token if echo else 42
                    count = req.outputs
                    # The pinned reference must still emit all originally requested tokens.
                    if sequence is Sequence:
                        count, reason = expected_completion(req.length, req.outputs, config.max_model_len, capacity)
                        assert seq.finish_reason == reason, f"request {i}: expected {reason}, got {seq.finish_reason}"
                    assert seq.is_finished and seq.completion_token_ids == [expected] * count, (
                        f"request {i}: expected {count} copies of token {expected}, got {seq.completion_token_ids}"
                    )
                return steps
            continue
        batch = engine.schedule()
        rows = [(indices[q], q.num_cached_tokens, q.num_new_tokens, tuple(q.block_table)) for q in batch]
        selected = [i for i, q in enumerate(batch) if q.num_context_tokens == len(q)]
        steps.append(Step(tick, rows, selected, victims.copy()))
        victims.clear()
        outputs = [requests[rows[i][0]].token if echo else 42 for i in selected]
        engine.postprocess(batch, outputs, selected)
    raise RuntimeError("scheduler failed to finish in 200 steps")


def _reference_trace(reference, cfg, requests, echo):
    try:
        # The historical scheduler prints a line whenever a sequence reaches its context limit.
        with redirect_stdout(None):
            return trace(reference, cfg, requests, echo=echo)
    except AssertionError as exc:
        # Only the two known assertions in the pinned original are recoverable.
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        location = (tb.tb_frame.f_globals["__name__"], tb.tb_lineno)
        if location not in {("nanovllm.engine.block_manager", 178), ("nanovllm.engine.scheduler", 85)}:
            raise
        return None


def compare(reference, suite, seed, *, counts=None):
    cfg, requests = CASES[suite](seed)
    if check_legacy_limits(cfg):
        # Keep the original requests and use the same legal limits on both sides.
        # Every unchunked history must fit, including the last requested output.
        if counts is not None:
            counts["rejected_config"] += 1
        cfg = SimpleNamespace(**vars(cfg))
        cfg.max_num_batched_tokens = max(cfg.max_num_batched_tokens, cfg.max_num_seqs,
                                         max(r.length + r.outputs for r in requests))
        cfg.max_model_len = cfg.max_num_batched_tokens
    echo = suite != "static"
    expected = _reference_trace(reference, cfg, requests, echo)
    observed = {}
    try:
        actual = trace((Scheduler, Sequence, SamplingParams), cfg, requests, echo=echo, observed=observed)
    except _PromptTooLong:
        if expected is None:
            return "rejected_capacity"
        raise

    truncated = [i for seq, i in observed.items() if seq.finish_reason == "kv_capacity"]
    if expected is None:
        return "truncated_capacity" if truncated else "recovered"
    assert not truncated, f"previously completed requests truncated: {truncated}"
    result = "exact" if all(s.sample_indices for s in expected) else "exact_with_unsampled_steps"
    if suite == "static" and seed == 7944:
        # An unfinished duplicate in the old scheduler hid a complete KV block.
        # Correct this one row only. Every other field must still match.
        row = expected[3].rows[0]
        assert row[:3] == (1, 512, 258)
        expected[3].rows[0] = (1, 768, 2, row[3])
        result = "partial_block_fix"
    else:
        # Replay even if the current trace matched the unmodified reference:
        # silently losing the same copy as the old scheduler must also fail.
        with redirect_stdout(None):
            restored = trace(reference, cfg, requests, echo=echo, restore_copies=True)
        if restored != expected:
            expected = restored
            result = "restored_copy"
    for i, (old, new) in enumerate(zip(expected, actual)):
        assert old == new, f"step {i + 1} differs\nexpected {old}\nactual   {new}"
    assert len(expected) == len(actual), f"expected {len(expected)} steps, received {len(actual)}"
    return result


def run_comparisons(suite, seeds):
    reference = load_reference()
    counts = Counter()
    for seed in seeds:
        try:
            result = compare(reference, suite, seed, counts=counts)
            counts[result] += 1
        except Exception as error:
            raise AssertionError(f"Replay with --suite {suite} --seed {seed}\n{error}") from error
    return dict(counts)
