"""Seeded CPU checks for scheduler progress, KV contents and block ownership."""
from collections import Counter, defaultdict
from random import Random
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from .scheduler import check_legacy_limits, expected_completion


def _workload(rng: Random, *, unbounded: bool):
    # Keep the draw order stable for replay. Tiny blocks stress boundaries in
    # the scheduler without imposing the GPU kernels' block-size constraints.
    size = rng.choice((1, 2, 3, 5, 7, 16, 256, 512))
    blocks = rng.randint(1, 14)
    capacity = blocks * size
    config = SimpleNamespace(
        kvcache_block_size=size, num_kvcache_blocks=blocks, eos=-1,
        max_num_seqs=rng.randint(1, 12), max_model_len=rng.randint(2, 2 * capacity + 2),
        max_num_batched_tokens=rng.randint(1, 3 * size + 3),
        chunked_prefill=rng.choice((True, False)),
        dynamic_chunked_prefill=rng.choice((True, False)),
        adaptive_batching=rng.choice((True, False)),
    )
    max_prompt = min(capacity, config.max_model_len - 1)
    if not (config.chunked_prefill or config.dynamic_chunked_prefill):
        max_prompt = min(max_prompt, config.max_num_batched_tokens)

    prefix = [rng.randint(1, 4) for _ in range(config.max_model_len)]
    arrivals = defaultdict(list)
    for _ in range(rng.randint(1, 16)):
        length = rng.randint(1, max_prompt)
        limit = 10 if unbounded else min(10, capacity - length + 1, config.max_model_len - length)
        outputs = rng.randint(1, limit)
        shared = rng.randint(0, length // size) * size if rng.getrandbits(1) else length
        prompt = prefix[:shared] + [rng.randint(1, 4) for _ in range(length - shared)]
        arrivals[rng.randint(0, 5)].append((prompt, outputs))
    # Draw the original arrivals first so that the workload stays reproducible.
    rejected = check_legacy_limits(config)
    if not (config.chunked_prefill or config.dynamic_chunked_prefill):
        config.max_num_batched_tokens = max(config.max_num_batched_tokens, config.max_model_len)
    config.max_num_seqs = min(config.max_num_seqs, config.max_num_batched_tokens)
    return Scheduler(config), arrivals, rejected


def _check_ownership(scheduler: Scheduler):
    bm = scheduler.block_manager
    refs = Counter(i for seq in scheduler.running for i in seq.block_table)
    assert set(refs) == bm.used_block_ids, "active block set differs from sequence tables"
    assert len(bm.free_block_ids) + len(refs) == len(bm.blocks), "duplicate or missing free block"
    assert set(bm.free_block_ids) == set(range(len(bm.blocks))) - refs.keys(), "incorrect free list"
    for i, block in enumerate(bm.blocks):
        assert block.ref_count == refs[i], f"block {i} has incorrect reference count"
    indexed = bm.hash_to_block_ids
    assert all(indexed.values()), "empty prefix index entry"
    for key, ids in indexed.items():
        for i in ids:
            assert key >= 0 and bm.blocks[i].hash == key, f"stale prefix index for block {i}"
    for block in bm.blocks:
        if block.hash != -1:
            assert block.block_id in indexed.get(block.hash, ()), f"lost copy of block {block.block_id}"


def _check_batch(scheduler: Scheduler, batch: list[Sequence], memory: dict[int, list[int]]) -> tuple[int, int]:
    assert batch and len(batch) == len(set(batch)), "empty batch or duplicate sequence"
    assert set(batch) <= set(scheduler.running), "scheduled sequence missing from running queue"
    assert len(scheduler.running) <= scheduler.max_num_seqs, "sequence limit exceeded"
    work = sum(seq.num_new_tokens for seq in batch)
    assert work <= scheduler.max_num_batched_tokens, "step token budget exceeded"
    assert work == scheduler.last_decode_tokens + scheduler.last_prefill_tokens, "incorrect step totals"
    assert scheduler.last_prefill_tokens <= scheduler.prefill_budget, "prefill budget exceeded"

    # Each physical block remembers the entire history that produced its KV.
    # Process writers in batch order so a consumer can only read an earlier row.
    bm = scheduler.block_manager
    size = bm.block_size
    writes = set()
    full_writes = set()
    checks = 0
    for seq in batch:
        cached, end = seq.num_cached_tokens, seq.num_context_tokens
        assert 0 <= cached < end <= len(seq), "invalid token range"
        assert scheduler.enable_chunked or end == len(seq), "partial history with chunking disabled"
        assert end <= len(bm.blocks) * size, "forward exceeds KV capacity"
        assert seq.finish_reason is None, "scheduled a finished request"
        assert len(seq.block_table) == (end + size - 1) // size, "incorrect block table length"
        for logical, physical in enumerate(seq.block_table):
            start = logical * size
            stop = min(start + size, end)
            block = bm.blocks[physical]
            if start < cached:
                upto = min(stop, cached)
                assert memory[physical][:upto] == seq.token_ids[:upto], f"stale KV in block {physical}"
                checks += 1
            if stop > cached:
                assert physical not in writes, f"multiple writers to block {physical}"
                writes.add(physical)
                memory[physical] = seq.token_ids[:stop]
            if stop - start == size:
                assert block.token_ids == seq.token_ids[start:stop], f"incorrect tokens in block {physical}"
                assert block.hash != -1, "missing full block hash"
                if stop > cached:
                    full_writes.add(physical)
                assert (physical in bm.pending_block_ids) == (physical in full_writes), "missing same-step writer"
            else:
                assert block.hash == -1, "indexed an incomplete block"
                assert block.ref_count == 1, "shared an incomplete block"
    assert bm.pending_block_ids == full_writes, "pending blocks differ from this batch's full writes"
    return checks, work


def _exercise(seed: int, *, unbounded: bool) -> dict[str, int]:
    rng = Random(seed)
    scheduler, arrivals, rejected = _workload(rng, unbounded=unbounded)
    bm = scheduler.block_manager
    capacity = len(bm.blocks) * bm.block_size
    requests = {}
    memory = {}
    steps = checks = work = sampled = 0
    for turn in range(20_000):
        for prompt, outputs in arrivals.pop(turn, []):
            seq = Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))
            scheduler.add(seq)
            requests[seq] = expected_completion(len(prompt), outputs, scheduler.max_model_len, capacity)
            assert seq.max_tokens == outputs, "admission changed the requested output limit"
        if scheduler.is_finished():
            if not arrivals:
                break
            continue

        # Snapshot decodes before preemption and admission can change the running list.
        decodes = set()
        for seq in scheduler.running:
            if seq.num_completion_tokens and len(seq) - seq.num_cached_tokens == 1:
                decodes.add(seq)
            else:
                assert seq is scheduler.running[-1], "unfinished prefill must be the only partial and last"
        batch = scheduler.schedule()
        decoded = sum(seq in decodes for seq in batch)
        assert scheduler.last_decode_tokens == decoded, "incorrect decode accounting after preemption"
        remaining = scheduler.max_num_batched_tokens - decoded
        if scheduler.dynamic_chunked_prefill and remaining:
            remaining = max(1, remaining ** 2 // scheduler.max_num_batched_tokens)
        assert scheduler.prefill_budget == remaining, "incorrect shared prefill budget"
        _check_ownership(scheduler)
        reads, tokens = _check_batch(scheduler, batch, memory)
        checks += reads
        work += tokens
        indices = [i for i, seq in enumerate(batch) if seq.num_context_tokens == len(seq)]
        sampled += len(indices)
        scheduler.postprocess(batch, [rng.randint(1, 4) for _ in indices], indices)
        _check_ownership(scheduler)
        assert not bm.pending_block_ids, "pending write after postprocess"
        for seq in batch:
            count, reason = requests[seq]
            done = seq.num_completion_tokens == count
            assert seq.is_finished == done, f"incorrect finish time for {reason}"
            assert seq.finish_reason == (reason if done else None), f"incorrect finish reason for {reason}"
            if done:
                assert not seq.block_table, "finished sequence retained blocks"
        steps += 1
    else:
        raise AssertionError("scheduler did not finish in 20,000 turns")

    assert not bm.used_block_ids, "blocks still in use after completion"
    assert sampled == sum(count for count, _ in requests.values()), "incorrect sample count"
    for seq, (count, reason) in requests.items():
        assert seq.is_finished and seq.num_completion_tokens == count, "lost output"
        assert seq.finish_reason == reason, "incorrect final reason"
    stats = scheduler.cache_stats
    assert stats["requests"] == len(requests), "incorrect request count"
    assert scheduler.preemptions == sum(q.preemptions for q in requests), "incorrect preemption count"
    assert stats["cached_tokens"] == sum(q.cached_prompt_tokens for q in requests), "incorrect reuse count"
    assert stats["intra_batch_tokens"] == sum(q.intra_batch_tokens for q in requests), "incorrect sharing count"
    return dict(rejected_config=int(rejected), requests=len(requests), steps=steps, checks=checks,
                preemptions=scheduler.preemptions,
                shared=stats["intra_batch_tokens"], work=work,
                kv_capacity=sum(q.finish_reason == "kv_capacity" for q in requests),
                max_model_len=sum(q.finish_reason == "max_model_len" for q in requests))


def run_state_checks(seeds: range) -> dict[str, int]:
    """Check independent workloads and report the exact failing seed for replay."""
    if not __debug__:
        raise RuntimeError("State checks require Python assertions. Disable -O and PYTHONOPTIMIZE.")
    totals = Counter()
    for seed in seeds:
        # Keep the original workloads intact, then allow max_tokens to exceed either limit.
        for unbounded in (False, True):
            try:
                totals.update(_exercise(seed, unbounded=unbounded))
            except Exception as error:
                raise AssertionError(f"State check failed for seed={seed}, unbounded={unbounded}: {error}") from error
    return dict(totals)
