"""Exercise the actual scheduler with deterministic CPU-only token results."""
from collections import Counter
from itertools import permutations, product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(*, budget=4096, blocks=32, size=256, limit=16, model_len=4096, **flags):
    return Scheduler(SimpleNamespace(
        max_model_len=model_len, max_num_batched_tokens=budget, max_num_seqs=limit,
        num_kvcache_blocks=blocks, kvcache_block_size=size, eos=-1, **flags,
    ))


def submit(s, length, outputs=1, token=7):
    seq = Sequence([token] * length, SamplingParams(max_tokens=outputs))
    s.add(seq)
    return seq


class SchedulerTests(unittest.TestCase):
    def check_blocks(self, s):
        bm = s.block_manager
        refs = Counter(block for seq in s.running for block in seq.block_table)
        self.assertEqual(bm.used_block_ids, set(refs))
        free = set(bm.free_block_ids)
        self.assertEqual(len(free), len(bm.free_block_ids))
        self.assertEqual(free, set(range(len(bm.blocks))) - set(refs))
        for i, block in enumerate(bm.blocks):
            self.assertEqual(block.ref_count, refs[i])
        pending = set()
        for seq in s.running:
            self.assertEqual(len(seq.block_table), seq.num_current_blocks)
            full = seq.num_context_tokens // bm.block_size
            pending.update(seq.block_table[seq.num_cached_blocks:full])
            for i in seq.block_table[:full]:
                self.assertNotEqual(bm.blocks[i].hash, -1)
            for i in seq.block_table[full:]:
                self.assertEqual(bm.blocks[i].hash, -1)
        self.assertEqual(bm.pending_block_ids, pending)
        expected = {}
        for block in bm.blocks:
            if block.hash != -1:
                expected.setdefault(block.hash, set()).add(block.block_id)
        self.assertEqual({h: set(ids) for h, ids in bm.hash_to_block_ids.items()}, expected)

    def step(self, s, token=1):
        batch = s.schedule()
        self.assertTrue(batch)
        self.assertEqual(len(batch), len(set(batch)))
        self.assertTrue(set(batch) <= set(s.running))
        self.assertLessEqual(len(s.running), s.max_num_seqs)
        work = [seq.num_new_tokens for seq in batch]
        self.assertTrue(all(n > 0 for n in work))
        self.assertEqual(sum(work), s.last_decode_tokens + s.last_prefill_tokens)
        self.assertLessEqual(sum(work), s.max_num_batched_tokens)
        self.assertLessEqual(s.last_prefill_tokens, s.prefill_budget)
        self.check_blocks(s)
        indices = [i for i, seq in enumerate(batch) if seq.num_context_tokens == len(seq)]
        s.postprocess(batch, [token] * len(indices), indices)
        self.check_blocks(s)
        return work, indices

    def drain(self, s, seqs):
        for _ in range(200):
            if s.is_finished():
                break
            self.step(s)
        self.assertTrue(s.is_finished())
        self.assertFalse(s.block_manager.used_block_ids)
        for seq in seqs:
            self.assertTrue(seq.is_finished)
            self.assertEqual(seq.num_completion_tokens, seq.max_tokens)
        self.assertEqual(s.cache_stats["requests"], len(seqs))
        self.assertEqual(s.preemptions, sum(seq.preemptions for seq in seqs))

    def test_partial_block_indexed_by_the_chunk_that_fills_it(self):
        s = scheduler(budget=128, chunked_prefill=True)
        seq = submit(s, 300)
        self.assertEqual(self.step(s), ([128], []))
        self.assertFalse(s.block_manager.hash_to_block_ids)
        self.assertEqual(self.step(s), ([128], []))
        self.assertEqual(len(s.block_manager.hash_to_block_ids), 1)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(self.step(s), ([44], [0]))
        self.assertTrue(seq.is_finished)

    def test_sampled_token_is_not_in_kv_until_next_step(self):
        s = scheduler()
        submit(s, 255, outputs=2)
        self.step(s)
        self.assertFalse(s.block_manager.hash_to_block_ids)
        self.step(s)
        self.assertEqual(len(s.block_manager.hash_to_block_ids), 1)

    def test_mixed_prefill_decode_and_large_prompt(self):
        s = scheduler(budget=256, chunked_prefill=True)
        submit(s, 1, outputs=2)
        submit(s, 300)
        self.assertEqual(self.step(s), ([1, 255], [0]))
        self.assertEqual(self.step(s), ([1, 45], [0, 1]))
        self.assertEqual((s.last_decode_tokens, s.last_prefill_tokens), (1, 45))
        s = scheduler(budget=1024, chunked_prefill=True)
        submit(s, 1025)
        self.assertEqual(self.step(s), ([1024], []))
        self.assertEqual(self.step(s), ([1], [0]))

    def test_cold_rejections_and_single_request_kv_limit(self):
        s = scheduler(budget=1024, model_len=1024)
        for length, outputs in [(0, 1), (1, 0), (1024, 1), (1025, 1)]:
            with self.subTest(length=length, outputs=outputs), self.assertRaises(ValueError):
                submit(s, length, outputs)
        self.assertTrue(s.is_finished())
        s = scheduler(blocks=1)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            submit(s, 257)
        self.drain(s, [submit(s, 256)])

    def test_add_single_list_and_empty_preserves_order(self):
        s = scheduler(size=512)
        seqs = [Sequence([i], SamplingParams(max_tokens=1)) for i in range(4)]
        s.add(seqs[0])
        s.add([])
        s.add(seqs[1:3])
        s.add([seqs[3]])
        self.assertEqual(list(s.waiting), seqs)
        self.assertTrue(all(seq.block_size == 512 and not seq.block_table for seq in seqs))
        self.assertEqual(self.step(s), ([1] * 4, list(range(4))))
        self.assertTrue(s.is_finished())

    def test_add_validates_whole_list_before_mutating_sequences_or_queue(self):
        for chunked, index, error in product((False, True), range(3), ("KV cache", "max_model_len")):
            with self.subTest(chunked=chunked, index=index, error=error):
                blocks, model_len = (1, 1024) if error == "KV cache" else (2, 513)
                s = scheduler(size=512, blocks=blocks, model_len=model_len, chunked_prefill=chunked)
                existing = submit(s, 1)
                seqs = [Sequence([i] * (513 if i == index else 512)) for i in range(3)]
                with self.assertRaisesRegex(ValueError, error):
                    s.add(seqs)
                self.assertEqual(list(s.waiting), [existing])
                self.assertTrue(all(q.block_size == 256 and not q.block_table for q in seqs))
                self.assertFalse(s.block_manager.used_block_ids)
                self.assertFalse(any(s.cache_stats.values()))
                self.drain(s, [existing])

    def test_add_rejects_non_sequences_before_changing_block_size(self):
        s = scheduler(size=512)
        seq = Sequence([1])
        with self.assertRaises(TypeError):
            s.add([seq, [2]])
        self.assertEqual(seq.block_size, 256)
        self.assertTrue(s.is_finished())

    def test_add_accepts_prompt_at_capacity_and_one_below_model_limit(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                s = scheduler(blocks=1, model_len=257, budget=257, chunked_prefill=chunked)
                seq = Sequence([1] * 256, SamplingParams(max_tokens=100))
                s.add([seq])
                self.assertEqual(self.step(s), ([256], [0]))
                self.assertEqual(seq.finish_reason, "max_model_len")
                self.assertTrue(s.is_finished())

    def test_unchunked_waiting_head_blocks_shorter_follower(self):
        s = scheduler(budget=6, model_len=6, limit=4)
        for token in (1, 2):
            submit(s, 1, outputs=2, token=token)
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        head, tail = submit(s, 5), submit(s, 1)
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        self.assertEqual(list(s.waiting), [head, tail])
        self.assertFalse(head.block_table)
        self.assertEqual(self.step(s), ([5, 1], [0, 1]))
        self.assertTrue(s.is_finished())

    def test_kv_capacity_and_finish_priority(self):
        # prompt, requested output, model limit, EOS step, ignore EOS, actual output, reason
        cases = [
            (256, 1, 4096, None, False, 1, "max_tokens"),
            (256, 2, 4096, None, False, 1, "kv_capacity"),
            (255, 2, 4096, None, False, 2, "max_tokens"),
            (255, 3, 4096, None, False, 2, "kv_capacity"),
            (128, 1024, 4096, 10, False, 10, "eos"),
            (128, 1024, 4096, None, False, 129, "kv_capacity"),
            (1, 4096, 4096, None, False, 256, "kv_capacity"),
            (256, 1024, 4096, 1, False, 1, "eos"),
            (256, 1024, 4096, 1, True, 1, "kv_capacity"),
            (128, 1024, 256, None, False, 128, "max_model_len"),
            (128, 128, 256, None, False, 128, "max_tokens"),
            (128, 1024, 257, None, False, 129, "max_model_len"),
            (128, 129, 257, None, False, 129, "max_tokens"),
            (256, 1, 257, 1, False, 1, "eos"),
        ]
        for p, requested, limit, eos_at, ignore, count, reason in cases:
            with self.subTest(p=p, requested=requested, limit=limit, eos_at=eos_at, ignore=ignore):
                s = scheduler(blocks=1, model_len=limit)
                seq = Sequence([7] * p, SamplingParams(max_tokens=requested, ignore_eos=ignore))
                s.add(seq)
                self.assertFalse(seq.block_table)
                for i in range(1, count + 1):
                    self.assertIsNone(seq.finish_reason)
                    self.step(s, s.eos if i == eos_at else 1)
                self.assertEqual(seq.finish_reason, reason)
                self.assertEqual(seq.num_completion_tokens, count)
                self.assertEqual(seq.last_token, s.eos if eos_at else 1)
                self.assertEqual(seq.max_tokens, requested)
                self.assertTrue(s.is_finished())
                self.assertFalse(s.block_manager.used_block_ids)

    def test_full_chunked_prompt_samples_once_and_retains_prefix(self):
        s = scheduler(blocks=2, size=512, budget=256, chunked_prefill=True)
        seq = submit(s, 1024, outputs=8)
        for _ in range(3):
            self.assertEqual(self.step(s), ([256], []))
            self.assertIsNone(seq.finish_reason)
        self.assertEqual(self.step(s), ([256], [0]))
        self.assertEqual((seq.finish_reason, seq.completion_token_ids), ("kv_capacity", [1]))
        self.assertFalse(s.block_manager.used_block_ids)
        followup = submit(s, 513, outputs=2)
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(followup.cached_prompt_tokens, 512)
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(followup.finish_reason, "max_tokens")
        self.assertTrue(s.is_finished())

    def test_shared_prefix_under_pressure_can_replay_until_capacity(self):
        for adaptive, dynamic in product([False, True], repeat=2):
            with self.subTest(adaptive=adaptive, dynamic=dynamic):
                s = scheduler(size=4, blocks=3, chunked_prefill=True,
                              adaptive_batching=adaptive, dynamic_chunked_prefill=dynamic)
                pair = [submit(s, 5, outputs=20) for _ in range(2)]
                self.assertEqual(self.step(s), ([5, 1], [0, 1]))
                self.assertFalse(s.block_manager.free_block_ids)
                for _ in range(20):
                    if s.is_finished():
                        break
                    self.step(s)
                self.assertTrue(s.is_finished())
                self.assertGreater(s.preemptions, 0)
                self.assertEqual(s.cache_stats["requests"], 2)
                self.assertEqual(s.cache_stats["intra_batch_tokens"], 4)
                self.assertEqual(s.cache_stats["cached_tokens"], 4)
                for seq in pair:
                    self.assertEqual(seq.completion_token_ids, [1] * 8)
                    self.assertEqual(seq.finish_reason, "kv_capacity")
                self.assertFalse(s.block_manager.used_block_ids)

    def test_cached_prefix_boundaries_and_reset(self):
        for size in (256, 512):
            for n in (128, size - 1, size, size + 1, size * 2, size * 2 + 1):
                with self.subTest(size=size, n=n):
                    s = scheduler(size=size, budget=2048, model_len=2048)
                    warm = submit(s, n)
                    self.assertEqual(warm.block_size, size)
                    self.step(s)
                    s.reset_stats()
                    self.assertFalse(any(s.cache_stats.values()))
                    query = submit(s, n)
                    expected = (n - 1) // size * size
                    bm = s.block_manager
                    for _ in range(2):
                        prefix = bm.get_prefix_cached_blocks(query)
                        self.assertEqual(len(prefix) * size, expected)
                        self.assertTrue(all(bm.blocks[i].ref_count == 0 for i in prefix))
                        self.assertTrue(bm.can_allocate(prefix, n - expected))
                    self.assertFalse(query.block_table)
                    self.assertEqual(s.cache_stats["requests"], 0)
                    with self.assertRaises(RuntimeError):
                        s.reset_stats()
                    self.assertEqual(self.step(s), ([n - expected], [0]))
                    self.assertEqual(query.cached_prompt_tokens, expected)
                    self.assertEqual(s.cache_stats["token_hit_rate"], expected / n)
                    self.assertEqual(s.cache_stats["request_hit_rate"], float(expected > 0))

    def test_admission_counts_only_idle_hits_and_rounds_up_new_blocks(self):
        s = scheduler(size=4, blocks=4)
        bm = s.block_manager
        submit(s, 8)
        self.step(s)
        # Keep the first prefix block active and leave the second one idle.
        submit(s, 5, outputs=2)
        self.step(s)
        query = submit(s, 13)
        prefix = bm.get_prefix_cached_blocks(query)
        self.assertEqual([bm.blocks[i].ref_count for i in prefix], [1, 0])
        free = list(bm.free_block_ids)
        self.assertEqual(len(free), 2)
        self.assertTrue(bm.can_allocate(prefix, 4))
        self.assertFalse(bm.can_allocate(prefix, 5))
        self.assertEqual(list(bm.free_block_ids), free)
        self.assertEqual([bm.blocks[i].ref_count for i in prefix], [1, 0])
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(list(s.waiting), [query])
        self.assertEqual(self.step(s), ([5], [0]))
        self.assertEqual(query.cached_prompt_tokens, 8)

    def test_waiter_rechecks_idle_prefix_after_decode_reuses_its_block(self):
        s = scheduler(size=4, blocks=2)
        bm = s.block_manager
        submit(s, 4, token=7)
        self.step(s)
        submit(s, 4, outputs=2, token=2)
        waiter = submit(s, 5, token=7)
        # The idle hit and private tail would need two free blocks. Only one remains.
        self.assertEqual(self.step(s), ([4], [0]))
        self.assertEqual(bm.get_prefix_cached_blocks(waiter), [0])
        self.assertFalse(waiter.block_table)
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(bm.get_prefix_cached_blocks(waiter), [])
        self.assertEqual(self.step(s), ([5], [0]))
        self.assertEqual(waiter.cached_prompt_tokens, 0)

    def test_shared_live_prefix_and_release(self):
        s = scheduler()
        first = submit(s, 257, outputs=2)
        self.step(s)
        shared = first.block_table[0]
        other = submit(s, 257, outputs=2)
        self.assertEqual(s.block_manager.get_prefix_cached_blocks(other), [shared])
        self.assertEqual(s.block_manager.blocks[shared].ref_count, 1)
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        self.assertTrue(first.is_finished)
        self.assertEqual(other.block_table[0], shared)
        self.assertEqual(s.block_manager.blocks[shared].ref_count, 1)
        self.step(s)
        self.assertEqual(s.block_manager.blocks[shared].ref_count, 0)
        self.assertEqual(s.cache_stats["hit_requests"], 1)
        self.assertEqual(s.cache_stats["request_hit_rate"], 0.5)
        self.assertEqual(s.cache_stats["token_hit_rate"], 256 / 514)

    def test_shared_prefix_stays_pending_until_the_whole_batch_succeeds(self):
        s = scheduler(blocks=3)
        first = submit(s, 257)
        second = submit(s, 257)
        batch = s.schedule()
        self.assertEqual([seq.num_new_tokens for seq in batch], [257, 1])
        self.assertEqual(first.block_table, [0, 1])
        self.assertEqual(second.block_table, [0, 2])
        bm = s.block_manager
        self.assertEqual(bm.blocks[0].ref_count, 2)
        # A bad result must keep the block pending and both references pinned.
        probe = Sequence([7] * 257)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        self.assertEqual(bm.pending_block_ids, {0})
        with self.assertRaises(RuntimeError):
            s._preempt(first)
        with self.assertRaises(ValueError):
            s.postprocess([second], [1], [0])
        with self.assertRaises(ValueError):
            s.postprocess(batch, [1], [0])
        with self.assertRaises(RuntimeError):
            s.schedule()
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        self.assertEqual(bm.pending_block_ids, {0})
        self.check_blocks(s)
        s.postprocess(batch, [1, 1], [0, 1])
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        self.assertFalse(bm.pending_block_ids)
        self.assertEqual(s.cache_stats["intra_batch_tokens"], 256)
        self.check_blocks(s)

    def test_pending_copy_is_preferred_without_losing_the_previous_copy(self):
        s = scheduler(blocks=3)
        bm = s.block_manager
        probe = Sequence([7] * 257)
        submit(s, 256)
        self.step(s)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])

        # The last block needs logits, so the writer creates a new physical copy.
        writer = submit(s, 256)
        reader = submit(s, 257)
        batch = s.schedule()
        self.assertEqual(writer.block_table, [1])
        self.assertEqual(reader.block_table, [1, 2])
        self.assertEqual(bm.blocks[0].hash, bm.blocks[1].hash)
        self.assertEqual(list(bm.hash_to_block_ids[bm.blocks[0].hash]), [0, 1])
        self.assertEqual(bm.pending_block_ids, {1})
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [1])
        self.assertEqual(bm.blocks[1].ref_count, 2)
        self.assertEqual(reader.intra_batch_tokens, 256)
        s.postprocess(batch, [1, 1], [0, 1])
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [1])
        self.assertEqual(bm.blocks[1].ref_count, 0)
        self.check_blocks(s)

    def test_decode_recycles_latest_middle_copy_and_restores_full_prefix(self):
        for size in (4, 256):
            with self.subTest(size=size):
                s = scheduler(size=size, blocks=4)
                bm = s.block_manager
                a, b, c = ([token] * size for token in (1, 2, 3))
                long = Sequence(a + b + c, SamplingParams(max_tokens=2))
                short = Sequence(a + b, SamplingParams(max_tokens=1))
                query = Sequence(a + b + c + [5], SamplingParams(max_tokens=1), block_size=size)
                s.add([long, short])
                self.assertEqual(self.step(s), ([3 * size, size], [0, 1]))
                self.assertEqual(bm.get_prefix_cached_blocks(query), [0, 3, 2])
                self.assertEqual(list(bm.free_block_ids), [3])

                # The long request's decode overwrites the newer copy of B.
                self.assertEqual(self.step(s), ([1], [0]))
                self.assertEqual(bm.get_prefix_cached_blocks(query), [0, 1, 2])
                changed = Sequence(a + [4] * size + c + [5], block_size=size)
                self.assertEqual(bm.get_prefix_cached_blocks(changed), [0])
                s.add(query)
                self.assertEqual(self.step(s), ([1], [0]))
                self.assertEqual(query.cached_prompt_tokens, 3 * size)
                self.assertEqual(query.intra_batch_tokens, 0)

    def test_three_copies_survive_release_and_recycle_in_any_order(self):
        for order in permutations(range(3)):
            with self.subTest(order=order):
                s = scheduler(size=4, blocks=5)
                bm = s.block_manager
                # Three decodes complete identical blocks. Vary their finish order.
                copies = [submit(s, 3, outputs=2 + order.index(i)) for i in range(3)]
                self.step(s, token=7)
                self.drain(s, copies)
                probe = Sequence([7] * 5, block_size=4)
                key = bm.blocks[0].hash
                self.assertEqual(tuple(i for i in bm.free_block_ids if i < 3), order)
                self.assertEqual(list(bm.hash_to_block_ids[key]), [0, 1, 2])
                remaining = [0, 1, 2]
                for i in list(bm.free_block_ids):
                    submit(s, 1, token=8)
                    self.step(s)
                    if i in remaining:
                        remaining.remove(i)
                    self.assertEqual(list(bm.hash_to_block_ids.get(key, {})), remaining)
                    self.assertEqual(bm.get_prefix_cached_blocks(probe), remaining[-1:])
                self.assertFalse(bm.hash_to_block_ids)

    def test_rewriting_same_prefix_updates_registration_order(self):
        s = scheduler(size=4, blocks=2)
        bm = s.block_manager
        submit(s, 4)
        submit(s, 4)
        self.step(s)
        submit(s, 4)
        self.step(s)
        self.assertEqual(list(bm.hash_to_block_ids[bm.blocks[0].hash]), [1, 0])
        self.assertEqual(bm.get_prefix_cached_blocks(Sequence([7] * 5, block_size=4)), [0])

    def test_chunk_completion_registers_newer_copy_for_same_step_reader(self):
        s = scheduler(size=4, blocks=3, budget=6, limit=2, chunked_prefill=True)
        submit(s, 4)
        submit(s, 4)
        self.assertEqual(self.step(s), ([4, 2], [0]))
        reader = submit(s, 5)
        self.assertEqual(self.step(s), ([2, 1], [0, 1]))
        bm = s.block_manager
        self.assertEqual(list(bm.hash_to_block_ids[bm.blocks[0].hash]), [0, 1])
        self.assertEqual(reader.intra_batch_tokens, 4)

    def test_lookup_checks_tokens_of_each_candidate(self):
        s = scheduler(size=4, blocks=3)
        bm = s.block_manager
        with patch.object(bm, "compute_hash", return_value=42):
            submit(s, 4, token=1)
            submit(s, 4, token=2)
            self.step(s)
            for token, expected in ((1, [0]), (2, [1]), (3, [])):
                probe = Sequence([token] * 5, block_size=4)
                self.assertEqual(bm.get_prefix_cached_blocks(probe), expected)

    def test_latest_idle_copy_takes_precedence_over_an_older_live_copy(self):
        s = scheduler(size=4, blocks=3)
        submit(s, 4, outputs=3)
        submit(s, 4)
        self.step(s)
        reader = submit(s, 5)
        bm = s.block_manager
        self.assertEqual([bm.blocks[i].ref_count for i in (0, 1)], [1, 0])
        self.assertEqual(bm.get_prefix_cached_blocks(reader), [1])
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(list(s.waiting), [reader])
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(self.step(s), ([1], [0]))

    def test_recycling_a_duplicate_preserves_the_other_copy(self):
        # Exact-length prompts must each compute their last block for logits.
        s = scheduler(blocks=2)
        submit(s, 256)
        submit(s, 256)
        self.assertEqual(self.step(s), ([256, 256], [0, 1]))
        self.assertEqual(s.cache_stats["cached_tokens"], 0)
        submit(s, 1, token=9)
        self.step(s)
        submit(s, 257)
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(s.cache_stats["cached_tokens"], 256)

    def test_scheduled_copy_does_not_consume_an_extra_idle_block(self):
        s = scheduler(blocks=2)
        submit(s, 256)
        self.step(s)
        submit(s, 256)
        submit(s, 257)
        self.assertEqual(self.step(s), ([256, 1], [0, 1]))
        self.assertEqual(s.cache_stats["intra_batch_tokens"], 256)
        # Recycling block 0 for the reader's tail must preserve the new mapping.
        self.assertEqual(s.block_manager.get_prefix_cached_blocks(Sequence([7] * 257)), [1])
        self.check_blocks(s)

    def test_decode_can_complete_a_shared_prefix(self):
        s = scheduler(blocks=2)
        first = submit(s, 255, outputs=2)
        self.step(s)
        second = Sequence(first.token_ids + [9], SamplingParams(max_tokens=1))
        s.add(second)
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        self.assertEqual(second.cached_prompt_tokens, 256)
        self.assertEqual(s.cache_stats["intra_batch_tokens"], 256)
        self.assertFalse(s.block_manager.used_block_ids)

    def test_preempted_sequence_replays_whole_history_without_chunking(self):
        s = scheduler(size=2, blocks=3, budget=7, limit=2, model_len=7)
        seqs = [submit(s, 1, outputs=6, token=i) for i in (2, 3)]
        for _ in range(6):
            self.step(s)
        self.assertEqual(list(s.waiting), [seqs[1]])
        self.assertEqual(self.step(s), ([3], [0]))
        self.drain(s, seqs)
        self.assertGreater(seqs[1].preemptions, 0)
        self.assertEqual(s.cache_stats["prompt_tokens"], 2)
        self.assertEqual(s.cache_stats["cached_tokens"], 0)

    def test_replay_preserves_original_prefix_hit(self):
        s = scheduler(size=4, blocks=3)
        submit(s, 5)
        self.step(s)
        s.reset_stats()
        seqs = [submit(s, 5, outputs=5) for _ in range(2)]
        self.drain(s, seqs)
        self.assertGreater(s.preemptions, 0)
        # Replaying the second request can reuse generated tokens of the first.
        # They must not increase the hit count on the original five-token prompt.
        self.assertEqual([q.cached_prompt_tokens for q in seqs], [4, 4])
        self.assertEqual(s.cache_stats["cached_tokens"], 8)
        self.assertEqual(s.cache_stats["token_hit_rate"], 0.8)

    def test_invalid_output_leaves_blocks_pending_until_valid_postprocess(self):
        s = scheduler(budget=256, chunked_prefill=True)
        bm = s.block_manager
        probe = Sequence([7] * 257)
        submit(s, 257)
        batch = s.schedule()
        with self.assertRaises(ValueError):
            s.postprocess(batch, [1], [0])
        self.assertEqual(bm.pending_block_ids, {0})
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        with self.assertRaises(RuntimeError):
            s.schedule()
        s.postprocess(batch, [], [])
        self.assertFalse(bm.pending_block_ids)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        self.assertEqual(self.step(s), ([1], [0]))

    def test_adaptive_limit_shrinks_without_evicting_running_work(self):
        s = scheduler(blocks=5, size=4, limit=8, adaptive_batching=True)
        initial = s.batched_seqs_limit
        seqs = [submit(s, 1, outputs=3) for _ in range(10)]
        self.step(s)
        self.assertGreater(s.batched_seqs_limit, initial)
        active = len(s.running)
        self.step(s)
        self.assertLess(s.batched_seqs_limit, active)
        self.assertEqual(len(s.running), active)
        self.assertEqual(s.preemptions, 0)
        self.step(s)
        low = s.batched_seqs_limit
        self.step(s)
        self.assertGreater(s.batched_seqs_limit, low)
        self.drain(s, seqs)
        s.reset_stats()
        self.assertEqual(s.batched_seqs_limit, initial)

    def test_preemption_reduces_next_limit_once_even_after_blocks_are_freed(self):
        s = scheduler(blocks=2, size=4, limit=8, adaptive_batching=True)
        submit(s, 4, outputs=2, token=2)
        replay = submit(s, 1, outputs=2, token=3)
        self.assertEqual(self.step(s), ([4, 1], [0, 1]))
        self.assertEqual(s.batched_seqs_limit, 5)

        # A full cache halves the limit. The first decode preempts the tail and finishes.
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(s.batched_seqs_limit, 2)
        self.assertEqual(list(s.waiting), [replay])
        self.assertFalse(s.block_manager.used_block_ids)

        # Only the previous preemption can shrink the limit with an empty cache.
        self.assertEqual(self.step(s), ([2], [0]))
        self.assertEqual(s.batched_seqs_limit, 1)
        self.assertEqual(s.cache_stats["requests"], 2)
        submit(s, 1)
        self.step(s)
        self.assertEqual(s.batched_seqs_limit, 2)
        self.assertEqual(s.preemptions, 1)

    def test_dynamic_prefill_budget_falls_with_decode_pressure(self):
        for decodes, expected in [(0, 8), (4, 2), (7, 1), (8, 0)]:
            with self.subTest(decodes=decodes):
                s = scheduler(budget=8, limit=8, dynamic_chunked_prefill=True)
                seqs = [submit(s, 1, outputs=2) for _ in range(decodes)]
                if seqs:
                    self.step(s)
                seqs.append(submit(s, 15))
                self.step(s)
                self.assertEqual(s.last_decode_tokens, decodes)
                self.assertEqual(s.prefill_budget, expected)
                self.assertEqual(s.last_prefill_tokens, expected)
                self.drain(s, seqs)

    def test_partial_and_waiting_share_one_dynamic_budget(self):
        s = scheduler(budget=8, limit=4, dynamic_chunked_prefill=True)
        a, b, c, d = [submit(s, n, outputs=m) for n, m in [(1, 2), (1, 2), (7, 2), (6, 1)]]
        self.assertEqual(self.step(s), ([1, 1, 6], [0, 1]))
        self.assertEqual(list(s.running), [a, b, c])
        # C still needs its first sample. Its last prompt token and D share four tokens.
        self.assertEqual(self.step(s), ([1, 1, 1, 3], [0, 1, 2]))
        self.assertEqual((s.last_decode_tokens, s.prefill_budget, s.last_prefill_tokens), (2, 4, 4))
        self.assertEqual(list(s.running), [c, d])
        self.assertEqual(self.step(s), ([1, 3], [0, 1]))
        self.assertTrue(s.is_finished())

    def test_decode_reclaims_partial_tail_before_another_decode(self):
        s = scheduler(budget=4, limit=3, size=2, blocks=3, dynamic_chunked_prefill=True)
        first = submit(s, 2, outputs=2, token=2)
        second = submit(s, 1, outputs=2, token=3)
        partial = submit(s, 3, token=4)
        self.assertEqual(self.step(s), ([2, 1, 1], [0, 1]))
        self.assertEqual(list(s.running), [first, second, partial])
        # The first decode needs a new block. The second can finish in its own block.
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        self.assertEqual(list(s.waiting), [partial])
        self.assertEqual((s.last_decode_tokens, s.prefill_budget, s.last_prefill_tokens), (2, 1, 0))
        self.assertEqual(self.step(s), ([3], [0]))
        self.assertTrue(s.is_finished())

    def test_partial_can_preempt_itself_without_readmitting_waiting_work(self):
        s = scheduler(budget=3, limit=3, size=2, blocks=2, dynamic_chunked_prefill=True)
        submit(s, 1, outputs=2, token=2)
        partial = submit(s, 4, token=3)
        waiting = submit(s, 1, token=4)
        self.assertEqual(self.step(s), ([1, 2], [0]))
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual((s.last_decode_tokens, s.prefill_budget, s.last_prefill_tokens), (1, 1, 0))
        self.assertEqual(partial.preemptions, 1)
        self.assertEqual(list(s.waiting), [partial, waiting])
        self.assertEqual(self.step(s), ([2], [0]))
        self.assertEqual(self.step(s), ([1], [0]))
        self.assertEqual(s.cache_stats["requests"], 3)
        self.assertEqual(s.cache_stats["cached_tokens"], 0)
        self.assertTrue(s.is_finished())

    def test_replay_counts_as_decode_only_with_one_token_left(self):
        for size in (2, 3):
            with self.subTest(size=size):
                s = scheduler(budget=2, limit=2, size=size, blocks=2, dynamic_chunked_prefill=True)
                submit(s, 1, outputs=size + 1, token=2)
                replay = submit(s, 1, outputs=size + 1, token=3)
                for _ in range(size):
                    self.assertEqual(self.step(s), ([1, 1], [0, 1]))
                self.assertEqual(self.step(s), ([1], [0]))
                self.assertEqual(list(s.waiting), [replay])
                self.assertEqual(self.step(s), ([2], []))
                self.assertEqual(self.step(s), ([size - 1], [0]))
                expected = (1, 0) if size == 2 else (0, 2)
                self.assertEqual((s.last_decode_tokens, s.last_prefill_tokens), expected)
                self.assertTrue(s.is_finished())

    def test_all_policy_combinations_under_pressure(self):
        for adaptive, dynamic, limit in product([False, True], [False, True], [1, 5]):
            with self.subTest(adaptive=adaptive, dynamic=dynamic, limit=limit):
                s = scheduler(blocks=3, size=4, budget=5, limit=limit, chunked_prefill=True,
                              adaptive_batching=adaptive, dynamic_chunked_prefill=dynamic)
                seqs = [submit(s, n, outputs=out) for n, out in [(1, 8), (4, 8), (10, 3), (5, 4)]]
                self.drain(s, seqs)
                self.assertTrue(1 <= s.batched_seqs_limit <= limit)
