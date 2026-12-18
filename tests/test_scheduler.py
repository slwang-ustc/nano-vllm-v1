"""Exercise the actual scheduler with deterministic CPU-only token results."""
from collections import Counter
from itertools import product
from types import SimpleNamespace
import unittest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(*, budget=1024, blocks=32, size=256, limit=16, **flags):
    return Scheduler(SimpleNamespace(
        max_model_len=4096, max_num_batched_tokens=budget, max_num_seqs=limit,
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
        for seq in s.running:
            self.assertEqual(len(seq.block_table), seq.num_current_blocks)
            for i in seq.block_table[seq.num_cached_blocks:]:
                self.assertEqual(bm.blocks[i].hash, -1)
        for h, block_id in bm.hash_to_block_id.items():
            self.assertEqual(bm.blocks[block_id].hash, h)

    def step(self, s):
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
        s.postprocess(batch, [1] * len(indices), indices)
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

    def test_partial_block_published_only_after_forward(self):
        s = scheduler(budget=128, chunked_prefill=True)
        seq = submit(s, 300)
        self.assertEqual(self.step(s), ([128], []))
        self.assertFalse(s.block_manager.hash_to_block_id)
        self.assertEqual(self.step(s), ([128], []))
        self.assertEqual(len(s.block_manager.hash_to_block_id), 1)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(self.step(s), ([44], [0]))
        self.assertTrue(seq.is_finished)

    def test_sampled_token_is_not_in_kv_until_next_step(self):
        s = scheduler()
        submit(s, 255, outputs=2)
        self.step(s)
        self.assertFalse(s.block_manager.hash_to_block_id)
        self.step(s)
        self.assertEqual(len(s.block_manager.hash_to_block_id), 1)

    def test_mixed_prefill_decode_and_large_prompt(self):
        s = scheduler(budget=256, chunked_prefill=True)
        submit(s, 1, outputs=2)
        submit(s, 300)
        self.assertEqual(self.step(s), ([1, 255], [0]))
        self.assertEqual(self.step(s), ([1, 45], [0, 1]))
        self.assertEqual((s.last_decode_tokens, s.last_prefill_tokens), (1, 45))
        s = scheduler(chunked_prefill=True)
        submit(s, 1025)
        self.assertEqual(self.step(s), ([1024], []))
        self.assertEqual(self.step(s), ([1], [0]))

    def test_cold_rejections_and_single_request_kv_limit(self):
        s = scheduler(budget=1024)
        for length, outputs in [(0, 1), (1, 0), (1025, 1), (4096, 1)]:
            with self.subTest(length=length, outputs=outputs), self.assertRaises(ValueError):
                submit(s, length, outputs)
        self.assertTrue(s.is_finished())
        s = scheduler(blocks=1)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            submit(s, 256, outputs=2)
        self.drain(s, [submit(s, 256)])

    def test_cached_prefix_boundaries_and_reset(self):
        for size in (256, 512):
            for n in (128, size - 1, size, size + 1, size * 2, size * 2 + 1):
                with self.subTest(size=size, n=n):
                    s = scheduler(size=size, budget=2048)
                    warm = submit(s, n)
                    self.assertEqual(warm.block_size, size)
                    self.step(s)
                    s.reset_stats()
                    self.assertFalse(any(s.cache_stats.values()))
                    query = submit(s, n)
                    expected = (n - 1) // size * size
                    for _ in range(2):
                        self.assertEqual(s.block_manager.get_token_layout(query), (0, expected, n - expected))
                    self.assertEqual(s.cache_stats["requests"], 0)
                    with self.assertRaises(RuntimeError):
                        s.reset_stats()
                    self.assertEqual(self.step(s), ([n - expected], [0]))
                    self.assertEqual(query.cached_prompt_tokens, expected)
                    self.assertEqual(s.cache_stats["token_hit_rate"], expected / n)
                    self.assertEqual(s.cache_stats["request_hit_rate"], float(expected > 0))

    def test_shared_live_prefix_and_release(self):
        s = scheduler()
        first = submit(s, 257, outputs=2)
        self.step(s)
        shared = first.block_table[0]
        other = submit(s, 257, outputs=2)
        self.assertEqual(s.block_manager.get_token_layout(other), (256, 0, 1))
        self.assertEqual(self.step(s), ([1, 1], [0, 1]))
        self.assertTrue(first.is_finished)
        self.assertEqual(other.block_table[0], shared)
        self.assertEqual(s.block_manager.blocks[shared].ref_count, 1)
        self.step(s)
        self.assertEqual(s.block_manager.blocks[shared].ref_count, 0)
        self.assertEqual(s.cache_stats["hit_requests"], 1)
        self.assertEqual(s.cache_stats["request_hit_rate"], 0.5)
        self.assertEqual(s.cache_stats["token_hit_rate"], 256 / 514)

    def test_cold_duplicates_share_only_inside_the_scheduled_batch(self):
        s = scheduler(blocks=3)
        first = submit(s, 257)
        second = submit(s, 257)
        batch = s.schedule()
        self.assertEqual([seq.num_new_tokens for seq in batch], [257, 1])
        self.assertEqual(first.block_table, [0, 1])
        self.assertEqual(second.block_table, [0, 2])
        self.assertEqual(s.block_manager.blocks[0].ref_count, 2)
        # A separate probe cannot see the in-flight writer. Bad results must
        # neither publish its block nor drop either reference.
        probe = Sequence([7] * 257)
        self.assertEqual(s.block_manager.get_cached_blocks(probe), [])
        with self.assertRaises(RuntimeError):
            s.preempt(first)
        with self.assertRaises(ValueError):
            s.postprocess([second], [1], [0])
        with self.assertRaises(ValueError):
            s.postprocess(batch, [1], [0])
        with self.assertRaises(RuntimeError):
            s.schedule()
        self.assertEqual(s.block_manager.get_cached_blocks(probe), [])
        self.check_blocks(s)
        s.postprocess(batch, [1, 1], [0, 1])
        self.assertEqual(s.block_manager.get_cached_blocks(probe), [0])
        self.assertEqual(s.cache_stats["intra_batch_tokens"], 256)
        self.check_blocks(s)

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

    def test_preempted_sequence_can_replay_beyond_unchunked_budget(self):
        s = scheduler(size=2, blocks=3, budget=2)
        seqs = [submit(s, 1, outputs=6, token=i) for i in (2, 3)]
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

    def test_invalid_output_cannot_publish_uncomputed_blocks(self):
        s = scheduler(budget=256, chunked_prefill=True)
        submit(s, 257)
        batch = s.schedule()
        with self.assertRaises(ValueError):
            s.postprocess(batch, [1], [0])
        self.assertFalse(s.block_manager.hash_to_block_id)
        s.postprocess(batch, [], [])
        self.assertEqual(self.step(s), ([1], [0]))

    def test_adaptive_limit_shrinks_without_evicting_running_work(self):
        s = scheduler(blocks=5, size=4, limit=8, adaptive_batching=True)
        initial = s.batch_limit
        seqs = [submit(s, 1, outputs=3) for _ in range(10)]
        self.step(s)
        self.assertGreater(s.batch_limit, initial)
        active = len(s.running)
        self.step(s)
        self.assertLess(s.batch_limit, active)
        self.assertEqual(len(s.running), active)
        self.assertEqual(s.preemptions, 0)
        self.step(s)
        low = s.batch_limit
        self.step(s)
        self.assertGreater(s.batch_limit, low)
        self.drain(s, seqs)
        s.reset_stats()
        self.assertEqual(s.batch_limit, initial)

    def test_dynamic_prefill_budget_falls_with_decode_pressure(self):
        for decodes, expected in [(0, 8), (4, 2), (7, 1), (8, 0)]:
            with self.subTest(decodes=decodes):
                s = scheduler(budget=8, dynamic_chunked_prefill=True)
                seqs = [submit(s, 1, outputs=2) for _ in range(decodes)]
                if seqs:
                    self.step(s)
                seqs.append(submit(s, 15))
                self.step(s)
                self.assertEqual(s.last_decode_tokens, decodes)
                self.assertEqual(s.prefill_budget, expected)
                self.assertEqual(s.last_prefill_tokens, expected)
                self.drain(s, seqs)

    def test_all_policy_combinations_under_pressure(self):
        for adaptive, dynamic, limit in product([False, True], [False, True], [1, 8]):
            with self.subTest(adaptive=adaptive, dynamic=dynamic, limit=limit):
                s = scheduler(blocks=3, size=4, budget=5, limit=limit, chunked_prefill=True,
                              adaptive_batching=adaptive, dynamic_chunked_prefill=dynamic)
                seqs = [submit(s, n, outputs=out) for n, out in [(1, 8), (4, 8), (10, 3), (5, 4)]]
                self.drain(s, seqs)
                self.assertTrue(1 <= s.batch_limit <= limit)
