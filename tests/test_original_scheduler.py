"""Static scheduler contracts replayed against commit 357860a.

Use only the original public scheduler operations and a fixed sampled token.
These traces do not require Git, a model, or CUDA in the test environment.
"""
from types import SimpleNamespace
import unittest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class OriginalSchedulerTests(unittest.TestCase):
    def setup_scheduler(self, budget, blocks, *, chunked=False, limit=64):
        self.scheduler = Scheduler(SimpleNamespace(
            max_model_len=40960 if chunked else budget, max_num_seqs=limit, max_num_batched_tokens=budget,
            kvcache_block_size=256, num_kvcache_blocks=blocks, eos=-1,
            chunked_prefill=chunked,
        ))
        self.requests = []

    def add(self, prompt, outputs=1):
        seq = Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))
        self.scheduler.add(seq)
        self.requests.append(seq)

    def step(self, token=42):
        batch = self.scheduler.schedule()
        rows = [(self.requests.index(s), s.num_cached_tokens, s.num_new_tokens) for s in batch]
        indices = [i for i, s in enumerate(batch) if s.num_context_tokens == len(s)]
        self.scheduler.postprocess(batch, [token] * len(indices), indices)
        return rows

    def remaining_trace(self):
        trace = []
        while not self.scheduler.is_finished():
            self.assertLess(len(trace), 100)
            trace.append(self.step())
        self.assertFalse(self.scheduler.block_manager.used_block_ids)
        for seq in self.requests:
            self.assertEqual(seq.num_completion_tokens, seq.max_tokens)
        return trace

    def test_reuse_after_completion_or_earlier_enqueue(self):
        for warm in (True, False):
            with self.subTest(warm=warm):
                self.setup_scheduler(258, 2, limit=1)
                self.add([5] * 256)
                trace = [self.step()] if warm else []
                self.add([5] * 256 + [6])
                self.assertEqual(trace + self.remaining_trace(), [[(0, 0, 256)], [(1, 256, 1)]])

    def test_decode_fills_block_in_time_for_waiting_prompt(self):
        self.setup_scheduler(258, 2)
        self.add([1] * 255, 2)
        self.assertEqual(self.step(token=1), [(0, 0, 255)])
        self.add([1] * 256 + [2])
        self.assertEqual(self.remaining_trace(), [[(0, 255, 1), (1, 256, 1)]])

    def test_cold_shared_prefix_with_private_tails(self):
        self.setup_scheduler(515, 5)
        for suffix in (801, 802, 803):
            self.add(list(range(512)) + [suffix])
        self.assertEqual(self.remaining_trace(), [[(0, 0, 513), (1, 512, 1), (2, 512, 1)]])

    def test_an_earlier_request_can_restore_a_missing_prefix_block(self):
        self.setup_scheduler(515, 4, limit=2)
        p = [1] * 256
        full = p + [2] * 256
        self.add(p)
        self.step()
        self.add(full, 3)
        self.step()
        self.add(p)
        self.step()
        self.step()
        self.add([9])
        self.step()  # Block zero has been evicted, but block one survives.
        self.add(p)
        self.add(full + [4, 5])
        self.assertEqual(self.remaining_trace(), [[(4, 0, 256), (5, 512, 2)]])

    def test_unchunked_replay_waits_for_the_full_budget_if_it_can_fit(self):
        # The three extra decodes leave 256 tokens and three blocks for the original workload.
        self.setup_scheduler(259, 6, limit=6)
        for token in (7, 8, 9):
            self.add([token], 6)
        self.add([1] * 254, 5)
        self.add([2], 4)
        self.add([3] * 254, 3)
        trace = [self.step() for _ in range(4)]
        self.assertEqual(trace[2][-1], (5, 254, 1))
        self.assertEqual(list(self.scheduler.waiting), [self.requests[5]])
        self.assertEqual(self.remaining_trace(), [
            [(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 257, 1)],
            [(0, 5, 1), (1, 5, 1), (2, 5, 1), (5, 0, 256)],
        ])

    def test_deferred_replay_can_still_get_a_prefix_from_another_decode(self):
        self.setup_scheduler(258, 5, limit=5)
        for token in (7, 8):
            self.add([token], 8)
        self.add([2] * 252, 6)
        self.add([1] * 250, 7)
        self.add([1] * 254, 4)
        trace = [self.step(token=1) for _ in range(6)]
        self.assertEqual(trace[4][-1], (4, 255, 1))
        self.assertEqual(list(self.scheduler.waiting), [self.requests[4]])
        trace.extend(self.step(token=1) for _ in range(2))
        self.assertEqual(trace[-2:], [
            [(0, 6, 1), (1, 6, 1), (3, 254, 1)],
            [(0, 7, 1), (1, 7, 1), (3, 255, 1), (4, 256, 1)],
        ])
        self.assertEqual(sum(n for step in trace for i, _, n in step if i >= 2), 770)
        self.assertTrue(self.scheduler.is_finished())

    def test_wait_for_the_planned_chunk_to_fit(self):
        self.setup_scheduler(1024, 3, chunked=True)
        self.add([2] * 256, 2)
        self.add([3] * 513)
        self.assertEqual(self.remaining_trace(), [[(0, 0, 256)], [(0, 256, 1)], [(1, 0, 513)]])

    def test_avoid_displacing_a_whole_batch_of_decode_blocks(self):
        self.setup_scheduler(16384, 62, chunked=True)
        for token in range(1, 32):
            self.add([token] * 256, 2)
        self.add([99] * 7937)
        self.assertEqual([sum(n for _, _, n in step) for step in self.remaining_trace()],
                         [7936, 31, 7937])

    def test_running_chunk_preempts_from_tail_including_itself(self):
        for outputs, length in ((8, 383), (2, 300)):
            with self.subTest(outputs=outputs, length=length):
                self.setup_scheduler(384, 2, chunked=True)
                self.add([2] * 255, outputs)
                self.add([1] * length, 3)
                self.assertEqual(self.remaining_trace(), [
                    [(0, 0, 255), (1, 0, 129)],
                    *[[(0, 255 + i, 1)] for i in range(outputs - 1)],
                    [(1, 0, length)], [(1, length, 1)], [(1, length + 1, 1)],
                ])

    def test_no_fresh_admissions_after_preemption(self):
        self.setup_scheduler(1024, 7, chunked=True)
        self.add([1] * 512, 2)
        self.add([1] * 512, 2)
        self.add([2] * 513, 8)
        self.add([1] * 257, 8)
        self.assertEqual(self.step(), [(0, 0, 512), (1, 256, 256), (2, 0, 256)])
        self.assertEqual(self.step(), [(0, 512, 1), (1, 512, 1)])
        self.assertEqual(self.remaining_trace()[0], [(2, 256, 257), (3, 256, 1)])
