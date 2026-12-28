"""CPU regressions for prefixes shared by rows of the same forward pass."""
import pickle
import unittest
from unittest.mock import patch

from nanovllm.config import Config
from nanovllm.engine.ipc import StepBatch
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(limit=3, budget=2048, blocks=8, chunked=False):
    return Scheduler(Config(None, max_num_seqs=limit, max_num_batched_tokens=budget,
                            max_model_len=4096 if chunked else budget,
                            num_kvcache_blocks=blocks, chunked_prefill=chunked))


def submit(s, prompt, outputs=1):
    seq = Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))
    s.add(seq)
    return seq


class IntraBatchTests(unittest.TestCase):
    def test_partial_duplicate_cannot_hide_a_complete_block_during_replay(self):
        # Differential seed 7944. The last shared block of B is complete.
        # C only writes one token in its own third block before preemption.
        s = scheduler(limit=4, budget=1024, blocks=5, chunked=True)
        a = submit(s, [1] * 511, outputs=3)
        b = submit(s, [1] * 768, outputs=3)
        c = submit(s, [1] * 768, outputs=2)
        submit(s, [1] * 383, outputs=8)
        submit(s, [3] * 3, outputs=3)
        work = 0
        for step in range(30):
            batch = s.schedule()
            if step == 0:
                self.assertEqual(batch, [a, b, c])
                self.assertEqual([q.num_new_tokens for q in batch], [511, 512, 1])
                complete = b.block_table[2]
                self.assertNotEqual(complete, c.block_table[2])
            elif step == 3:
                self.assertEqual(batch, [b, c])
                self.assertEqual(b.block_table[2], complete)
                self.assertEqual((b.num_cached_tokens, b.num_new_tokens), (768, 2))
            work += sum(q.num_new_tokens for q in batch)
            rows = StepBatch.from_sequences(batch).sample_indices
            s.postprocess(batch, [42] * len(rows), rows)
            if s.is_finished():
                break
        self.assertTrue(s.is_finished())
        self.assertEqual(work, 1425)
        self.assertFalse(s.block_manager.used_block_ids)

    def test_three_prompts_only_project_the_shared_prefix_once(self):
        prefix = list(range(512))
        for cap in (1, 2, 3):
            with self.subTest(max_num_seqs=cap):
                s = scheduler(limit=cap)
                bm = s.block_manager
                requests = [submit(s, prefix + [i], outputs=8) for i in (601, 602, 603)]
                prefill_work = []
                decode_work = 0
                for step in range(24):
                    seqs = s.schedule()
                    batch = StepBatch.from_sequences(seqs)
                    if step == 0:
                        self.assertEqual(seqs, requests[:cap])
                        shared = seqs[0].block_table[:2]
                        self.assertCountEqual(bm.hash_to_block_id.values(), shared)
                        self.assertEqual(bm.pending_block_ids, set(shared))
                        self.assertTrue(all(x.block_table[:2] == shared for x in seqs))
                        self.assertEqual([bm.blocks[b].ref_count for b in shared], [cap, cap])
                        self.assertEqual(len(bm.used_block_ids), 2 + cap)
                        self.assertEqual(len({x.block_table[-1] for x in seqs}), cap)
                    prefill_work.extend(len(row.token_ids) for row, seq in zip(batch.rows, seqs)
                                        if not seq.num_completion_tokens)
                    decode_work += s.last_decode_tokens
                    self.assertEqual(sum(len(row.token_ids) for row in batch.rows),
                                     s.last_prefill_tokens + s.last_decode_tokens)
                    s.postprocess(seqs, [42] * len(batch.sample_indices), batch.sample_indices)
                    if s.is_finished():
                        break
                self.assertTrue(s.is_finished())
                self.assertEqual(prefill_work, [513, 1, 1])
                self.assertEqual(decode_work, 3 * 7)
                self.assertEqual([q.cached_prompt_tokens for q in requests], [0, 512, 512])
                self.assertEqual([q.num_completion_tokens for q in requests], [8, 8, 8])
                stats = s.cache_stats
                self.assertEqual(stats["intra_batch_tokens"], 512 * (cap - 1))
                self.assertEqual(stats["inter_batch_tokens"], 512 * (3 - cap))
                self.assertEqual(stats["cached_tokens"], 1024)
                self.assertEqual(stats["token_hit_rate"], 1024 / 1539)
                self.assertEqual(stats["request_hit_rate"], 2 / 3)
                self.assertFalse(bm.used_block_ids)
                self.assertTrue(all(b.ref_count == 0 for b in bm.blocks))

    def test_chunk_continuation_supplies_only_its_completed_blocks(self):
        s = scheduler(budget=300, chunked=True)
        prefix = list(range(512))
        a = submit(s, prefix + [800])
        first = s.schedule()
        self.assertEqual(a.num_new_tokens, 300)
        s.postprocess(first, [], [])
        b = submit(s, prefix + [900], outputs=2)
        second = s.schedule()
        self.assertEqual([q.num_new_tokens for q in second], [213, 1])
        self.assertEqual(b.block_table[:2], a.block_table[:2])
        self.assertNotEqual(b.block_table[-1], a.block_table[-1])
        bm = s.block_manager
        probe = Sequence(prefix + [1000])
        self.assertEqual(bm.pending_block_ids, {a.block_table[1]})
        self.assertEqual(bm.get_cached_blocks(probe), a.block_table[:1])
        self.assertEqual(bm.get_cached_blocks(probe, include_pending=True), a.block_table[:2])
        self.assertEqual(s.cache_stats["inter_batch_tokens"], 256)
        self.assertEqual(s.cache_stats["intra_batch_tokens"], 256)
        s.postprocess(second, [1, 2], [0, 1])
        self.assertTrue(a.is_finished)
        self.assertEqual(bm.get_cached_blocks(probe), b.block_table[:2])
        self.assertEqual([s.block_manager.blocks[i].ref_count for i in b.block_table], [1, 1, 1])
        s.postprocess(s.schedule(), [3], [0])
        self.assertTrue(s.is_finished())
        self.assertFalse(s.block_manager.used_block_ids)

    def test_chained_prefixes_keep_private_tails(self):
        # A supplies block 0. B reuses it and supplies block 1 for C.
        s = scheduler(budget=515, blocks=5)
        prefix = list(range(512))
        a = submit(s, prefix[:256] + [700])
        b = submit(s, prefix + [701])
        c = submit(s, prefix + [702])
        seqs = s.schedule()
        self.assertEqual([q.num_new_tokens for q in seqs], [257, 257, 1])
        self.assertEqual(a.block_table[0], b.block_table[0])
        self.assertEqual(b.block_table[:2], c.block_table[:2])
        self.assertEqual(len({q.block_table[-1] for q in seqs}), 3)
        self.assertEqual(len(s.block_manager.used_block_ids), 5)
        s.postprocess(seqs, [1, 2, 3], [0, 1, 2])
        self.assertFalse(s.block_manager.used_block_ids)
        submit(s, prefix + [703])
        next_batch = s.schedule()
        self.assertEqual(next_batch[0].num_cached_tokens, 512)
        s.postprocess(next_batch, [4], [0])
        self.assertFalse(s.block_manager.used_block_ids)


class SharedInputTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU PyTorch required for runner input preparation")
        from nanovllm.engine import model_runner as runner

        self.torch = torch
        s = scheduler(limit=2, budget=514, blocks=4)
        prefix = list(range(1000, 1512))
        self.seqs = [submit(s, prefix + [i]) for i in (601, 602)]
        packet = pickle.loads(pickle.dumps(StepBatch.from_sequences(s.schedule())))
        self.assertEqual(packet.sample_indices, [0, 1])
        self.assertFalse(packet.decode_only)
        worker = runner.ModelRunner.__new__(runner.ModelRunner)
        worker.block_size = 256
        self.addCleanup(runner.reset_context)

        def cpu(values, dtype=torch.int32):
            return torch.tensor(values, dtype=dtype, device="cpu")

        with patch.object(runner, "_to_cuda", cpu):
            self.inputs, self.positions = worker.prepare_model_input(packet)
        self.ctx = runner.get_context()

    def test_worker_scatter_then_gather_recovers_both_prompt_histories(self):
        torch, ctx, inputs = self.torch, self.ctx, self.inputs
        a, b = self.seqs
        self.assertEqual(inputs.tolist(), a.prompt_token_ids + [602])
        self.assertEqual(self.positions.tolist(), list(range(513)) + [512])
        self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 513, 514])
        self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 513, 1026])
        self.assertEqual(ctx.block_tables.tolist(), [a.block_table, b.block_table])
        self.assertEqual(ctx.slot_mapping.unique().numel(), 514)

        # Token IDs stand in for KV values. The layer writes all 514 slots
        # before either row reads its 513-token context through the block table.
        cache = torch.full((4, 256), -1, dtype=inputs.dtype, device="cpu")
        cache.view(-1)[ctx.slot_mapping] = inputs
        restored = cache[ctx.block_tables].flatten(start_dim=1)[:, :513]
        self.assertEqual(restored.tolist(), [a.prompt_token_ids, b.prompt_token_ids])

    def test_two_layer_causal_attention_matches_independent_prompts(self):
        """Check same-step layer dependencies with synthetic CPU projections."""
        torch, ctx = self.torch, self.ctx
        rng = torch.Generator(device="cpu").manual_seed(33)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64, device="cpu")

        def attend(q, k, v):
            scores = q @ k.transpose(-2, -1) / 2  # single head, dimension 4
            # Align a short query to the end of its full key history.
            future = torch.ones_like(scores, dtype=torch.bool).triu(1 + k.size(-2) - q.size(-2))
            return scores.masked_fill(future, -torch.inf).softmax(-1) @ v

        embeddings = rand(1512, 4)
        dense = embeddings[torch.tensor([seq.prompt_token_ids for seq in self.seqs], device="cpu")]
        packed = embeddings[self.inputs]
        for _ in range(2):
            weight = rand(4, 12) / 2
            dense = attend(*(dense @ weight).chunk(3, dim=-1))
            q, kv = (packed @ weight).split((4, 8), dim=-1)
            # Write the entire step's KV before the two rows read shared slots.
            cache = torch.full((4, 256, 8), torch.nan, dtype=kv.dtype, device="cpu")
            cache.view(-1, 8)[ctx.slot_mapping] = kv
            k, v = cache[ctx.block_tables].flatten(1, 2)[:, :513].chunk(2, dim=-1)
            packed = torch.cat([attend(q[:513], k[0], v[0]), attend(q[513:], k[1], v[1])])
        torch.testing.assert_close(packed[ctx.cu_seqlens_q[1:] - 1], dense[:, -1], atol=1e-11, rtol=1e-11)
