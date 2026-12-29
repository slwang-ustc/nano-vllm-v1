"""CPU-only failure injection at the boundary between scheduling and execution."""
import unittest
from unittest.mock import Mock, patch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.ipc import BatchPreparationError
from nanovllm.engine.sequence import Sequence


class EngineRecoveryTests(unittest.TestCase):
    def engine(self, **settings):
        return LLM.simulated(clock=lambda: 0., advance=lambda dt: None, **settings)

    def shared_pair(self, engine):
        return [engine.add_request([1] * 512 + [tail], SamplingParams(max_tokens=1))
                for tail in (7, 8)]

    def assert_cold_batch_discarded(self, engine):
        bm = engine.scheduler.block_manager
        self.assertTrue(engine.is_finished())
        self.assertFalse(bm.used_block_ids)
        self.assertFalse(bm.hash_to_block_ids)
        self.assertFalse(bm.pending_block_ids)
        self.assertCountEqual(bm.free_block_ids, range(len(bm.blocks)))
        self.assertTrue(all(b.ref_count == 0 and b.hash == -1 and not b.token_ids for b in bm.blocks))

    def test_retry_keeps_one_batch_and_counts_it_once(self):
        engine = self.engine(num_kvcache_blocks=4)
        ids = self.shared_pair(engine)
        engine.model_runner.advance = Mock(side_effect=[RuntimeError("before compute"), None])
        with self.assertRaisesRegex(RuntimeError, "before compute"):
            engine.step()
        self.assertEqual(engine.get_metrics()["steps"], 0)
        bm = engine.scheduler.block_manager
        probe = Sequence([1] * 513)
        self.assertEqual(bm.pending_block_ids, {0, 1})
        self.assertEqual(bm.hash_to_block_ids, {bm.blocks[i].hash: {i: None} for i in (0, 1)})
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0, 1])
        with self.assertRaises(RuntimeError):
            engine.scheduler.schedule()
        self.assertEqual(engine.get_metrics()["kv_blocks_used"], 4)
        outputs, _ = engine.step()
        self.assertFalse(bm.pending_block_ids)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0, 1])
        self.assertEqual([i for i, _ in outputs], ids)
        self.assertTrue(engine.is_finished())
        stats = engine.get_metrics()
        self.assertEqual((stats["steps"], stats["scheduled_prefill_tokens"]), (1, 514))
        self.assertEqual(stats["cache"]["intra_batch_tokens"], 512)
        self.assertEqual(stats["cache"]["requests"], 2)
        self.assertEqual(stats["kv_blocks_used"], 0)
        self.assertEqual(len(engine.drain_request_metrics()), 2)
        engine.reset_scheduler()

    def test_retry_preserves_warm_and_pending_copies_until_shutdown(self):
        for retry in (False, True):
            with self.subTest(retry=retry):
                engine = self.engine(num_kvcache_blocks=4)
                one = SamplingParams(max_tokens=1)
                prefix = [1] * 512
                engine.generate([prefix], one, False)
                engine.reset_metrics()

                # Block 0 stays shared. The writer recomputes the last full
                # block for logits, and the reader uses its new copy (2).
                writer = engine.add_request(prefix, one)
                reader = engine.add_request(prefix + [7], one)
                engine.model_runner.advance = Mock(side_effect=[RuntimeError("temporary"), None])
                with self.assertRaisesRegex(RuntimeError, "temporary"):
                    engine.step()
                bm = engine.scheduler.block_manager
                expected = {bm.blocks[0].hash: {0: None}, bm.blocks[1].hash: {1: None, 2: None}}
                self.assertEqual(bm.hash_to_block_ids, expected)
                self.assertEqual(bm.pending_block_ids, {2})
                self.assertEqual([s.block_table for s in engine.scheduler.running], [[0, 2], [0, 2, 3]])
                if retry:
                    self.assertEqual(engine.step()[0], [(writer, [1]), (reader, [1])])
                    self.assertFalse(bm.pending_block_ids)
                    self.assertEqual(bm.hash_to_block_ids, expected)
                    self.assertEqual(bm.get_prefix_cached_blocks(Sequence(prefix + [8])), [0, 2])
                    stats = engine.get_metrics()["cache"]
                    self.assertEqual((stats["inter_batch_tokens"], stats["intra_batch_tokens"]), (512, 256))
                engine.exit()
                self.assert_cold_batch_discarded(engine)

    def test_retry_finishes_at_capacity_once_and_unblocks_waiter(self):
        engine = self.engine(num_kvcache_blocks=1)
        first = engine.add_request([2] * 256, SamplingParams(max_tokens=8))
        second = engine.add_request([3], SamplingParams(max_tokens=1))
        engine.model_runner.advance = Mock(side_effect=[RuntimeError("temporary"), None, None])
        with self.assertRaisesRegex(RuntimeError, "temporary"):
            engine.step()
        self.assertEqual(engine.get_metrics()["kv_capacity_requests"], 0)
        self.assertEqual(engine.step(return_finish_reason=True), ([(first, [1], "kv_capacity")], 257))
        self.assertEqual(engine.step(), ([(second, [1])], 2))
        self.assertTrue(engine.is_finished())
        stats = engine.get_metrics()
        self.assertEqual(stats["kv_capacity_requests"], 1)
        self.assertEqual(stats["kv_capacity_rate"], 0.5)
        self.assertEqual(stats["kv_blocks_used"], 0)

    def test_retry_pure_chunk_after_an_earlier_chunk(self):
        engine = self.engine(chunked_prefill=True, max_num_batched_tokens=128, max_num_seqs=1)
        engine.add_request([2] * 300, SamplingParams(max_tokens=1))
        engine.step()
        engine.model_runner.advance = Mock(side_effect=[RuntimeError("temporary"), None, None])
        with self.assertRaisesRegex(RuntimeError, "temporary"):
            engine.step()
        bm = engine.scheduler.block_manager
        probe = Sequence([2] * 300)
        self.assertEqual(bm.pending_block_ids, {0})
        self.assertEqual(bm.hash_to_block_ids, {bm.blocks[0].hash: {0: None}})
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        self.assertEqual(engine.step(), ([], 0))
        self.assertFalse(bm.pending_block_ids)
        self.assertEqual(len(bm.hash_to_block_ids), 1)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0])
        engine.step()
        stats = engine.get_metrics()
        self.assertEqual((stats["steps"], stats["scheduled_prefill_tokens"]), (3, 300))

    def test_device_batch_preparation_can_retry_without_rescheduling(self):
        engine = self.engine(num_kvcache_blocks=4)
        ids = self.shared_pair(engine)
        engine._workers = workers = Mock()
        engine.model_runner = runner = Mock()
        runner.call.side_effect = [BatchPreparationError("encoding"), ([4, 5], [0, 1]), None]
        with self.assertRaisesRegex(BatchPreparationError, "encoding"):
            engine.step()
        workers.close.assert_not_called()
        bm = engine.scheduler.block_manager
        probe = Sequence([1] * 513)
        self.assertEqual(bm.pending_block_ids, {0, 1})
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0, 1])
        self.assertEqual(engine.step()[0], list(zip(ids, [[4], [5]])))
        self.assertFalse(bm.pending_block_ids)
        self.assertEqual(bm.get_prefix_cached_blocks(probe), [0, 1])
        self.assertIs(runner.call.call_args_list[0].args[1], runner.call.call_args_list[1].args[1])
        self.assertEqual(engine.get_metrics()["steps"], 1)
        engine.exit()
        workers.close.assert_called_once_with()

    def test_close_discards_unexecuted_batch(self):
        engine = self.engine()
        self.shared_pair(engine)
        engine.model_runner.advance = Mock(side_effect=RuntimeError("temporary"))
        with self.assertRaises(RuntimeError):
            engine.step()
        engine.exit()
        engine.exit()
        self.assert_cold_batch_discarded(engine)
        with self.assertRaises(RuntimeError):
            engine.add_request([1], SamplingParams())

    def test_schedule_failure_discards_blocks_reserved_by_waiting_request(self):
        engine = self.engine(num_kvcache_blocks=4)
        self.shared_pair(engine)
        bm = engine.scheduler.block_manager
        allocate = bm.allocate

        def fail_after_reservation(*args, **kwargs):
            allocate(*args, **kwargs)
            # The writer is still in waiting, before schedule() records the batch.
            self.assertEqual(bm.pending_block_ids, {0, 1})
            self.assertEqual(bm.hash_to_block_ids, {bm.blocks[i].hash: {i: None} for i in (0, 1)})
            raise RuntimeError("interrupted admission")

        with patch.object(bm, "allocate", side_effect=fail_after_reservation):
            with self.assertRaisesRegex(RuntimeError, "interrupted admission"):
                engine.step()
        self.assert_cold_batch_discarded(engine)
        self.assertEqual(engine.get_metrics()["cancelled_requests"], 2)
        with self.assertRaises(RuntimeError):
            engine.step()

    def test_new_submissions_cannot_consume_outputs_from_interrupted_generate(self):
        engine = self.engine()
        engine.model_runner.advance = Mock(side_effect=[RuntimeError("temporary"), None, None, None])
        with self.assertRaisesRegex(RuntimeError, "temporary"):
            engine.generate([[1]], SamplingParams(max_tokens=2), False)
        for before_retry in (True, False):
            with self.subTest(before_retry=before_retry):
                with self.assertRaisesRegex(RuntimeError, "step"):
                    engine.generate([[2]], SamplingParams(max_tokens=1), False)
                with self.assertRaisesRegex(RuntimeError, "step"):
                    engine.add_request([2], SamplingParams(max_tokens=1))
                outputs, _ = engine.step()
                self.assertEqual(len(outputs), 0 if before_retry else 1)
        self.assertEqual(engine.get_metrics()["accepted_requests"], 1)
        self.assertEqual(len(engine.generate([[2]], SamplingParams(max_tokens=1), False)), 1)

    def test_invalid_result_or_uncertain_dispatch_stops_and_releases(self):
        for invalid in (False, True):
            with self.subTest(invalid_result=invalid):
                engine = self.engine()
                self.shared_pair(engine)
                engine._workers = workers = Mock()
                engine.model_runner = runner = Mock()
                if invalid:
                    runner.call.return_value = ([1], [0])
                else:
                    runner.call.side_effect = BrokenPipeError("partial dispatch")
                with self.assertRaises(ValueError if invalid else BrokenPipeError):
                    engine.step()
                workers.close.assert_called_once_with(terminate=True)
                runner.exit.assert_called_once()
                self.assert_cold_batch_discarded(engine)
                self.assertEqual(engine.get_metrics()["output_tokens"], 0)
                self.assertEqual(engine.get_metrics()["cancelled_requests"], 2)
                with self.assertRaises(RuntimeError):
                    engine.step()
                with self.assertRaises(RuntimeError):
                    engine.add_request([2], SamplingParams())
                with self.assertRaises(RuntimeError):
                    engine.generate([[2]], SamplingParams(), False)
                engine.exit()
                self.assertEqual(runner.call.call_count, 1)

    def test_recompute_evicted_prefix_without_stranding_following_requests(self):
        engine = self.engine(max_num_batched_tokens=258, max_model_len=258, num_kvcache_blocks=2, max_num_seqs=1)
        one = SamplingParams(max_tokens=1)
        engine.generate([[5] * 256], one, False)
        # Two unrelated blocks evict the only copy before its queued consumer runs.
        engine.add_request([6] * 256, one)
        engine.add_request([7] * 256, one)
        expired = engine.add_request([5] * 256 + [8], one)
        last = engine.add_request([9], one)
        engine.step()
        engine.step()
        self.assertEqual(engine.step()[0], [(expired, [1])])
        self.assertEqual(engine.get_metrics()["last_step"]["prefill_tokens"], 257)
        self.assertEqual(engine.step()[0], [(last, [1])])
        self.assertTrue(engine.is_finished())
        self.assertFalse(engine._metrics.pending)
        self.assertEqual(engine.get_metrics()["cancelled_requests"], 0)

    def test_nonmatching_decode_does_not_cancel_remaining_generate_prompts(self):
        engine = self.engine(max_num_batched_tokens=258, max_model_len=258, max_num_seqs=3, num_kvcache_blocks=2)
        one = SamplingParams(max_tokens=1)
        # The first request emits a 1, not the 9 needed by the second.
        results = engine.generate([[2] * 255, [2] * 255 + [9, 3], [8]],
                                  [SamplingParams(max_tokens=2), one, one], False)
        self.assertEqual([result["token_ids"] for result in results], [[1, 1], [1], [1]])
        self.assertEqual(engine.get_metrics()["scheduled_prefill_tokens"], 513)
        self.assertTrue(engine.is_finished())
        self.assertFalse(engine._metrics.pending)
        self.assertEqual(engine.get_metrics()["cancelled_requests"], 0)
        self.assertEqual(len(engine.generate([[1]], one, False)), 1)

    def test_failed_submission_keeps_existing_work_and_allows_more(self):
        engine = self.engine(max_model_len=257)
        params = SamplingParams(max_tokens=1)
        first = engine.add_request([3], params)
        before = engine.get_metrics()
        with self.assertRaisesRegex(ValueError, "max_model_len"):
            engine.generate([[1] * 256, [1] * 257, [2]], params, False)
        self.assertEqual(engine.get_metrics(), before)
        self.assertEqual(list(engine._metrics.pending), [first])
        last = engine.add_request([4], params)
        self.assertEqual(engine.step()[0], [(first, [1]), (last, [1])])
        self.assertTrue(engine.is_finished())

    def test_empty_submission_does_not_consume_a_waiters_output(self):
        engine = self.engine()
        params = SamplingParams(max_tokens=1)
        first = engine.add_request([3], params)
        before = engine.get_metrics()
        self.assertEqual(engine.generate([], params, False), [])
        self.assertEqual(engine.generate([], [], False), [])
        self.assertEqual(engine.get_metrics(), before)
        self.assertEqual(engine.step()[0], [(first, [1])])

    def test_progress_import_failure_leaves_no_requests(self):
        engine = self.engine()
        with patch.dict("sys.modules", {"tqdm.auto": None}), self.assertRaises(ImportError):
            engine.generate([[1]], SamplingParams(max_tokens=1))
        self.assertTrue(engine.is_finished())
        self.assertEqual(engine.get_metrics()["accepted_requests"], 0)

    def test_startup_error_survives_cleanup_error(self):
        torch, transformers, runner = Mock(), Mock(), Mock()
        transformers.AutoConfig.from_pretrained.return_value.max_position_embeddings = 1024
        torch.cuda.device_count.return_value = 2
        with patch.dict("sys.modules", {"torch": torch, "transformers": transformers,
                                       "nanovllm.engine.model_runner": runner}), \
                patch("nanovllm.engine.llm_engine.WorkerGroup") as group, \
                patch("nanovllm.engine.llm_engine.Scheduler", side_effect=RuntimeError("bad config")):
            group.return_value.start.return_value.call.side_effect = OSError("cleanup failed")
            with self.assertRaisesRegex(RuntimeError, "bad config"):
                LLM(".", tensor_parallel_size=2)
            group.return_value.close.assert_called_once()

    def test_generate_can_use_an_earlier_prompt_in_the_same_submission(self):
        engine = self.engine(max_num_batched_tokens=258, max_model_len=258, max_num_seqs=2)
        engine.generate([[1] * 256, [1] * 257], SamplingParams(max_tokens=1), False)
        self.assertEqual(engine.get_metrics()["scheduled_prefill_tokens"], 257)
        self.assertEqual(engine.get_metrics()["cache"]["intra_batch_tokens"], 256)
