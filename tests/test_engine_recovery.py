"""CPU-only failure injection at the boundary between scheduling and execution."""
import unittest
from unittest.mock import Mock, patch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.ipc import BatchPreparationError


class EngineRecoveryTests(unittest.TestCase):
    def engine(self, **settings):
        return LLM.simulated(clock=lambda: 0., advance=lambda dt: None, **settings)

    def shared_pair(self, engine):
        for tail in (7, 8):
            engine.add_request([1] * 512 + [tail], SamplingParams(max_tokens=1))

    def assert_engine_failed(self, engine):
        bm = engine.scheduler.block_manager
        self.assertIsNone(engine.model_runner)
        self.assertTrue(engine.is_finished())
        self.assertFalse(engine.scheduler._inflight)
        self.assertFalse(engine._metrics.pending)
        self.assertFalse(bm.used_block_ids)
        self.assertFalse(bm.hash_to_block_ids)
        self.assertFalse(bm.pending_block_ids)
        self.assertCountEqual(bm.free_block_ids, range(len(bm.blocks)))
        self.assertTrue(all(b.ref_count == 0 and b.hash == -1 and not b.token_ids for b in bm.blocks))
        with self.assertRaisesRegex(RuntimeError, "must be recreated"):
            engine.step()
        with self.assertRaisesRegex(RuntimeError, "must be recreated"):
            engine.add_request([2], SamplingParams())
        with self.assertRaisesRegex(RuntimeError, "must be recreated"):
            engine.generate([[2]], SamplingParams(), False)
        with self.assertRaisesRegex(RuntimeError, "open, idle engine"):
            engine.reset_scheduler()

    def test_simulation_failure_cancels_shared_batch(self):
        engine = self.engine(num_kvcache_blocks=4)
        self.shared_pair(engine)
        engine.model_runner.advance = advance = Mock(side_effect=RuntimeError("before compute"))
        with self.assertRaisesRegex(RuntimeError, "before compute"):
            engine.step()
        self.assert_engine_failed(engine)
        advance.assert_called_once()
        stats = engine.get_metrics()
        self.assertEqual((stats["steps"], stats["scheduled_prefill_tokens"]), (0, 0))
        self.assertEqual(stats["cache"]["intra_batch_tokens"], 512)
        self.assertEqual(stats["cache"]["requests"], 2)
        self.assertEqual(stats["cancelled_requests"], 2)
        self.assertEqual(engine.drain_request_metrics(), [])

    def test_failure_discards_warm_and_pending_copies(self):
        engine = self.engine(num_kvcache_blocks=4)
        one = SamplingParams(max_tokens=1)
        prefix = [1] * 512
        engine.generate([prefix], one, False)
        engine.reset_metrics()
        engine.add_request(prefix, one)
        engine.add_request(prefix + [7], one)

        def fail_before_compute(dt):
            # The reader shares the writer's new copy (2) while the old copy (1) is idle.
            bm = engine.scheduler.block_manager
            self.assertEqual(bm.hash_to_block_ids[bm.blocks[1].hash], {1: None, 2: None})
            self.assertEqual(bm.pending_block_ids, {2})
            self.assertEqual([s.block_table for s in engine.scheduler.running], [[0, 2], [0, 2, 3]])
            raise RuntimeError("before compute")

        engine.model_runner.advance = fail_before_compute
        with self.assertRaisesRegex(RuntimeError, "before compute"):
            engine.step()
        self.assert_engine_failed(engine)
        stats = engine.get_metrics()["cache"]
        self.assertEqual((stats["inter_batch_tokens"], stats["intra_batch_tokens"]), (512, 256))

    def test_failure_at_capacity_cancels_running_request_and_waiter(self):
        engine = self.engine(num_kvcache_blocks=1)
        engine.add_request([2] * 256, SamplingParams(max_tokens=8))
        engine.add_request([3], SamplingParams(max_tokens=1))
        engine.model_runner.advance = Mock(side_effect=RuntimeError("execution failed"))
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            engine.step(return_finish_reason=True)
        self.assert_engine_failed(engine)
        stats = engine.get_metrics()
        self.assertEqual((stats["completed_requests"], stats["cancelled_requests"]), (0, 2))
        self.assertEqual(stats["kv_capacity_requests"], 0)

    def test_failed_prefill_chunk_preserves_earlier_work_only(self):
        engine = self.engine(chunked_prefill=True, max_num_batched_tokens=128, max_num_seqs=1)
        engine.add_request([2] * 300, SamplingParams(max_tokens=1))
        self.assertEqual(engine.step(), ([], 0))
        engine.model_runner.advance = Mock(side_effect=RuntimeError("second chunk"))
        with self.assertRaisesRegex(RuntimeError, "second chunk"):
            engine.step()
        self.assert_engine_failed(engine)
        stats = engine.get_metrics()
        self.assertEqual((stats["steps"], stats["scheduled_prefill_tokens"]), (1, 128))
        self.assertEqual(stats["output_tokens"], 0)

    def test_failure_keeps_completed_records_and_cancels_only_unfinished_requests(self):
        engine = self.engine(max_num_seqs=1)
        one = SamplingParams(max_tokens=1)
        first = engine.add_request([1], one)
        engine.add_request([2], one)
        engine.add_request([3], one)
        self.assertEqual(engine.step()[0], [(first, [1])])
        engine.model_runner.advance = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            engine.step()
        self.assert_engine_failed(engine)
        stats = engine.get_metrics()
        self.assertEqual(stats["accepted_requests"], 3)
        self.assertEqual((stats["completed_requests"], stats["cancelled_requests"]), (1, 2))
        self.assertEqual([row["request_id"] for row in engine.drain_request_metrics()], [first])

    def test_device_preparation_failure_closes_workers_once(self):
        engine = self.engine(num_kvcache_blocks=4)
        self.shared_pair(engine)
        engine._workers = workers = Mock()
        engine.model_runner = runner = Mock()
        runner.call.side_effect = BatchPreparationError("encoding")
        with self.assertRaisesRegex(BatchPreparationError, "encoding"):
            engine.step()
        self.assert_engine_failed(engine)
        self.assertEqual(engine.get_metrics()["steps"], 0)
        self.assertEqual(engine.get_metrics()["cancelled_requests"], 2)
        engine.exit()
        engine.exit()
        runner.call.assert_called_once()
        workers.close.assert_called_once_with(terminate=True)
        runner.exit.assert_called_once_with()

    def test_execution_error_survives_cleanup_error(self):
        engine = self.engine()
        self.shared_pair(engine)
        engine._workers = Mock()
        engine.model_runner = runner = Mock()
        failure = RuntimeError("forward failed")
        runner.call.side_effect = failure
        runner.exit.side_effect = OSError("teardown failed")
        with self.assertRaises(RuntimeError) as caught:
            engine.step()
        self.assertIs(caught.exception, failure)
        self.assert_engine_failed(engine)
        with self.assertRaisesRegex(RuntimeError, "forward failed.*teardown failed"):
            engine.step()

    def test_metric_failure_during_generate_requires_a_new_engine(self):
        for method, counted_steps in (("scheduled", 0), ("processed", 1)):
            with self.subTest(method=method):
                engine = self.engine(num_kvcache_blocks=1)
                with patch.object(engine._metrics, method, side_effect=RuntimeError("metrics failed")):
                    with self.assertRaisesRegex(RuntimeError, "metrics failed"):
                        engine.generate([[1]], SamplingParams(max_tokens=2), False)
                self.assert_engine_failed(engine)
                stats = engine.get_metrics()
                self.assertEqual(stats["steps"], counted_steps)
                self.assertEqual(stats["cancelled_requests"], 1)

    def test_clock_error_before_and_after_scheduling(self):
        engine = self.engine()
        one = SamplingParams(max_tokens=1)
        first = engine.add_request([1], one)
        with patch.object(engine, "_clock", side_effect=RuntimeError("start time")):
            with self.assertRaisesRegex(RuntimeError, "start time"):
                engine.step()
        self.assertEqual(engine.step()[0], [(first, [1])])

        engine.add_request([2], one)
        with patch.object(engine, "_clock", side_effect=[0., RuntimeError("finish time")]):
            with self.assertRaisesRegex(RuntimeError, "finish time"):
                engine.step()
        self.assert_engine_failed(engine)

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
        self.assert_engine_failed(engine)
        self.assertEqual(engine.get_metrics()["cancelled_requests"], 2)

    def test_generate_leaves_manual_requests_for_step(self):
        engine = self.engine()
        one = SamplingParams(max_tokens=1)
        first = engine.add_request([42], SamplingParams(max_tokens=2))
        with self.assertRaisesRegex(RuntimeError, "step"):
            engine.generate([[12]], one, False)
        self.assertEqual(engine.step(), ([], 0))
        second = engine.add_request([13], one)
        with self.assertRaisesRegex(RuntimeError, "step"):
            engine.generate([[12]], one, False)
        outputs, _ = engine.step()
        self.assertEqual(dict(outputs), {first: [1, 1], second: [1]})
        self.assertEqual(len(engine.generate([[12]], one, False)), 1)

    def test_new_submissions_cannot_consume_outputs_from_interrupted_generate(self):
        engine = self.engine()
        # Interrupt generate() between two successful steps, with one token left.
        progress = Mock()
        progress.tqdm.return_value.set_postfix.side_effect = RuntimeError("progress failed")
        with patch.dict("sys.modules", {"tqdm.auto": progress}):
            with self.assertRaisesRegex(RuntimeError, "progress failed"):
                engine.generate([[1]], SamplingParams(max_tokens=2))
        progress.tqdm.return_value.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "Drain"):
            engine.generate([[2]], SamplingParams(max_tokens=1), False)
        with self.assertRaisesRegex(RuntimeError, "Drain"):
            engine.add_request([2], SamplingParams(max_tokens=1))
        outputs, _ = engine.step()
        self.assertEqual([tokens for _, tokens in outputs], [[1, 1]])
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
                self.assert_engine_failed(engine)
                stats = engine.get_metrics()
                # An invalid result reaches postprocess after the step was counted.
                self.assertEqual(stats["steps"], int(invalid))
                self.assertEqual(stats["output_tokens"], 0)
                self.assertEqual(stats["cancelled_requests"], 2)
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
