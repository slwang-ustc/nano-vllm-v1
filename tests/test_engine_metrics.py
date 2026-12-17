import json
import unittest
from unittest.mock import Mock, patch

from nanovllm import LLM, SamplingParams


class EngineMetricsTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0

    def advance(self, dt):
        self.now += dt

    def engine(self, **settings):
        return LLM.simulated(clock=lambda: self.now, advance=self.advance, **settings)

    def finish(self, engine):
        for _ in range(100):
            if engine.is_finished():
                return engine.drain_request_metrics()
            engine.step()
        self.fail("Engine did not finish")

    def test_chunked_latency_and_queue(self):
        engine = self.engine(chunked_prefill=True, max_num_batched_tokens=128, max_num_seqs=1)
        self.advance(0.005)  # emulate a request that arrived during the previous step
        first = engine.add_request([1] * 300, SamplingParams(max_tokens=3), arrival_time=0)
        second = engine.add_request([2], SamplingParams(max_tokens=1))
        with self.assertRaises(RuntimeError):
            engine.reset_metrics()
        for _ in range(2):
            self.assertEqual(engine.step(), ([], 0))
            self.assertEqual(engine.get_metrics()["output_tokens"], 0)
            self.assertEqual(engine.drain_request_metrics(), [])
        a, b = self.finish(engine)
        self.assertEqual((a["request_id"], b["request_id"]), (first, second))
        # Simulated cost: 1 ms per step + 0.01 ms per scheduled token.
        self.assertAlmostEqual(a["queue_ms"], 5)
        self.assertAlmostEqual(a["prefill_ms"], 6)
        self.assertAlmostEqual(a["ttft_ms"], 11)
        self.assertAlmostEqual(a["tpot_ms"], 1.01)
        self.assertEqual(len(a["itl_ms"]), 2)
        self.assertAlmostEqual(sum(a["itl_ms"]), a["decode_ms"])
        self.assertAlmostEqual(a["latency_ms"], 13.02)
        self.assertAlmostEqual(b["queue_ms"], 8.02)
        self.assertIsNone(b["tpot_ms"])
        self.assertEqual(b["itl_ms"], [])
        self.assertEqual(engine.drain_request_metrics(), [])
        stats = engine.get_metrics()
        self.assertEqual(stats["peak_waiting"], 2)
        self.assertEqual(stats["peak_running"], 1)
        self.assertEqual(stats["kv_blocks_used"], 0)
        self.assertGreater(stats["peak_kv_usage"], 0)
        self.assertEqual(stats["scheduled_prefill_tokens"], 301)
        self.assertEqual(stats["scheduled_decode_tokens"], 2)
        self.assertEqual(stats["steps"], 6)
        self.assertAlmostEqual(stats["total_tokens_per_s"], 305 / self.now)
        self.assertAlmostEqual(stats["output_tokens_per_s"], 4 / self.now)
        self.assertAlmostEqual(stats["requests_per_s"], 2 / self.now)
        json.dumps([stats, a, b], allow_nan=False)

    def test_reset_preserves_prefix_but_not_counters(self):
        engine = self.engine(dynamic_chunked_prefill=True, max_num_batched_tokens=128)
        tokens = list(range(513))
        sp = SamplingParams(max_tokens=1)
        self.assertEqual(engine.generate([tokens], sp, False), [{"text": "", "token_ids": [1]}])
        self.assertEqual(engine.get_metrics()["cache"]["cached_tokens"], 0)
        engine.reset_metrics()
        self.assertEqual(engine.drain_request_metrics(), [])
        self.assertEqual(engine.get_metrics()["cache"]["requests"], 0)
        self.assertEqual(engine.get_metrics()["steps"], 0)
        engine.add_request(tokens, sp)
        row, = self.finish(engine)
        self.assertEqual(row["cached_tokens"], 512)
        stats = engine.get_metrics()
        self.assertEqual(stats["scheduled_prefill_tokens"], 1)
        self.assertAlmostEqual(stats["cache"]["token_hit_rate"], 512 / 513)
        self.assertEqual(stats["cache"]["request_hit_rate"], 1)
        self.assertEqual(stats["prompt_tokens"], 513)
        self.assertEqual(stats["completed_requests"], 1)

    def test_disabled_detail_still_counts_outputs(self):
        engine = self.engine(enable_metrics=False, max_model_len=5)
        engine.add_request([5, 4, 3], SamplingParams(max_tokens=10))
        self.assertEqual(self.finish(engine), [])
        self.assertEqual(engine.get_metrics()["output_tokens"], 2)
        self.assertEqual(engine.get_metrics()["completed_requests"], 1)
        engine.exit()
        engine.exit()

    def test_invalid_request_does_not_pollute_metrics(self):
        engine = self.engine(max_num_batched_tokens=3)
        for prompt in ([], [1, 2, 3, 4], "text"):
            with self.assertRaises(ValueError):
                engine.add_request(prompt, SamplingParams())
        with self.assertRaises(ValueError):
            engine.generate([[1], [1]], [SamplingParams()], False)
        with self.assertRaises(ValueError):
            engine.generate([[1], [1, 2, 3, 4]], SamplingParams(), False)
        for invalid in (float("nan"), float("inf"), 0.1):
            with self.assertRaises(ValueError):
                engine.add_request([1], SamplingParams(), arrival_time=invalid)
        self.assertEqual(engine.get_metrics()["accepted_requests"], 0)
        self.assertTrue(engine.is_finished())

    def test_tp_preflight_and_cleanup_with_fake_devices(self):
        torch, transformers, runner = Mock(), Mock(), Mock()
        transformers.AutoConfig.from_pretrained.return_value.max_position_embeddings = 1024
        torch.cuda.device_count.return_value = 1
        with patch.dict("sys.modules", {"torch": torch, "transformers": transformers,
                                       "nanovllm.engine.model_runner": runner}), \
                patch("nanovllm.engine.llm_engine.get_context") as get_context:
            with self.assertRaisesRegex(ValueError, "visible GPUs"):
                LLM(".", tensor_parallel_size=2)
            get_context.assert_not_called()
            runner.ModelRunner.assert_not_called()

            torch.cuda.device_count.return_value = 2
            ctx = get_context.return_value
            reader, writer = Mock(), Mock()
            ctx.Pipe.return_value = (reader, writer)
            worker = ctx.Process.return_value
            worker.is_alive.return_value = False
            with patch("nanovllm.engine.llm_engine.Scheduler", side_effect=RuntimeError("bad config")):
                with self.assertRaisesRegex(RuntimeError, "bad config"):
                    LLM(".", tensor_parallel_size=2)
            reader.close.assert_called_once()
            writer.close.assert_called_once()
            runner.ModelRunner.return_value.call.assert_called_once_with("exit")
            worker.join.assert_called_once()
            worker.close.assert_called_once()

    def test_preemptions_do_not_restart_latency_or_double_count(self):
        engine = self.engine(chunked_prefill=True, num_kvcache_blocks=2, max_num_seqs=2)
        for i in [1, 2]:
            engine.add_request([i] * 256, SamplingParams(max_tokens=3))
        rows = self.finish(engine)
        stats = engine.get_metrics()
        self.assertGreater(stats["preemptions"], 0)
        self.assertEqual(stats["preemptions"], sum(r["preemptions"] for r in rows))
        self.assertEqual(stats["cache"]["requests"], 2)
        self.assertEqual(stats["cache"]["cached_tokens"], 0)
        self.assertEqual(stats["cache"]["prompt_tokens"], 512)
        self.assertEqual(stats["output_tokens"], 6)
        self.assertEqual(stats["kv_blocks_used"], 0)
        for row in rows:
            self.assertEqual(len(row["itl_ms"]), 2)
            self.assertAlmostEqual(row["ttft_ms"], 1 + 512 * 0.01)
            self.assertAlmostEqual(row["latency_ms"], row["ttft_ms"] + sum(row["itl_ms"]))


if __name__ == "__main__":
    unittest.main()
