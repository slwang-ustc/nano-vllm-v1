"""Trial boundaries and mixed workload checks without model loading or device access."""
from contextlib import ExitStack
from copy import copy
import sys
import unittest
from unittest.mock import call, patch

from benchmarks.cli import parse_args
from benchmarks import runner
from benchmarks.workload import Request, build_workload
from nanovllm import LLM, SamplingParams


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, dict(torch=None, triton=None, transformers=None, flash_attn=None)))
        probe = stack.enter_context(patch("benchmarks.gpu_monitor.subprocess.check_output",
                                          side_effect=AssertionError("unexpected device probe")))
        self.addCleanup(probe.assert_not_called)

    def test_completion_order_uses_the_original_workload_index(self):
        clock = runner.SimulationClock()
        engine = LLM.simulated(clock=clock, advance=clock.advance)
        self.addCleanup(engine.exit)
        params = [SamplingParams(max_tokens=n) for n in (3, 1, 2)]
        _, rows = runner.measure(engine, [[1], [2, 2], [3]], params, [0, 0, 0], clock, clock.advance,
                                 profiles=["slow", "fast", "middle"])
        self.assertEqual([r["workload_index"] for r in rows], [1, 2, 0])
        self.assertEqual([r["profile"] for r in rows], ["fast", "middle", "slow"])
        self.assertEqual([r["output_tokens"] for r in rows], [1, 2, 3])
        self.assertIsNone(rows[0]["tpot_ms"])
        with self.assertRaises(ValueError):
            runner.measure(engine, [[1], [2]], params, [0, 0], clock, clock.advance)
        self.assertTrue(engine.is_finished())

    def test_reset_scheduler_requires_idle_and_preserves_effective_limits(self):
        args = parse_args(["--simulate", "--max-num-seqs", "5", "--max-num-batched-tokens", "128",
                           "--num-kvcache-blocks", "7", "--chunked-prefill"])
        with runner.engine_session(args) as (engine, clock, wait):
            engine.add_request([1] * 513, SamplingParams(max_tokens=1))
            with self.assertRaises(RuntimeError):
                engine.reset_scheduler()
            while not engine.is_finished():
                engine.step()
            previous = engine.model_runner
            engine.reset_scheduler(adaptive_batching=True, dynamic_chunked_prefill=True)
            self.assertIs(engine.model_runner, previous)
            self.assertEqual(engine.get_metrics()["kv_blocks_total"], 7)
            self.assertEqual(engine.get_metrics()["steps"], 0)
            self.assertEqual(engine.drain_request_metrics(), [])
            self.assertEqual(engine.scheduler.max_num_seqs, 5)
            self.assertEqual(engine.scheduler.max_num_batched_tokens, 128)
            self.assertTrue(engine.scheduler.dynamic_chunked_prefill)
            self.assertTrue(engine.scheduler.adaptive_batching)
        with self.assertRaises(RuntimeError):
            engine.reset_scheduler()

    def test_trial_checks_actual_limits_for_both_workloads_before_warmup(self):
        # One request selects only 511:2. Two requests also select 512:2.
        for offline in (False, True):
            args = parse_args(["--simulate", "--length-mix", "511:2:1", "512:2:1"], offline=offline)
            for blocks, limit, reason in ((1, 514, "KV cache"), (2, 513, "max_model_len")):
                clock = runner.SimulationClock()
                # The simulated runner always samples 1. Benchmarks must ignore EOS.
                engine = LLM.simulated(clock=clock, advance=clock.advance, max_model_len=limit, eos=1,
                                       num_kvcache_blocks=blocks, kvcache_block_size=512)
                self.addCleanup(engine.exit)
                for count, warmup in ((2, 1), (1, 2), (2, 0)):
                    args.num_requests, args.warmup_requests = count, warmup
                    with self.subTest(offline=offline, limit=limit, count=count, warmup=warmup):
                        with self.assertRaisesRegex(ValueError, reason):
                            runner.run_workload(engine, args, clock, clock.advance)
                        self.assertEqual(clock(), 0)
                        self.assertEqual(engine.get_metrics()["accepted_requests"], 0)
                args.num_requests = args.warmup_requests = 1
                report = runner.run_workload(engine, args, clock, clock.advance)
                self.assertEqual(report["summary"]["output_tokens"], 2)

    def test_measure_preflights_late_arrivals_before_any_submission(self):
        clock = runner.SimulationClock()
        engine = LLM.simulated(clock=clock, advance=clock.advance, num_kvcache_blocks=1)
        self.addCleanup(engine.exit)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            runner.measure(engine, [[1], [2] * 256], SamplingParams(max_tokens=2, ignore_eos=True),
                           [0, 1], clock, clock.advance)
        self.assertEqual(clock(), 0)
        self.assertEqual(engine.get_metrics()["accepted_requests"], 0)

    def test_cold_after_identical_warmup_and_on_reuse_without_warmup(self):
        args = parse_args(["--simulate", "--warmup-requests", "1", "--num-requests", "1",
                           "--chunked-prefill", "--max-num-batched-tokens", "128", "--max-num-seqs", "1"])
        identical = [Request([4] * 513, 1, 0.0, "513:1")]
        with runner.engine_session(args) as (engine, clock, wait), \
                patch.object(runner, "build_workload", return_value=identical) as builder:
            first = runner.run_workload(engine, args, clock, wait)
            no_warmup = copy(args)
            no_warmup.warmup_requests = 0
            second = runner.run_workload(engine, no_warmup, clock, wait)
            self.assertEqual(builder.call_count, 3)
        self.assertEqual(first["warmup"]["requests"], 1)
        self.assertGreater(first["warmup"]["elapsed_s"], 0)
        self.assertEqual(second["warmup"]["elapsed_s"], 0)
        for report in (first, second):
            self.assertEqual(report["system"]["accepted_requests"], 1)
            self.assertEqual(report["system"]["scheduled_prefill_tokens"], 513)
            self.assertEqual(report["requests"][0]["cached_tokens"], 0)
            self.assertEqual(report["system"]["steps"], 5)
        self.assertEqual(first["summary"], second["summary"])
        self.assertEqual(first["workload_fingerprint"], second["workload_fingerprint"])

    def test_switch_policies_and_replay_identical_mixed_inputs(self):
        args = parse_args(["--simulate", "--warmup-requests", "3", "--num-requests", "6",
                           "--length-mix", "3:1:1", "257:4:2", "--max-num-batched-tokens", "128",
                           "--chunked-prefill", "--max-num-seqs", "8", "--request-rate", "1000", "--record-steps"])
        expected = build_workload(args)
        with runner.engine_session(args) as (engine, clock, wait):
            trials = []
            for enabled in (False, True, False):
                case = copy(args)
                case.adaptive_batching = case.dynamic_chunked_prefill = enabled
                report = runner.run_workload(engine, case, clock, wait)
                self.assertEqual(engine.scheduler.adaptive_batching, enabled)
                self.assertEqual(engine.scheduler.dynamic_chunked_prefill, enabled)
                self.assertEqual(report["profiles"]["3:1"]["completed_requests"], 2)
                self.assertEqual(report["profiles"]["257:4"]["completed_requests"], 4)
                self.assertEqual(report["summary"]["output_tokens"], 18)
                self.assertEqual(report["summary"]["prompt_tokens"], 1034)
                self.assertEqual(report["gpu_samples"], [])
                for row in report["requests"]:
                    request = expected[row["workload_index"]]
                    self.assertEqual(row["profile"], request.profile)
                    self.assertEqual(row["arrival_s"], request.arrival_s)
                    self.assertEqual(row["output_tokens"], request.output_len)
                trials.append(report)
        self.assertEqual(len({r["workload_fingerprint"] for r in trials}), 1)
        self.assertEqual(trials[0]["step_trace"], trials[-1]["step_trace"])
        self.assertEqual(trials[0]["summary"], trials[-1]["summary"])

    def test_real_session_seeds_and_exits_on_error_without_loading_a_model(self):
        args = parse_args(["--model", "mock", "--gpu-memory-utilization", "0.55", "--warmup-requests", "1",
                           "--num-requests", "1", "--request-rate", "0", "--random-output-len", "1"])
        clock = runner.SimulationClock()
        fake = LLM.simulated(clock=clock, advance=clock.advance)
        with patch("nanovllm.LLM", return_value=fake) as construct, patch.object(runner, "seed_sampler") as seed:
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with runner.engine_session(args) as (engine, _, _):
                    runner.run_workload(engine, args, clock, clock.advance)
                    raise RuntimeError("abort")
            self.assertEqual(construct.call_args.kwargs["gpu_memory_utilization"], 0.55)
            self.assertEqual(seed.call_args_list, [call(args.seed)] * 3)
        self.assertIsNone(fake.model_runner)

    def test_dry_run_or_matrix_cannot_open_a_single_trial(self):
        for flags, reason in [(["--dry-run"], "dry run"), (["--repeat", "2"], "matrix")]:
            args = parse_args(["--model", "unused", *flags])
            with self.subTest(flags=flags), patch("nanovllm.LLM") as construct, self.assertRaisesRegex(ValueError, reason):
                runner.benchmark(args)
            construct.assert_not_called()
