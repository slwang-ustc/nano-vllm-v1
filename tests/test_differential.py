"""Test the comparison gate itself without requiring Git history or a GPU."""
import subprocess
import unittest
from unittest.mock import patch

from tests.differential import reference, scheduler
from tests.differential.__main__ import main
from tests.differential.state_checks import run_state_checks


class DifferentialTests(unittest.TestCase):
    def test_restored_prefix_after_original_scheduler_assertion(self):
        # 357860a cannot complete this case. Reusing block 8 for a partial
        # chunk must expose the older middle copy in block 5 on the next step.
        config, requests = scheduler.static(2976)
        classes = (scheduler.Scheduler, scheduler.Sequence, scheduler.SamplingParams)
        steps = scheduler.trace(classes, config, requests, echo=False)
        self.assertEqual(steps[3].rows[1], (5, 768, 256, (3, 5, 6, 7)))
        self.assertEqual(steps[4].rows[1], (5, 1024, 1, (3, 5, 6, 7, 8)))
        self.assertEqual(sum(row[2] for step in steps for row in step.rows), 2359)

    def test_trace_records_actual_preemption_victim(self):
        config = scheduler._config(2, 2, 512, chunked=True)
        requests = [scheduler.Request(0, 256, 3, token) for token in (7, 8)]
        classes = (scheduler.Scheduler, scheduler.Sequence, scheduler.SamplingParams)
        steps = scheduler.trace(classes, config, requests, echo=True)
        self.assertEqual([(s.tick, s.preempted) for s in steps if s.preempted], [(1, [1])])

    def test_step_changes_fail_even_if_token_totals_match(self):
        expected = scheduler.Step(0, [(0, 256, 1, (0, 2))], [0], [])
        for actual in (
            expected._replace(rows=[(0, 256, 1, (1, 2))]),
            expected._replace(sample_indices=[]),
            expected._replace(preempted=[1]),
        ):
            with self.subTest(actual=actual), patch.object(scheduler, "load_reference", return_value=None), \
                    patch.object(scheduler, "trace", side_effect=[[expected], [actual], [expected]]):
                with self.assertRaisesRegex(AssertionError, "--suite static --seed 5"):
                    scheduler.run_comparisons("static", [5])

    def test_restored_copy_requires_the_entire_corrected_trace(self):
        old = scheduler.Step(0, [(0, 256, 513, (0, 3, 2, 1))], [0], [])
        restored = old._replace(rows=[(0, 768, 1, (0, 1, 2, 3))])
        tail = scheduler.Step(1, [(0, 769, 1, (0, 1, 2, 3))], [0], [])
        expected = [restored, tail]
        for result in (expected, [old, tail], [restored, tail._replace(preempted=[1])], [restored]):
            with self.subTest(result=result), patch.object(
                scheduler, "trace", side_effect=[[old, tail], result, expected]
            ) as trace:
                if result == expected:
                    self.assertEqual(scheduler.compare(None, "static", 421), "restored_copy")
                else:
                    with self.assertRaises(AssertionError):
                        scheduler.compare(None, "static", 421)
                self.assertTrue(trace.call_args.kwargs["restore_copies"])

    def test_previously_completed_request_cannot_be_rejected(self):
        with patch.object(scheduler, "trace", side_effect=[[], ValueError("KV cache")]):
            with self.assertRaisesRegex(ValueError, "KV cache"):
                scheduler.compare(None, "static", 0)

    def test_capacity_truncation_requires_a_failed_reference(self):
        # Seed 552 fills a single 256-token block and requests eight samples.
        with patch.object(scheduler, "_reference_trace", return_value=None):
            self.assertEqual(scheduler.compare(None, "static", 552), "truncated_capacity")
        with patch.object(scheduler, "_reference_trace", return_value=[]):
            with self.assertRaisesRegex(AssertionError, "previously completed requests truncated"):
                scheduler.compare(None, "static", 552)

    def test_capacity_truncation_requires_the_observed_reason(self):
        postprocess = scheduler.Scheduler.postprocess

        def mislabel(engine, batch, outputs, indices):
            postprocess(engine, batch, outputs, indices)
            batch[0].finish_reason = "max_tokens"

        with patch.object(scheduler, "_reference_trace", return_value=None), \
                patch.object(scheduler.Scheduler, "postprocess", mislabel):
            with self.assertRaisesRegex(AssertionError, "expected kv_capacity"):
                scheduler.compare(None, "static", 552)

    def test_capacity_rejection_must_match_the_offending_request(self):
        cfg, requests = scheduler.static(552)
        requests.append(scheduler.Request(0, 257, 1, 1))
        with patch.object(scheduler, "_reference_trace", return_value=None), \
                patch.dict(scheduler.CASES, static=lambda seed: (cfg, requests)):
            self.assertEqual(scheduler.compare(None, "static", 552), "rejected_capacity")
            with patch.object(scheduler.Scheduler, "add", side_effect=ValueError("KV cache")):
                with self.assertRaisesRegex(ValueError, "KV cache"):
                    scheduler.compare(None, "static", 552)

    def test_invalid_legacy_config_is_checked_then_replayed_on_both_sides(self):
        cfg, requests = scheduler.replay(0)
        with patch.object(scheduler, "trace", return_value=[]) as trace, \
                patch.object(scheduler, "load_reference", return_value=None):
            self.assertEqual(scheduler.run_comparisons("replay", [0]), {"rejected_config": 1, "exact": 1})
        old, new, restored = trace.call_args_list
        self.assertEqual(old.args[1:], new.args[1:])
        self.assertEqual(restored.args, old.args)
        self.assertTrue(restored.kwargs["restore_copies"])
        adjusted = new.args[1]
        self.assertEqual(new.args[2], requests)
        self.assertEqual(adjusted.max_model_len, max(r.length + r.outputs for r in requests))
        self.assertEqual(adjusted.max_num_batched_tokens, adjusted.max_model_len)
        self.assertLess(cfg.max_num_batched_tokens, adjusted.max_num_batched_tokens)
        for error in (None, ValueError("KV cache")):
            with patch.object(scheduler, "Scheduler", side_effect=error), self.assertRaises(AssertionError):
                scheduler.check_legacy_limits(cfg)

    def test_boundary_fix_only_changes_one_row(self):
        def original():
            return [scheduler.Step(i, [(1, 512, 258, (0, 2, 3, 4))], [0], []) for i in range(4)]
        actual = original()
        actual[3].rows[0] = (1, 768, 2, (0, 2, 3, 4))
        with patch.object(scheduler, "trace", side_effect=[original(), actual]):
            self.assertEqual(scheduler.compare(None, "static", 7944), "partial_block_fix")
        actual[0] = actual[0]._replace(preempted=[2])
        with patch.object(scheduler, "trace", side_effect=[original(), actual]):
            with self.assertRaisesRegex(AssertionError, "step 1 differs"):
                scheduler.compare(None, "static", 7944)

    def test_missing_reference_is_an_error(self):
        with patch.object(subprocess, "check_output", side_effect=subprocess.CalledProcessError(128, "git")):
            with self.assertRaisesRegex(RuntimeError, "unshallow"):
                reference.load_reference()

    def test_single_state_case_is_reproducible(self):
        first = run_state_checks(range(3, 4))
        self.assertGreater(first["preemptions"], 0)
        self.assertGreater(first["shared"], 0)
        self.assertEqual(first, run_state_checks(range(3, 4)))

    def test_state_checks_exercise_both_output_limits(self):
        stats = run_state_checks(range(2, 4))
        self.assertGreater(stats["kv_capacity"], 0)
        self.assertGreater(stats["max_model_len"], 0)

    def test_seed_outside_workload_is_not_a_silent_pass(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main(["--suite", "replay", "--seed", str(len(scheduler.REPLAY_CASES))])
        self.assertNotEqual(error.exception.code, 0)
