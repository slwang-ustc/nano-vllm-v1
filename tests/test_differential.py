"""Test the comparison gate itself without requiring Git history or a GPU."""
import subprocess
import unittest
from unittest.mock import patch

from tests.differential import reference, scheduler
from tests.differential.__main__ import main
from tests.differential.state_checks import run_state_checks


class DifferentialTests(unittest.TestCase):
    def test_step_changes_fail_even_if_token_totals_match(self):
        expected = scheduler.Step(0, [(0, 256, 1, (0, 2))], [0], [])
        for actual in (
            expected._replace(rows=[(0, 256, 1, (1, 2))]),
            expected._replace(sample_indices=[]),
            expected._replace(preempted=[1]),
        ):
            with self.subTest(actual=actual), patch.object(scheduler, "load_reference", return_value=None), \
                    patch.object(scheduler, "trace", side_effect=[[expected], [actual]]):
                with self.assertRaisesRegex(AssertionError, "--suite static --seed 5"):
                    scheduler.run_comparisons("static", [5])

    def test_previously_completed_request_cannot_be_rejected(self):
        with patch.object(scheduler, "trace", side_effect=[[], ValueError("KV cache")]):
            with self.assertRaisesRegex(ValueError, "KV cache"):
                scheduler.compare(None, "static", 0)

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

    def test_seed_outside_workload_is_not_a_silent_pass(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main(["--suite", "replay", "--seed", str(len(scheduler.REPLAY_CASES))])
        self.assertNotEqual(error.exception.code, 0)
