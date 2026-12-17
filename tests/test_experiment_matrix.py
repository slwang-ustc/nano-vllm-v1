"""CPU-only end-to-end checks for matrix execution, isolation and recovery."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench
import serving_bench
from benchmarks import sweep


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch.dict(sys.modules, dict.fromkeys(("torch", "transformers", "flash_attn", "triton"))))
        stack.enter_context(patch("benchmarks.gpu_monitor.subprocess.check_output", side_effect=AssertionError))
        stack.enter_context(patch.object(sweep, "_execute_real", side_effect=AssertionError))
        self.path = Path(stack.enter_context(TemporaryDirectory())) / "experiment"
        self.flags = ["--simulate", "--output-dir", str(self.path), "--ablation", "scheduling",
                      "--length-mix", "8:1:2", "257:3:1", "--num-requests", "6", "--warmup-requests", "2",
                      "--max-num-batched-tokens", "128"]

    def read(self, file):
        return json.loads((self.path / file).read_text())

    def table(self, file):
        with (self.path / file).open(newline="") as source:
            return list(csv.DictReader(source))

    def test_full_grid_uses_only_one_engine_per_hard_configuration(self):
        flags = self.flags + ["--request-rate-list", "0", "10", "--max-num-seqs-list", "4", "8", "--repeat", "2"]
        with patch.object(sweep, "engine_session", wraps=sweep.engine_session) as start:
            serving_bench.main(flags)
            self.assertEqual(start.call_count, 2)
        summary = self.read("summary.json")
        self.assertEqual((summary["total_runs"], summary["failed_runs"]), (32, 0))
        self.assertEqual(len(self.table("summary.csv")), 16)
        self.assertEqual(len(self.table("runs.csv")), 32)
        profiles = self.table("profiles.csv")
        self.assertEqual(len(profiles), 64)
        self.assertEqual(sum(int(p["requests"]) for p in profiles), 32 * 6)
        self.assertEqual(sum(g["paired_runs"] for g in summary["groups"]), 24)
        fingerprints = {}
        for row in self.table("runs.csv"):
            report = self.read("runs/" + row["run_id"] + ".json")
            self.assertEqual(row["mode"], "simulation")
            self.assertEqual(int(row["output_tokens"]), 10)
            self.assertEqual(report["profiles"]["257:3"]["completed_requests"], 2)
            self.assertEqual(report["system"]["accepted_requests"], 6)
            self.assertEqual(report["warmup"]["requests"], 2)
            key = (row["request_rate"], row["repeat"])
            fingerprints.setdefault(key, set()).add(row["workload_fingerprint"])
        self.assertEqual(len(fingerprints), 4)
        self.assertTrue(all(len(v) == 1 for v in fingerprints.values()))
        self.assertEqual(len(set.union(*fingerprints.values())), 4)

    def test_resume_replaces_only_incomplete_trials(self):
        serving_bench.main(self.flags)
        flags = self.flags + ["--resume"]
        with patch.object(sweep, "engine_session") as start:
            serving_bench.main(flags)
            start.assert_not_called()
        with self.assertRaisesRegex(ValueError, "same plan"):
            serving_bench.main(flags + ["--seed", "1001"])
        with self.assertRaisesRegex(ValueError, "not empty"):
            serving_bench.main(self.flags)
        files = sorted((self.path / "runs").glob("*.json"))
        untouched = files[0].read_bytes()
        files[1].write_text("truncated")
        modified = json.loads(files[2].read_text())
        modified["summary"]["output_tokens_per_s"] = -1
        files[2].write_text(json.dumps(modified))
        files[3].unlink()
        with patch.object(sweep, "run_workload", wraps=sweep.run_workload) as run:
            serving_bench.main(flags)
            self.assertEqual(run.call_count, 3)
        self.assertEqual(untouched, files[0].read_bytes())
        self.assertEqual(self.read("summary.json")["failed_runs"], 0)
        self.assertGreater(json.loads(files[2].read_text())["summary"]["output_tokens_per_s"], 0)

    def test_failure_stops_then_resumes_in_new_engine(self):
        with patch.object(sweep, "run_workload", side_effect=RuntimeError("injected")):
            with self.assertRaises(SystemExit):
                serving_bench.main(self.flags)
        result = self.read("summary.json")
        self.assertEqual(result["failed_runs"], 1)
        self.assertEqual(len(self.table("runs.csv")), 1)
        self.assertIn("injected", self.table("runs.csv")[0]["error"])
        serving_bench.main(self.flags + ["--resume"])
        self.assertEqual(len(self.table("runs.csv")), 4)
        self.assertEqual(self.read("summary.json")["failed_runs"], 0)

    def test_continue_after_failed_baseline_never_supplies_fake_deltas(self):
        real_session = sweep.engine_session
        opened = []

        @contextmanager
        def fail_first_exit(args):
            with real_session(args) as session:
                opened.append(session[0])
                yield session
                if len(opened) == 1:
                    raise RuntimeError("injected shutdown error")

        real_run = sweep.run_workload

        def fail_first_run(*args):
            if len(opened) == 1:
                raise ValueError("injected trial error")
            return real_run(*args)

        with patch.object(sweep, "engine_session", fail_first_exit), patch.object(sweep, "run_workload", fail_first_run):
            with self.assertRaises(SystemExit):
                serving_bench.main(self.flags + ["--continue-on-error"])
        self.assertEqual(len(opened), 2)
        self.assertTrue(all(e.model_runner is None for e in opened))
        result = self.read("summary.json")
        self.assertEqual(result["failed_runs"], 1)
        self.assertEqual(len(result["groups"]), 4)
        for g in result["groups"][1:]:
            self.assertEqual(g["missing_baselines"], 1)
            self.assertEqual(g["paired_runs"], 0)
            self.assertIsNone(g["output_tokens_per_s_delta_pct_median"])

    def test_offline_generate_uses_same_matrix_and_warmup_isolation(self):
        bench.main(self.flags)
        results = [self.read("runs/" + r["run_id"] + ".json") for r in self.table("runs.csv")]
        self.assertEqual(len({r["workload_fingerprint"] for r in results}), 1)
        for report in results:
            self.assertTrue(report["config"]["offline"])
            self.assertEqual(report["summary"]["completed_requests"], 6)
            self.assertEqual(report["warmup"]["requests"], 2)
            self.assertTrue(all(r["arrival_s"] == 0 for r in report["requests"]))

    def test_resume_skips_completed_work_after_partial_stop(self):
        real_run = sweep.run_workload

        def stop_at_dynamic(engine, args, clock, wait):
            if args.dynamic_chunked_prefill:
                raise RuntimeError("trial failure")
            return real_run(engine, args, clock, wait)

        with patch.object(sweep, "run_workload", side_effect=stop_at_dynamic):
            with self.assertRaises(SystemExit):
                serving_bench.main(self.flags)
        self.assertEqual([r["status"] for r in self.table("runs.csv")], ["ok", "ok", "failed"])
        with patch.object(sweep, "run_workload", wraps=real_run) as run:
            serving_bench.main(self.flags + ["--resume"])
            self.assertEqual(run.call_count, 2)
        self.assertTrue(all(g["valid_runs"] == 1 for g in self.read("summary.json")["groups"]))


if __name__ == "__main__":
    unittest.main()
