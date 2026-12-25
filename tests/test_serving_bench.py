"""No models or GPU libraries are required for these benchmark tests."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import serving_bench as bench


def record(ttft, gaps):
    return dict(prompt_tokens=4, output_tokens=len(gaps) + 1, queue_ms=0, prefill_ms=ttft,
                ttft_ms=ttft, latency_ms=ttft + sum(gaps), decode_ms=sum(gaps), itl_ms=gaps,
                tpot_ms=sum(gaps) / len(gaps) if gaps else None)


class SummaryTests(unittest.TestCase):
    def test_goodput_and_pooled_itl(self):
        # The first request has no TPOT, the second sits exactly on every limit.
        rows = [record(5, []), record(10, [2]), record(9, [1, 4, 5])]
        limits = {"ttft_ms": 10, "tpot_ms": 2, "latency_ms": 12}
        summary = bench.summarize(rows, 2, limits)
        self.assertEqual(summary["requests_per_s"], 1.5)
        self.assertEqual(summary["output_tokens_per_s"], 3.5)
        self.assertEqual(summary["total_tokens_per_s"], 9.5)
        self.assertEqual(summary["slo_passed"], 2)
        self.assertEqual(summary["goodput_rps"], 1)
        self.assertAlmostEqual(summary["slo_attainment"], 2 / 3)
        self.assertAlmostEqual(summary["tpot_ms"]["mean"], (2 + 10 / 3) / 2)
        for key, expected in dict(mean=3, p50=3, p90=4.7, p95=4.85, p99=4.97).items():
            self.assertAlmostEqual(summary["itl_ms"][key], expected)
        self.assertEqual(bench.summarize(rows, 2, {"ttft_ms": 0})["goodput_rps"], 0)

    def test_missing_slo_and_single_token(self):
        summary = bench.summarize([record(20, [])], 1, {})
        for key in ("slo_passed", "slo_attainment", "goodput_rps"):
            self.assertIsNone(summary[key])
        for key in ("tpot_ms", "itl_ms"):
            self.assertTrue(all(v is None for v in summary[key].values()))
        json.dumps(summary, allow_nan=False)

    def test_invalid_options(self):
        for args in ([], ["--simulate", "--tensor-parallel-size", "2"],
                     ["--simulate", "--gpu-monitor-interval", "1"],
                     ["--simulate", "--request-rate", "-0.5"],
                     ["--simulate", "--request-rate", "nan"],
                     ["--simulate", "--slo-ttft-ms", "-1"],
                     ["--simulate", "--shared-prefix-len", "129"],
                     ["--simulate", "--max-num-batched-tokens", "127"],
                     ["--simulate", "--max-model-len", "255"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(args)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        # A misrouted branch should fail before importing ML libraries or probing devices.
        blocked = dict(torch=None, transformers=None, triton=None, flash_attn=None)
        modules = patch.dict(sys.modules, blocked)
        modules.start()
        self.addCleanup(modules.stop)
        probes = patch.object(bench.subprocess, "check_output", side_effect=AssertionError("unexpected probe"))
        self.probes = probes.start()
        self.addCleanup(probes.stop)
        self.addCleanup(self.probes.assert_not_called)

    def test_arrival_during_execution_counts_toward_queue(self):
        from nanovllm import LLM, SamplingParams

        clock = bench.SimulationClock()
        engine = LLM.simulated(clock=clock, advance=clock.advance, max_num_seqs=1)
        system, rows = bench.measure(engine, [[1], [2]], SamplingParams(max_tokens=2),
                                     [0, 0.0005], clock, clock.advance)
        self.assertAlmostEqual(system["elapsed_s"], 0.00404)
        self.assertAlmostEqual(rows[1]["queue_ms"], 1.52)
        self.assertAlmostEqual(rows[1]["latency_ms"], 3.54)
        self.assertAlmostEqual(rows[1]["tpot_ms"], 1.01)

    def test_offline_generate_preserves_variable_lengths(self):
        import bench as offline

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder) / "offline.json"
            offline.main(["--simulate", "--num-requests", "4", "--dynamic-chunked-prefill",
                          "--max-num-batched-tokens", "100", "--max-num-seqs", "8", "--adaptive-batching",
                          "--json-output", str(path)])
            report = json.loads(path.read_text())
        self.assertEqual(report["mode"], "simulation")
        self.assertEqual(report["summary"]["completed_requests"], 4)
        lengths = [r["output_tokens"] for r in report["requests"]]
        self.assertGreater(len(set(lengths)), 1)
        self.assertEqual(sum(lengths), report["system"]["output_tokens"])
        self.assertEqual(report["system"]["kv_blocks_used"], 0)

    def test_cli_json_excludes_warmup_and_records_shared_prefix(self):
        stdout = StringIO()
        with TemporaryDirectory() as folder, redirect_stdout(stdout):
            path = Path(folder) / "run" / "report.json"
            bench.main(["--simulate", "--request-rate", "inf", "--num-requests", "3",
                        "--warmup-requests", "2", "--random-input-len", "513", "--shared-prefix-len", "513",
                        "--random-output-len", "1", "--chunked-prefill", "--max-num-batched-tokens", "128",
                        "--max-num-seqs", "1", "--slo-tpot-ms", "0", "--json-output", str(path)])
            result = json.loads(path.read_text())
        self.assertIn("SIMULATION", stdout.getvalue())
        self.assertEqual(result["mode"], "simulation")
        self.assertEqual(result["gpu_samples"], [])
        summary, system, rows = result["summary"], result["system"], result["requests"]
        self.assertEqual([r["cached_tokens"] for r in rows], [0, 512, 512])
        self.assertTrue(all(r["tpot_ms"] is None and not r["itl_ms"] for r in rows))
        self.assertEqual(system["cache"]["cached_tokens"], 1024)
        self.assertEqual(system["cache"]["requests"], 3)
        self.assertEqual(system["kv_blocks_used"], 0)
        self.assertEqual(summary["slo_passed"], 3)
        self.assertEqual(summary["prompt_tokens"], 1539)
        self.assertEqual(summary["output_tokens"], 3)
        for field in ("completed_requests", "elapsed_s", "requests_per_s", "output_tokens_per_s", "total_tokens_per_s"):
            self.assertEqual(system[field], summary[field])

    def test_poisson_workload_is_reproducible_across_policies(self):
        base = ["--simulate", "--seed", "11", "--request-rate", "1000", "--num-requests", "5",
                "--warmup-requests", "0", "--chunked-prefill", "--random-input-len", "300",
                "--random-output-len", "3", "--max-num-seqs", "8", "--max-num-batched-tokens", "128",
                "--num-kvcache-blocks", "32"]
        arrivals = []
        for adaptive in ([], ["--adaptive-batching"]):
            for dynamic in ([], ["--dynamic-chunked-prefill"]):
                with self.subTest(adaptive=adaptive, dynamic=dynamic):
                    result = bench.benchmark(bench.parse_args(base + adaptive + dynamic))
                    rows = result["requests"]
                    self.assertEqual(len(rows), 5)
                    self.assertTrue(all(r["output_tokens"] == 3 and len(r["itl_ms"]) == 2 for r in rows))
                    self.assertEqual(result["system"]["kv_blocks_used"], 0)
                    self.assertEqual(result["system"]["cache"]["cached_tokens"], 0)
                    arrivals.append(sorted(r["arrival_s"] for r in rows))
        self.assertGreater(arrivals[0][0], 0)
        self.assertTrue(all(values == arrivals[0] for values in arrivals))

    def test_repeated_runs_with_preemption_and_distinct_request_ids(self):
        args = bench.parse_args(["--simulate", "--num-requests", "2", "--request-rate", "0",
                                 "--warmup-requests", "0", "--num-kvcache-blocks", "2",
                                 "--random-input-len", "256", "--random-output-len", "2"])
        first, second = (bench.benchmark(args) for _ in range(2))
        self.assertTrue({r["request_id"] for r in first["requests"]}.isdisjoint(
            r["request_id"] for r in second["requests"]))
        self.assertEqual(first["summary"], second["summary"])
        self.assertEqual(first["system"]["preemptions"], 1)
        self.assertEqual(first["system"]["cache"]["requests"], 2)
        self.assertEqual(first["system"]["output_tokens"], 4)
        self.assertEqual(first["system"]["kv_blocks_used"], 0)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertIsNone(first["step_trace"])

    def test_step_trace_reflects_budget_changes(self):
        result = bench.benchmark(bench.parse_args([
            "--simulate", "--adaptive-batching", "--dynamic-chunked-prefill", "--record-steps",
            "--num-requests", "9", "--max-num-seqs", "5", "--request-rate", "0",
            "--max-num-batched-tokens", "16", "--random-input-len", "21",
            "--random-output-len", "4", "--warmup-requests", "0",
        ]))
        trace = result["step_trace"]
        self.assertEqual(len(trace), result["system"]["steps"])
        self.assertEqual(sum(row["output_tokens"] for row in trace), 9 * 4)
        self.assertGreater(len({row["batch_limit"] for row in trace}), 1)
        self.assertEqual(trace[-1]["running"], 0)
        self.assertEqual(trace[-1]["kv_usage"], 0)
        for row in trace:
            remaining = 16 - row["decode_tokens"]
            budget = max(1, remaining**2 // 16) if remaining else 0
            self.assertEqual(row["prefill_budget"], budget)
            self.assertLessEqual(row["prefill_tokens"], budget)


if __name__ == "__main__":
    unittest.main()
