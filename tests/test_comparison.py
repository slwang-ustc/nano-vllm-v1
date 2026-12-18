"""CPU-only regression tests for single-run reports and paired sweep statistics."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.comparison import compact, summarize_runs
from benchmarks.metrics import print_report, summarize, summarize_profiles, write_report


def request(profile, ttft, gaps):
    return dict(profile=profile, prompt_tokens=4, output_tokens=1 + len(gaps),
                queue_ms=0, prefill_ms=ttft, ttft_ms=ttft, decode_ms=sum(gaps),
                itl_ms=gaps, tpot_ms=sum(gaps) / len(gaps) if gaps else None,
                latency_ms=ttft + sum(gaps))


def trial(policy, repeat, **kwargs):
    return dict({"point": 0, "repeat": repeat, "seed": 100 + repeat, "mode": "simulation",
                 "environment_id": "simulation", "kv_blocks_total": 32, "effective_max_model_len": 4096,
                 "run_id": f"{policy}-{repeat}", "policy": policy, "status": "ok",
                 "workload_fingerprint": f"workload-{repeat}"}, **kwargs)


class MetricsTests(unittest.TestCase):
    def test_mixed_profiles_use_the_same_window_and_pool_original_records(self):
        rows = [request("4:1", 1, []), request("4:3", 100, [1, 2]), request("4:1", 2, [])]
        limits = {"tpot_ms": 1}
        profiles = summarize_profiles(rows, 4, limits)
        total = summarize(rows, 4, limits)
        self.assertEqual(profiles["4:1"]["completed_requests"], 2)
        self.assertIsNone(profiles["4:1"]["tpot_ms"]["p95"])
        self.assertEqual(profiles["4:3"]["tpot_ms"]["p95"], 1.5)
        self.assertEqual(total["ttft_ms"]["p50"], 2)
        self.assertEqual(total["itl_ms"]["p50"], 1.5)
        self.assertEqual(total["goodput_rps"], 0.5)
        for key in ("requests_per_s", "output_tokens_per_s", "total_tokens_per_s", "goodput_rps"):
            self.assertEqual(sum(s[key] for s in profiles.values()), total[key])

        system = dict(cache=dict(token_hit_rate=0.25, request_hit_rate=0.5, cached_tokens=2,
                                 intra_batch_tokens=1, inter_batch_tokens=1),
                      environment_id="simulation", kv_blocks_total=32, effective_max_model_len=4096,
                      peak_kv_usage=0.75, peak_running=2, peak_waiting=3, preemptions=0, steps=4, mean_batch_size=1.5)
        result = dict(mode="simulation", summary=total, system=system, profiles=profiles,
                      requests=rows, step_trace=[{}], gpu_samples=[], warmup=dict(requests=1, elapsed_s=1))
        values = compact(result)
        self.assertTrue(all(not isinstance(v, (list, dict)) for v in values.values()))
        self.assertEqual(values["ttft_p95_ms"], total["ttft_ms"]["p95"])
        self.assertEqual(values["output_tokens_per_s"], 1.25)
        self.assertEqual(values["token_hit_rate"], 0.25)
        self.assertEqual(values["intra_batch_tokens"] + values["inter_batch_tokens"], values["cached_tokens"])
        stream = StringIO()
        with redirect_stdout(stream):
            print_report(result)
        self.assertIn("4:3", stream.getvalue())

    def test_strict_atomic_json_preserves_previous_on_failure(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "nested/report.json"
            write_report(target, {"n": 1})
            with self.assertRaises(ValueError):
                write_report(target, {"invalid": float("nan")})
            self.assertEqual(json.loads(target.read_text()), {"n": 1})
            self.assertEqual(list(target.parent.iterdir()), [target])
            write_report(target, {"n": 2})
            self.assertEqual(json.loads(target.read_text()), {"n": 2})


class ComparisonTests(unittest.TestCase):
    def test_mixed_runtime_repeats_never_create_aggregates(self):
        rows = [trial("static", 1, requests_per_s=10), trial("static", 2, requests_per_s=10),
                trial("both", 1, requests_per_s=20), trial("both", 2, requests_per_s=5, environment_id="other")]
        base, candidate = summarize_runs(rows)
        self.assertFalse(base["mixed_resources"])
        self.assertEqual(base["requests_per_s_median"], 10)
        self.assertTrue(candidate["mixed_resources"])
        self.assertEqual(candidate["resource_mismatches"], 1)
        self.assertEqual(candidate["paired_runs"], 0)
        self.assertIsNone(candidate["requests_per_s_median"])
        self.assertIsNone(candidate["requests_per_s_delta_pct_median"])
        with self.assertRaisesRegex(ValueError, "runtime limits"):
            summarize_runs([trial("single", 1, kv_blocks_total=None)])

    def test_pair_before_aggregating_and_keep_direction(self):
        rows = [
            trial("adaptive", 1, output_tokens_per_s=200, ttft_p95_ms=4),
            trial("static", 2, output_tokens_per_s=1000, ttft_p95_ms=10),
            trial("adaptive", 2, output_tokens_per_s=500, ttft_p95_ms=8),
            trial("static", 1, output_tokens_per_s=100, ttft_p95_ms=5),
        ]
        baseline, result = summarize_runs(rows)
        self.assertEqual(baseline["policy"], "static")
        self.assertEqual(result["paired_runs"], 2)
        self.assertEqual(result["output_tokens_per_s_median"], 350)
        # +100% and -50% have median +25%. Comparing medians would give -36%.
        self.assertEqual(result["output_tokens_per_s_delta_pct_median"], 25)
        self.assertAlmostEqual(result["output_tokens_per_s_delta_pct_stdev"], 150 / 2**0.5)
        self.assertEqual(result["ttft_p95_ms_delta_pct_median"], -20)
        self.assertEqual(result["ttft_p95_ms_median"], 6)
        self.assertEqual(summarize_runs(rows[::-1]), [baseline, result])

    def test_failures_and_mismatched_inputs_do_not_create_pairs(self):
        rows = [
            trial("static", 1, status="failed"), trial("dynamic", 1, requests_per_s=3),
            trial("static", 2, seed=404), trial("dynamic", 2, requests_per_s=5),
            trial("static", 3, point=1), trial("dynamic", 3, requests_per_s=7),
            trial("static", 4, workload_fingerprint="other"), trial("dynamic", 4, requests_per_s=9),
            trial("static", 5), trial("dynamic", 5, status="failed", requests_per_s=0),
            trial("both", 1, status="failed"),
        ]
        result = {(r["point"], r["policy"]): r for r in summarize_runs(rows)}
        dynamic = result[0, "dynamic"]
        self.assertEqual(dynamic["valid_runs"], 4)
        self.assertEqual(dynamic["failed_runs"], 1)
        self.assertEqual(dynamic["requests_per_s_median"], 6)
        self.assertEqual(dynamic["paired_runs"], 0)
        self.assertEqual(dynamic["missing_baselines"], 3)
        self.assertEqual(dynamic["fingerprint_mismatches"], 1)
        self.assertIsNone(dynamic["requests_per_s_delta_pct_median"])
        self.assertEqual(result[0, "both"]["valid_runs"], 0)
        self.assertIsNone(result[0, "both"]["requests_per_s_median"])

    def test_zero_undefined_and_unpaired_metrics(self):
        rows = [
            trial("static", 1, goodput_rps=0, tpot_p95_ms=None),
            trial("both", 1, goodput_rps=5, tpot_p95_ms=None),
            trial("static", 2, goodput_rps=5, tpot_p95_ms=10),
            trial("both", 2, goodput_rps=0, tpot_p95_ms=5),
        ]
        result = summarize_runs(rows)[1]
        self.assertEqual(result["paired_runs"], 2)
        self.assertEqual(result["goodput_rps_delta_pct_count"], 1)
        self.assertEqual(result["goodput_rps_delta_pct_median"], -100)
        self.assertIsNone(result["goodput_rps_delta_pct_stdev"])
        self.assertEqual(result["tpot_p95_ms_count"], 1)
        self.assertEqual(result["tpot_p95_ms_delta_pct_median"], -50)
        single, = summarize_runs([trial("single", 1, goodput_rps=0)])
        self.assertEqual(single["missing_baselines"], 0)
        self.assertEqual(single["goodput_rps_median"], 0)
        self.assertIsNone(single["goodput_rps_delta_pct_median"])
        json.dumps([result, single], allow_nan=False)

    def test_no_mode_mixing_duplicates_or_nonfinite_values(self):
        for rows in ([trial("static", 1), trial("adaptive", 1, mode="inference")],
                     [trial("static", 1), trial("static", 1)],
                     [trial("single", 1, requests_per_s=float("inf"))]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize_runs(rows)


if __name__ == "__main__":
    unittest.main()
