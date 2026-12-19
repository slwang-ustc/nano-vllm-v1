"""Check the separate high-load Poisson report without an engine or GPU."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.engine_compare.report import build_report
from tests.test_compare_report import ChartChecks


def _requests(stalls):
    sizes = [(128, 64)] * 512 + [(512, 128)] * 320 + [(3072, 32)] * 192
    requests = []
    for i, (p, n) in enumerate(sizes):
        # Exactly 500 ms is excluded. Two stalls still affect only one request.
        intervals = [500] + [2] * (n - 2)
        if i < stalls:
            intervals[:2] = [501, 501]
        requests.append(dict(workload_index=i, prompt_tokens=p, output_tokens=n, arrival_s=i / 8,
                             ttft_ms=100, latency_ms=100 + sum(intervals), itl_ms=intervals))
    return requests


class S3ReportTests(ChartChecks, unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        requests = {"A": _requests(0), "B": _requests(256)[::-1]}
        self.rows = [
            dict(case="S3", engine=engine, repeat=i, seed=99 + i, fingerprint=f"requests-{i}",
                 environment_id="local-env", gpu_name="Test GPU & Co", request_rate=8,
                 kv_blocks=896, kv_blocks_used=0,
                 elapsed_s=130, completed_requests=1024, prompt_tokens=819200, output_tokens=79872,
                 compile_count=0, requests=requests[engine])
            for i, order in enumerate(("AB", "BA", "AB", "BA"), start=1) for engine in order
        ]

    def test_pool_intervals_but_count_stalls_per_request(self):
        report = build_report(self.rows[::-1], self.output)
        self.assert_charts(report, ("S3",), private=("local-env", "requests-1"))
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), report)
        self.assertEqual(report["paired_runs"], 4)
        self.assertEqual(report["itl_count_per_run"], 78848)
        self.assertEqual(report["stall_threshold_ms"], 500)
        metrics = report["cases"]["S3"]
        self.assert_distribution(metrics, "ttft", (100,) * 4)
        self.assert_distribution(metrics, "latency", (752, 724, 852, 852))
        # Each request contributes one TPOT. ITL weights by the number of gaps.
        tpot = 2 + 498 * (512 / 63 + 320 / 127 + 192 / 31) / 1024
        self.assert_distribution(metrics, "tpot", (tpot, 624 / 63, 560 / 31, 560 / 31))
        self.assert_distribution(metrics, "itl", (2 + 498 * 1024 / 78848, 2, 2, 500))
        self.assert_distribution(metrics, "itl", (2 + (498 * 1024 + 500 * 256) / 78848, 2, 2, 500), "B")
        stall = metrics["stalled_requests_pct"]
        self.assertEqual(stall["A"]["median"], 0)
        self.assertEqual(stall["B"]["median"], 25)
        self.assertEqual(stall["reduction_pp"], dict(p25=-25, median=-25, p75=-25))
        with (self.output / "trials.csv").open() as stream:
            trials = list(csv.DictReader(stream))
        self.assertEqual(len(trials), 8)
        self.assertEqual(trials[1]["stalled_requests"], "256")
        with (self.output / "pairs.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 4)
        self.assertEqual(float(pairs[0]["stalled_requests_pct_reduction_pp"]), -25)

    def test_both_stall_rates_can_be_zero(self):
        rows = [dict(r, requests=self.rows[0]["requests"]) for r in self.rows]
        rows[0]["compile_count"] = 1
        result = build_report(rows, self.output)
        self.assertEqual(result["cases"]["S3"]["stalled_requests_pct"]["reduction_pp"]["median"], 0)
        self.assert_charts(result, ("S3",), compiled=("S3",))

    def test_reject_mixed_suites_bad_timings_and_incomplete_pairs(self):
        first, *rest = self.rows
        cases = [rest, self.rows + [first], [dict(first, case="S1"), *rest],
                 [*rest, dict(first, case="S1")], [dict(first, request_rate=0), *rest],
                 [dict(first, fingerprint="other"), *rest]]
        records = first["requests"]
        for change in (dict(itl_ms=[500]), dict(arrival_s=1), dict(latency_ms=0)):
            cases.append([dict(first, requests=[dict(records[0], **change), *records[1:]]), *rest])
        for i, rows in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                build_report(rows, self.output)
        self.assertEqual(list(self.output.iterdir()), [])
