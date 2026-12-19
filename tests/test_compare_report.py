"""CPU-only checks of the paired engine statistics and local charts."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from benchmarks.engine_compare.report import build_report
from benchmarks.engine_compare.workloads import round_cases, SEEDS, TOTALS


STATS = ("mean", "p50", "p95", "p99")


class ChartChecks:
    """Check the visible labels and match every bar to the reported four-round median."""

    def test_english_charts_preserve_statistics_and_bar_values(self):
        def bars(svg):
            return [(b.get("data-key"), b.get("data-value")) for b in svg.findall(".//{*}rect[@data-key]")]

        rows = [dict(self.rows[0], compile_count=1), *self.rows[1:]]
        zh, en = self.output / "zh", self.output / "en"
        report = build_report(rows, zh)
        self.assertEqual(build_report(rows, en, chart_language="en"), report)
        expected = {"summary.json", "trials.csv", "pairs.csv"}
        for name in expected:
            self.assertEqual((en / name).read_bytes(), (zh / name).read_bytes())
        for source in zh.glob("*.svg"):
            name = source.stem + "-en.svg"
            expected.add(name)
            with self.subTest(chart=name):
                original = ElementTree.parse(source)
                chart = ElementTree.parse(en / name)
                self.assertEqual(bars(chart), bars(original))
                labels = [node.text for node in chart.findall(".//{*}text")]
                text = " ".join(labels)
                self.assertNotRegex(" ".join(chart.getroot().itertext()), r"[\u4e00-\u9fff]|\b[SD]\d+\b")
                self.assertIn("Test GPU & Co", text)
                self.assertEqual("Compilation" in text, "编译" in "".join(original.getroot().itertext()))
                offline = name.startswith("offline")
                self.assertTrue(labels[0].endswith("(higher is better)" if offline else "(lower is better)"))
                axis = (["Uniform random lengths", "Mixed prompt lengths"] if offline
                        else ["Mean", "P50", "P95", "P99"])
                self.assertEqual([label for label in labels if label in axis], axis)
        self.assertEqual({p.name for p in en.iterdir()}, expected)

    def assert_distribution(self, metrics, name, values, engine="A"):
        for stat, expected in zip(STATS, values, strict=True):
            key = f"{name}_{stat}_ms"
            self.assertAlmostEqual(metrics[key][engine]["median"], expected, msg=key)

    def assert_chart(self, name, expected, labels, compiled, private):
        chart = (self.output / name).read_text()
        root = ElementTree.fromstring(chart)
        nodes = root.findall(".//{*}text")
        text = " ".join("".join(node.itertext()) for node in nodes)
        for label in (*labels, "nano-vllm-v1", "Test GPU & Co"):
            self.assertIn(label, text, msg=name)
        direction = "越高越好" if name.startswith("offline") else "越低越好"
        self.assertTrue(nodes[0].text.endswith(f"（{direction}）"), msg=name)
        self.assertEqual(text.count(direction), 1, msg=name)
        self.assertNotRegex(" ".join(root.itertext()), r"\b[SD]\d+\b|轮|中位数")
        self.assertGreaterEqual(min(int(node.get("font-size")) for node in nodes), 28)
        self.assertRegex(text, r"nano-vllm(?!-v1)", msg=name)
        self.assertEqual("编译" in text, compiled, msg=name)
        for value in private:
            self.assertNotIn(value, chart)
        bars = root.findall(".//{*}rect[@data-key]")
        self.assertEqual([bar.attrib["data-key"] for bar in bars], list(expected), msg=name)
        for bar in bars:
            key = bar.attrib["data-key"]
            self.assertAlmostEqual(float(bar.attrib["data-value"]), expected[key], msg=key)

    def assert_charts(self, report, cases, *, compiled=(), private=()):
        metrics = report["cases"]
        files = {"summary.json", "trials.csv", "pairs.csv"}
        if "D1" in cases:
            name = "offline-throughput.svg"
            files.add(name)
            expected = {f"{case}.throughput.{engine}": metrics[case]["output_tokens_per_s"][engine]["median"]
                        for case in ("D1", "D2") for engine in "AB"}
            self.assert_chart(name, expected, ("token/s", "越高越好", "均匀随机长度请求", "长短混合请求"),
                              bool({"D1", "D2"}.intersection(compiled)), private)
        for case in cases:
            if case.startswith("D"):
                continue
            fields = dict(e2e="latency", tpot="tpot", ttft="ttft", itl="itl")
            if case == "S2":
                fields["max_itl"] = "max_itl"
            for key, field in fields.items():
                name = f"{case.lower()}-{key.replace('_', '-')}.svg"
                files.add(name)
                if case == "S2":
                    field = "wave1_" + field
                expected = {
                    f"{case}.{key}.{stat}.{engine}": metrics[case][f"{field}_{stat}_ms"][engine]["median"]
                    for stat in STATS for engine in "AB"
                }
                self.assert_chart(name, expected, ("ms", "越低越好", "平均", "P50", "P95", "P99"),
                                  case in compiled, private)
        self.assertEqual({p.name for p in self.output.iterdir()}, files)


def trial(case, engine, repeat):
    name = case["case"]
    count, inputs, outputs = TOTALS[name]
    # Per-pair speedups are 2, 0.5, 2, 0.5. The ratio of medians is different.
    throughput = {"A": (1000, 10000), "B": (2000, 5000)}[engine][(repeat - 1) % 2]
    if name == "D2":
        throughput /= 2
    requests, slow = [], 0
    for i, req in enumerate(case["requests"]):
        n = req["output_len"]
        record = dict(workload_index=i, prompt_tokens=len(req["prompt"]), output_tokens=n)
        if name == "S1":
            # Eight slow requests contribute >5% of requests but <5% of token intervals.
            gap = 2
            if n == 32 and slow < 8:
                gap, slow = 20, slow + 1
            gaps, ttft = [gap] * (n - 1), 100 if engine == "A" else 120
        elif name == "S2":
            # Vary the position of each first-wave maximum. The later requests
            # have conspicuously longer gaps and must not enter any plotted value.
            ttft = 100 + i
            gaps = [8 if i < 16 else 250] * (n - 1)
            if i < 16:
                gaps[i] = 40 + i
        if not case["offline"]:
            record.update(arrival_s=req["arrival_s"], ttft_ms=ttft, latency_ms=ttft + sum(gaps),
                          itl_ms=gaps, submission_lag_ms=i / 10)
        requests.append(record)
    return dict(case=name, repeat=repeat, engine=engine, seed=case["seed"],
                request_rate=case["request_rate"], fingerprint=case["fingerprint"],
                environment_id="local-environment", gpu_name="Test GPU & Co",
                kv_blocks=512, kv_blocks_used=0, compile_count=0,
                elapsed_s=outputs / throughput if case["offline"] else 60, completed_requests=count,
                prompt_tokens=inputs, output_tokens=outputs, overlap_count=16,
                requests=requests if engine == "A" else requests[::-1])


class CompareReportTests(ChartChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [trial(case, engine, repeat) for repeat, seed in enumerate(SEEDS, 1)
                    for case in round_cases(seed, 7.5) for engine in "AB"]

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)

    def test_pair_before_aggregation_and_distinguish_request_and_token_percentiles(self):
        result = build_report(self.rows[::-1], self.output)
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), result)
        self.assertEqual(result["compilations"], [])
        cases = result["cases"]
        for case in ("D1", "D2"):
            metric = cases[case]["output_tokens_per_s"]
            self.assertEqual(metric["speedup"], dict(median=1.25, p25=0.5, p75=2))
        self.assertEqual(cases["S1"]["ttft_p95_ms"]["reduction_pct"]["median"], -20)
        # Eight slow requests, each with 31 slow gaps among 9,856 intervals.
        self.assert_distribution(cases["S1"], "latency", (100 + (2 * 9856 + 18 * 248) / 128, 226, 720, 720))
        self.assert_distribution(cases["S1"], "ttft", (100,) * 4)
        self.assert_distribution(cases["S1"], "tpot", (2 + 18 * 8 / 128, 2, 20, 20))
        self.assert_distribution(cases["S1"], "itl", (2 + 18 * 248 / 9856, 2, 2, 20))
        self.assertEqual(cases["S2"]["wave1_max_itl_median_ms"]["A"]["median"], 47.5)
        self.assertEqual(cases["S2"]["wave2_ttft_median_ms"]["B"]["median"], 119.5)
        with (self.output / "trials.csv").open() as stream:
            trials = list(csv.DictReader(stream))
        self.assertEqual(len(trials), 32)
        self.assertEqual(trials[-1]["wave2_max_submission_lag_ms"], "2.3")
        self.assertAlmostEqual(float(trials[-1]["wave1_max_itl_p99_ms"]), 54.85)
        with (self.output / "pairs.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 16)
        self.assertEqual(float(pairs[0]["output_tokens_per_s_speedup"]), 2)
        self.assertEqual(float(pairs[-1]["wave1_itl_p99_ms_B"]), 8)

    def test_only_first_wave_is_plotted_and_maxima_are_per_request(self):
        metrics = build_report(self.rows, self.output)["cases"]["S2"]
        # 16 first-wave requests, each with 126 gaps of 8 ms and one of 40+i.
        # Only 16/2032 gaps exceed 8 ms, so even pooled P99 is 8 ms.
        index = (7.5, 7.5, 14.25, 14.85)
        for engine in "AB":
            self.assert_distribution(metrics, "wave1_ttft", [100 + i for i in index], engine)
            self.assert_distribution(metrics, "wave1_latency", [1148 + 2 * i for i in index], engine)
            self.assert_distribution(metrics, "wave1_tpot", [(1048 + i) / 127 for i in index], engine)
            self.assert_distribution(metrics, "wave1_itl", (1055.5 / 127, 8, 8, 8), engine)
            self.assert_distribution(metrics, "wave1_max_itl", [40 + i for i in index], engine)

    def test_round_statistics_are_aggregated_by_median(self):
        rows = []
        for row in self.rows:
            if row["case"] == "S1":
                delta = (0, 10, 20, 500)[row["repeat"] - 1]
                rows.append(dict(row, requests=[
                    dict(r, ttft_ms=r["ttft_ms"] + delta, latency_ms=r["latency_ms"] + delta)
                    for r in row["requests"]
                ]))
            else:
                rows.append(row)
        report = build_report(rows, self.output)
        # Pooling all four rounds would give a mean of 232.5 and P95 of 600.
        self.assert_distribution(report["cases"]["S1"], "ttft", (115,) * 4)
        self.assert_distribution(report["cases"]["S1"], "ttft", (135,) * 4, engine="B")
        self.assert_charts(report, ("D1", "D2", "S1", "S2"))

    def test_charts_include_units_direction_and_compilation_but_no_private_metadata(self):
        rows = [dict(row, compile_count=2) if row["case"] == "S2" and row["engine"] == "B" else row
                for row in self.rows]
        report = build_report(rows, self.output)
        self.assertEqual(len(report["compilations"]), 4)
        self.assert_charts(report, ("D1", "D2", "S1", "S2"), compiled=("S2",),
                           private=("local-environment", rows[0]["fingerprint"]))

    def test_offline_compilation_is_reported_only_on_the_joint_throughput_chart(self):
        rows = [dict(row, compile_count=1) if row["case"] == "D2" and row["repeat"] == 1 else row
                for row in self.rows]
        self.assert_charts(build_report(rows, self.output), ("D1", "D2", "S1", "S2"), compiled=("D2",))

    def test_invalid_trials_never_produce_partial_results(self):
        s1 = next(row for row in self.rows if row["case"] == "S1")
        s2 = next(row for row in self.rows if row["case"] == "S2")
        variants = [self.rows[:-1], self.rows + self.rows[:1]]
        for row, field, value in (
            (s1, "seed", 42), (s1, "request_rate", 7.4), (s1, "fingerprint", "other"),
            (s1, "kv_blocks", 511), (s1, "kv_blocks_used", 1), (s1, "environment_id", "other"),
            (s1, "gpu_name", "other"), (s1, "gpu_name", " "),
            (s1, "elapsed_s", float("nan")), (s1, "output_tokens", 0), (s2, "overlap_count", 0),
            (s2, "requests", s2["requests"][:-1]),
            (s1, "requests", [dict(s1["requests"][0], itl_ms=[]), *s1["requests"][1:]]),
            (s1, "requests", [dict(s1["requests"][0], workload_index=1), *s1["requests"][1:]]),
        ):
            variants.append([dict(r, **{field: value}) if r is row else r for r in self.rows])
        for i, rows in enumerate(variants):
            with self.subTest(i=i), self.assertRaises(ValueError):
                build_report(rows, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_existing_reports_are_protected(self):
        path = self.output / "s2-max-itl.svg"
        path.write_text("previous")
        with self.assertRaises(FileExistsError):
            build_report(self.rows, self.output)
        self.assertEqual(path.read_text(), "previous")
        self.assertEqual(list(self.output.iterdir()), [path])

    def test_matching_burst_is_not_a_poisson_run(self):
        rows = [dict(row, requests=[dict(r, arrival_s=0) for r in row["requests"]])
                if row["case"] == "S1" else row for row in self.rows]
        with self.assertRaisesRegex(ValueError, "Poisson arrival times"):
            build_report(rows, self.output)
