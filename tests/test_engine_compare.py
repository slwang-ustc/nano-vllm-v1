"""CPU-only checks for the two-checkout comparison protocol."""
import contextlib
from collections import Counter
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.engine_compare import run
from benchmarks.engine_compare.__main__ import main
from benchmarks.engine_compare.workloads import D1_FINGERPRINT, ORDER, SEEDS, pilot, round_cases


class EngineCompareTests(unittest.TestCase):
    def test_s3_separate_burst_and_poisson(self):
        burst, = pilot("s3")
        poisson, = round_cases(100, 5, "s3")
        self.assertEqual((burst["case"], burst["seed"]), ("calibration", 90))
        self.assertEqual(burst["fingerprint"], "0791c580f76d3c8b4c895d00363e41e62f14d93fedd890877715fb984c72f7fd")
        self.assertTrue(all(r["arrival_s"] == 0 for r in burst["requests"]))
        self.assertEqual((poisson["case"], poisson["seed"], poisson["request_rate"]), ("S3", 100, 5))
        times = [r["arrival_s"] for r in poisson["requests"]]
        self.assertTrue(all(x < y for x, y in zip(times, times[1:])))
        for case in (burst, poisson):
            self.assertFalse(case["offline"])
            self.assertEqual(case["max_num_seqs"], 1024)
            self.assertEqual(Counter((len(r["prompt"]), r["output_len"]) for r in case["requests"]),
                             {(128, 64): 512, (512, 128): 320, (3072, 32): 192})
        rows = [dict(case="calibration", engine=e, elapsed_s=s, completed_requests=1024, physical_kv_blocks=896)
                for e, s in [("A", 128), ("B", 256)]]
        self.assertEqual(run.calibrate(rows, "s3")["request_rate"], 3.6)
        with self.assertRaises(ValueError):
            run.calibrate(rows)

    def test_shared_streams_and_arrivals(self):
        self.assertEqual(ORDER, ("AB", "BA", "AB", "BA"))
        self.assertEqual(SEEDS, (100, 101, 102, 103))
        d2, s2, s1, d1 = round_cases(100, 4)
        self.assertEqual(d1["fingerprint"], D1_FINGERPRINT)
        self.assertEqual([c["max_num_seqs"] for c in (d1, d2, s1, s2)], [256, 64, 128, 24])
        self.assertTrue(d2["offline"] and d1["offline"])
        self.assertFalse(s2["offline"] or s1["offline"])
        self.assertEqual([r["arrival_s"] for r in s2["requests"]], [0] * 16 + [0.5] * 8)
        self.assertNotEqual(s2["requests"][0]["prompt"], s2["requests"][16]["prompt"][:128])
        eight = round_cases(100, 8)[2]
        for first, second in zip(s1["requests"], eight["requests"], strict=True):
            self.assertEqual(first["prompt"], second["prompt"])
            self.assertEqual(first["arrival_s"], second["arrival_s"] * 2)
        self.assertNotEqual(s1["fingerprint"], eight["fingerprint"])
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                round_cases(100, rate)

    def test_calibration_uses_smaller_pool_and_slower_throughput(self):
        burst = pilot()[-1]
        self.assertEqual(burst["case"], "calibration")
        self.assertTrue(all(r["arrival_s"] == 0 for r in burst["requests"]))
        a, b = [dict(case="calibration", engine=e, elapsed_s=s, completed_requests=128, physical_kv_blocks=k)
                for e, s, k in [("A", 16, 900), ("B", 8, 899)]]
        result = run.calibrate([a, b])
        self.assertEqual(result["request_rate"], 6.4)
        self.assertEqual(result["kv_blocks"], 899)
        with self.assertRaises(ValueError):
            run.calibrate([a, a])

    def test_plan_requires_distinct_checkout_and_never_probes_device(self):
        with patch.object(run, "_idle", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "separate"):
                main(["plan", "--baseline-repo", str(run.ROOT)])
            with patch.object(run, "_source", side_effect=lambda p: dict(repo=str(p))):
                with contextlib.redirect_stdout(StringIO()) as output:
                    main(["plan", "--baseline-repo", str(run.ROOT.parent)])
            self.assertIn(D1_FINGERPRINT, output.getvalue())

    def test_mask_and_health(self):
        with patch.dict("os.environ", CUDA_VISIBLE_DEVICES=""):
            with self.assertRaisesRegex(RuntimeError, "mask"):
                run._idle(0)
        with patch.object(run, "select_devices", return_value=[{}]), patch.object(run, "_check_port"):
            with patch.object(run.subprocess, "check_output", return_value="Drain and Reset, 0, 1, Yes, No"):
                with self.assertRaises(RuntimeError):
                    run._idle(0)
            with patch.object(run.subprocess, "check_output", return_value="None, 0, 0, No, No"):
                self.assertEqual(len(run._idle(0)["health"]), 5)

    def test_reuse_only_sealed_pairs(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "partial-A").mkdir()
            args = (output, {}, "round-1", [], "AB", 800)
            with self.assertRaisesRegex(ValueError, "Missing pair"):
                run._phase(*args, execute=False, runtimes=[])
            with patch.object(run, "_pair") as pair, patch.object(run, "_validated", return_value=[]):
                run._phase(*args, execute=True, runtimes=[])
                run._phase(*args, execute=True, runtimes=[])
                pair.assert_called_once()
                folder = output / run.read(output / "round-1.json")["attempt"]
                run.write(folder / "unexpected.json", {})
                with self.assertRaisesRegex(ValueError, "Modified"):
                    run._phase(*args, execute=False, runtimes=[])

    def test_atomic_marker_preserves_existing_results(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            run.write(path, {"first": True})
            with self.assertRaises(FileExistsError):
                run.write(path, {"first": False})
            self.assertEqual(run.read(path), {"first": True})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_changed_sources_or_model_stop_pair(self):
        with patch.object(run, "_source", return_value={"repo": "engine"}), \
                patch.object(run, "_tools_digest", return_value="tools"), \
                patch.object(run, "inspect_model", return_value={"model": "model"}):
            data = dict(engines={"A": {"repo": "engine"}}, model={"model": "model"}, tool_sha256="tools")
            run._check_inputs(data, "A")
            for changes in (dict(engines={"A": {"repo": "other"}}), dict(tool_sha256="other"),
                            dict(model={"model": "other"})):
                with self.assertRaisesRegex(ValueError, "changed"):
                    run._check_inputs({**data, **changes}, "A")

    def test_report_command_forwards_chart_language(self):
        with patch("benchmarks.engine_compare.__main__.collect", return_value=[1]), \
                patch("benchmarks.engine_compare.report.build_report") as build:
            main(["report", "--input-dir", "source", "--output-dir", "charts", "--chart-language", "en"])
            build.assert_called_once_with([1], Path("charts"), chart_language="en")

    def test_report_recovers_after_interrupted_publication(self):
        def build(rows, path, *, chart_language):
            self.assertEqual(chart_language, "en")
            path.mkdir()
            run.write(path / "summary.json", rows)

        with TemporaryDirectory() as tmp, patch("benchmarks.engine_compare.report.build_report", side_effect=build), \
                contextlib.redirect_stdout(StringIO()):
            out = Path(tmp)
            (out / "report").mkdir()
            run.write(out / "report" / "summary.json", [1])
            run.publish_report([1], out, chart_language="en")
            self.assertIn("report/summary.json", (out / "SHA256SUMS").read_text())
            run.publish_report([1], out, chart_language="en")
            with self.assertRaisesRegex(ValueError, "differs"):
                run.publish_report([2], out, chart_language="en")
            self.assertEqual(run.read(out / "report" / "summary.json"), [1])
