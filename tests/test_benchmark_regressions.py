"""Regression cases from the 357860a comparison and the CPU benchmark audit."""
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import cli, runner, sweep
from benchmarks.metrics import summarize, write_report
from benchmarks.workload import build_workload, workload_fingerprint


class BenchmarkRegressionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(redirect_stderr(StringIO()))
        stack.enter_context(patch.dict(sys.modules, dict(torch=None, transformers=None, triton=None, flash_attn=None)))
        stack.enter_context(patch("benchmarks.gpu_monitor.subprocess.check_output", side_effect=AssertionError))
        stack.enter_context(patch.object(sweep, "_execute_real", side_effect=AssertionError))
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.config = self.folder / "settings.json"
        self.report = self.folder / "result.json"
        self.config.write_text(json.dumps(dict(simulate=True, num_requests=1, warmup_requests=0,
                                               json_output=str(self.report))))
        self.flags = ["--config", str(self.config)]

    def test_preview_ignores_configured_measurement_output(self):
        cli.main(self.flags)
        original = self.report.read_bytes()
        self.assertIn("requests", json.loads(original))
        cli.main([*self.flags, "--dry-run"])
        self.assertEqual(self.report.read_bytes(), original)
        plan = self.folder / "plan.json"
        cli.main([*self.flags, "--dry-run", "--json-output", str(plan)])
        self.assertIn("runs", json.loads(plan.read_text()))

    def test_existing_output_requires_explicit_overwrite_before_starting_engine(self):
        self.report.write_text("existing report")
        for options in ([], ["--dry-run", "--json-output", str(self.report)]):
            with self.subTest(options=options), patch.object(runner, "benchmark", side_effect=AssertionError):
                with self.assertRaises(SystemExit):
                    cli.main(self.flags + options)
                self.assertEqual(self.report.read_text(), "existing report")
        cli.main([*self.flags, "--overwrite"])
        self.assertIn("requests", json.loads(self.report.read_text()))

    def test_config_cannot_be_replaced_even_via_link_or_overwrite_flag(self):
        original = self.config.read_bytes()
        symbolic = self.folder / "alias.json"
        symbolic.symlink_to(self.config)
        hard = self.folder / "hard.json"
        hard.hardlink_to(self.config)
        for target in (self.config, symbolic, hard):
            for mode in ([], ["--dry-run"]):
                with self.subTest(target=target, mode=mode), self.assertRaises(SystemExit):
                    cli.main([*self.flags, *mode, "--json-output", str(target), "--overwrite"])
                self.assertTrue(target.samefile(self.config))
                self.assertEqual(original, self.config.read_bytes())

    def test_config_alias_is_rejected_before_creating_missing_parents(self):
        symbolic = self.folder / "alias.json"
        symbolic.symlink_to(self.config)
        hard = self.folder / "hard.json"
        hard.hardlink_to(self.config)
        missing = self.folder / "absent"
        original = self.config.read_bytes()
        for alias in (self.config, symbolic, hard):
            target = missing / ".." / alias.name
            for mode in ([], ["--dry-run"]):
                with self.subTest(alias=alias, mode=mode), \
                        patch.object(runner, "benchmark", side_effect=AssertionError), \
                        patch.object(sweep, "make_plan", side_effect=AssertionError):
                    with self.assertRaises(SystemExit):
                        cli.main([*self.flags, *mode, "--json-output", str(target), "--overwrite"])
                    self.assertFalse(missing.exists())
                    self.assertTrue(alias.samefile(self.config))
                    self.assertEqual(original, self.config.read_bytes())

    def test_config_link_created_during_serialization_is_protected(self):
        original = self.config.read_bytes()
        dump = json.dump
        for mode, target in (([], self.report), (["--dry-run"], self.folder / "preview.json")):
            def publish_link(*args, **kwargs):
                dump(*args, **kwargs)
                target.hardlink_to(self.config)

            with self.subTest(mode=mode), patch.object(json, "dump", side_effect=publish_link):
                with self.assertRaisesRegex(ValueError, "configuration"):
                    cli.main([*self.flags, *mode, "--json-output", str(target), "--overwrite"])
                self.assertTrue(target.samefile(self.config))
                self.assertEqual(original, self.config.read_bytes())
        self.assertEqual(len(list(self.folder.iterdir())), 3)

    def test_concurrent_writer_cannot_be_replaced_by_default_publication(self):
        self.report.write_text("created during measurement")
        with self.assertRaises(FileExistsError):
            write_report(self.report, {"overwritten": True}, overwrite=False)
        self.assertEqual(self.report.read_text(), "created during measurement")
        self.assertEqual(set(self.folder.iterdir()), {self.report, self.config})

    def test_resume_protects_configuration_at_generated_matrix_paths(self):
        output = self.folder / "matrix"
        options = dict(simulate=True, num_requests=1, warmup_requests=0, output_dir=str(output))
        self.config.write_text(json.dumps(options))
        cli.main(self.flags)
        for path in (output / "summary.json", next((output / "runs").glob("*.json"))):
            path.write_text(json.dumps(options))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "configuration"):
                cli.main(["--config", str(path), "--resume"])
            self.assertEqual(json.loads(path.read_text()), options)

    def test_overwrite_cannot_be_enabled_by_configuration(self):
        self.report.write_text("existing report")
        self.config.write_text(json.dumps(dict(simulate=True, json_output=str(self.report), overwrite=True)))
        with self.assertRaises(SystemExit):
            cli.main(self.flags)
        self.assertEqual(self.report.read_text(), "existing report")

    def test_legacy_measured_workloads_match_original_scripts(self):
        # Hash all prompt IDs, target lengths and arrival times generated using
        # 357860a:bench.py:9-18 and 357860a:serving_bench.py:13-14,55,92-98.
        for offline, expected in (
            (True, "f2e84f21b092550596ae7d630a662f0937c77d3b0c6b178f4837961d98319116"),
            (False, "5679846353c6ee04d4b3c04950af425ffcd101ade97d30ff6018b975520074f9"),
        ):
            with self.subTest(offline=offline):
                args = cli.parse_args(["--simulate", "--legacy-workload"], offline=offline)
                requests = build_workload(args)
                self.assertEqual(workload_fingerprint(requests), expected)
                args.warmup_requests = 0
                self.assertEqual(build_workload(args), requests)
                if offline:
                    self.assertEqual(sum(len(r.prompt) for r in requests), 142827)
                    self.assertEqual(sum(r.output_len for r in requests), 133966)
                else:
                    self.assertAlmostEqual(requests[0].arrival_s, 0.09799479599563556)

    def test_legacy_rejects_incompatible_options(self):
        for offline, flags in (
            (True, ["--random-input-len", "8"]), (False, ["--shared-prefix-len", "2"]),
            (False, ["--length-mix", "1:2:1"]), (False, ["--seed", str(2**32 - 1), "--repeat", "2"]),
        ):
            with self.subTest(offline=offline, flags=flags), self.assertRaises(SystemExit):
                cli.parse_args(["--simulate", "--legacy-workload", *flags], offline=offline)

    def test_slo_boundary_uses_nanosecond_precision(self):
        args = cli.parse_args("--simulate --num-requests 100 --random-input-len 1 --random-output-len 2 "
                              "--request-rate 1 --warmup-requests 0 --slo-tpot-ms 1.01".split())
        report = runner.benchmark(args)
        self.assertEqual(report["system"]["max_batch_size"], 1)
        self.assertEqual(report["summary"]["slo_passed"], 100)
        rows = [dict(report["requests"][0], tpot_ms=t) for t in (1.009999, 1.01, 1.010001)]
        self.assertEqual(summarize(rows, 1, {"tpot_ms": 1.01})["slo_passed"], 2)

    def test_resume_cannot_pair_different_runtime_limits(self):
        for key, value in (("num_kvcache_blocks", 4), ("max_model_len", 512)):
            with self.subTest(key=key):
                folder = self.folder / key
                flags = ["--simulate", "--output-dir", str(folder), "--ablation", "scheduling",
                         "--num-requests", "8", "--random-input-len", "260", "--random-output-len", "8",
                         "--warmup-requests", "0", "--request-rate", "0", "--num-kvcache-blocks", "128"]
                plan = sweep.make_plan(cli.parse_args(flags))
                folder.mkdir()
                write_report(folder / "plan.json", plan)
                sweep._execute_group(folder, plan["runs"][:1])

                @contextmanager
                def restarted(settings):
                    # The request settings on disk stay the same, but the engine's
                    # actual available capacity or effective context limit changes.
                    setattr(settings, key, value)
                    with runner.engine_session(settings) as session:
                        yield session

                with patch.object(sweep, "engine_session", restarted), self.assertRaises(SystemExit):
                    cli.main([*flags, "--resume"])
                groups = json.loads((folder / "summary.json").read_text())["groups"]
                self.assertEqual(groups[0]["kv_blocks_total"], 128)
                for group in groups[1:]:
                    self.assertEqual(group["paired_runs"], 0)
                    self.assertEqual(group["resource_mismatches"], 1)
                    self.assertIsNone(group["output_tokens_per_s_delta_pct_median"])
