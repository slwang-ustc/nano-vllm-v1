"""Plan validation does not require a model, inference engine or device."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.cli import parse_args
from benchmarks.sweep import make_plan


class MatrixCLITests(unittest.TestCase):
    def test_legacy_single_and_offline_defaults(self):
        args = parse_args("--simulate --random-input-len 64 --random-output-len 2 --request-rate inf".split())
        self.assertFalse(args.matrix)
        self.assertEqual(args.max_num_batched_tokens, 40960)
        self.assertEqual((args.random_input_len, args.random_output_len, args.request_rate), (64, 2, 0))
        offline = parse_args(["--simulate"], offline=True)
        self.assertFalse(offline.matrix)
        self.assertEqual((offline.request_rate, offline.seed, offline.warmup_requests), (0, 0, 1))
        self.assertEqual((offline.max_num_seqs, offline.max_num_batched_tokens), (512, 16384))
        for side in ("input", "output"):
            self.assertEqual(getattr(offline, f"{side}_len_distribution"), "uniform")
            self.assertEqual(getattr(offline, f"min_{side}_len"), 100)
            self.assertEqual(getattr(offline, f"max_{side}_len"), 1024)

    def test_automatic_token_budget_is_resolved_per_point(self):
        for flags, expected in [("", 40960), ("--chunked-prefill", 2048), ("--dynamic-chunked-prefill", 2048),
                                ("--adaptive-batching", 40960), ("--ablation scheduling", 2048)]:
            with self.subTest(flags=flags):
                args = parse_args(f"--dry-run --max-num-seqs-list 8 42000 {flags}".split())
                configs = [r["config"] for r in make_plan(args)["runs"]]
                self.assertEqual({(c["max_num_seqs"], c["max_num_batched_tokens"]) for c in configs},
                                 {(8, expected), (42000, 42000)})

    def test_explicit_budget_in_file_and_cli_is_never_raised(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "budget.json"
            path.write_text(json.dumps(dict(simulate=True, max_model_len=512, max_num_seqs=32,
                                            max_num_batched_tokens_list=[512, 511])))
            flags = ["--config", str(path)]
            for extra, field in [([], "--max-model-len"),
                                 (["--chunked-prefill", "--max-num-seqs-list", "1", "512"], "--max-num-seqs"),
                                 (["--chunked-prefill", "--max-num-batched-tokens", "31"], "--max-num-seqs")]:
                with self.subTest(extra=extra), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    parse_args(flags + extra)
                self.assertIn(field, err.getvalue().split("error:")[-1])
            self.assertEqual(parse_args(flags + ["--max-num-batched-tokens", "512"]).max_num_batched_tokens, 512)
            plans = make_plan(parse_args(flags + ["--chunked-prefill"]))
            self.assertEqual([r["config"]["max_num_batched_tokens"] for r in plans["runs"]], [512, 511])

    def test_axis_normalization_and_cartesian_product(self):
        args = parse_args("--simulate --request-rate-list inf 8 0 8.0 --max-num-seqs-list 4 4 8 "
                          "--input-len-list 32 64 32 --random-output-len-list 7 7".split())
        self.assertEqual(args.sweep["request_rate"], [0, 8])
        plan = make_plan(args)
        self.assertEqual(plan["total_runs"], 8)
        configs = [run["config"] for run in plan["runs"]]
        self.assertEqual({(c["request_rate"], c["max_num_seqs"], c["random_input_len"],
                           c["random_output_len"]) for c in configs},
                         {(r, n, i, 7) for r in (0, 8) for n in (4, 8) for i in (32, 64)})
        self.assertEqual(json.loads(json.dumps(plan, allow_nan=False)), plan)

    def test_reject_conflicts_and_invalid_late_points(self):
        cases = [
            "--simulate --request-rate 2 --request-rate-list 1 2",
            "--simulate --request-rate-list 1 nan", "--simulate --max-num-seqs-list 1 0",
            "--simulate --max-num-batched-tokens-list 512 127",
            "--simulate --tensor-parallel-size-list 1 2", "--dry-run --tensor-parallel-size-list 1 9",
            "--dry-run --gpu-memory-utilization-list 0.5 1.1",
            "--simulate --num-kvcache-blocks-list 8 1 --length-mix 16:1:99 256:2:1",
            "--simulate --length-mix 32:1:1 --input-len-list 16 32",
            "--simulate --input-len-distribution uniform --min-input-len 1 --max-input-len 20 "
            "--output-len-list 1 8 --max-model-len 25",
            "--simulate --max-num-seqs-list", "--simulate --repeat 0",
            "--simulate --repeat 2 --json-output single.json",
            "--simulate --ablation scheduling --adaptive-batching",
            "--simulate --ablation scheduling --no-dynamic-chunked-prefill",
            "--simulate --ablation scheduling --no-chunked-prefill",
        ]
        for flags in cases:
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(flags.split())

    def test_config_overrides_between_scalar_and_list(self):
        config = dict(simulate=True, request_rate_list=[4, 8], random_input_len=16,
                      output_len_list=[2, 4], adaptive_batching=True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "base.json"
            path.write_text(json.dumps(config))
            args = parse_args(["--config", str(path), "--request-rate=0", "--input-len-list", "32", "64",
                               "--random-output-len", "1", "--no-adaptive-batching"])
        rows = [trial["config"] for trial in make_plan(args)["runs"]]
        self.assertEqual([c["random_input_len"] for c in rows], [32, 64])
        self.assertTrue(all(c["request_rate"] == 0 and c["random_output_len"] == 1
                            and not c["adaptive_batching"] for c in rows))

    @unittest.skipUnless(find_spec("yaml"), "PyYAML not installed")
    def test_yaml_mixed_length_config(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "workload.yaml"
            path.write_text('simulate: true\nlength-mix: ["16:1:2", "128:4:1"]\nrequest-rate: 2\n')
            args = parse_args(["--config", str(path), "--request-rate-list", "0", "8"])
        configs = [trial["config"] for trial in make_plan(args)["runs"]]
        self.assertEqual([c["request_rate"] for c in configs], [0, 8])
        self.assertTrue(all(c["length_mix"] == ["16:1:2", "128:4:1"] for c in configs))

    def test_paired_seeds_and_policy_rotation(self):
        args = parse_args("--simulate --ablation scheduling --repeat 4 --seed 27 --length-mix 8:1:3 513:8:1 "
                          "--max-num-seqs 16 --max-num-batched-tokens-list 64 128".split())
        plan = make_plan(args)
        self.assertEqual(plan["total_runs"], 32)
        self.assertEqual(len({r["run_id"] for r in plan["runs"]}), 32)
        policies = ["static", "adaptive", "dynamic", "both"]
        for start in range(0, 32, 4):
            group = plan["runs"][start:start + 4]
            offset = (start // 4) % 4
            self.assertEqual([r["policy"] for r in group], policies[offset:] + policies[:offset])
            for row in group:
                c = row["config"]
                self.assertEqual((row["repeat"], row["seed"], c["seed"]), (offset + 1, 27 + offset, 27 + offset))
                self.assertTrue(c["chunked_prefill"])
                self.assertEqual(c["adaptive_batching"], row["policy"] in ("adaptive", "both"))
                self.assertEqual(c["dynamic_chunked_prefill"], row["policy"] in ("dynamic", "both"))

    def test_dry_run_needs_no_model_engine_or_devices(self):
        blocked = dict.fromkeys(("nanovllm", "torch", "transformers", "flash_attn", "triton"))
        with (patch.dict(sys.modules, blocked), patch("subprocess.check_output", side_effect=AssertionError),
              patch("benchmarks.sweep.run_matrix", side_effect=AssertionError),
              patch("benchmarks.runner.benchmark", side_effect=AssertionError),
              patch("benchmarks.sweep.build_workload", side_effect=AssertionError),
              redirect_stdout(StringIO()) as output, TemporaryDirectory() as folder):
            import serving_bench

            path = Path(folder) / "plan.json"
            serving_bench.main(["--dry-run", "--tensor-parallel-size-list", "1", "8",
                                "--gpu-memory-utilization-list", "0.5", "0.9", "--json-output", str(path)])
            plan = json.loads(path.read_text())
        self.assertIn("DRY RUN", output.getvalue())
        self.assertEqual((plan["mode"], plan["total_runs"]), ("inference", 4))


if __name__ == "__main__":
    unittest.main()
