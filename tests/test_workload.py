"""Length and replay contracts for the CPU workload generator."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from random import Random
import unittest

import numpy as np

from benchmarks.workload import (
    add_length_args,
    build_workload,
    make_prompts,
    validate_lengths,
    workload_fingerprint,
)


def args_for(options="", **overrides):
    parser = argparse.ArgumentParser()
    add_length_args(parser)
    parser.set_defaults(num_requests=12, warmup_requests=3, max_model_len=4096, chunked_prefill=True,
                        max_num_batched_tokens=128, simulate=True, num_kvcache_blocks=32, seed=11,
                        request_rate=8.0)
    args = parser.parse_args(options.split())
    vars(args).update(overrides)
    validate_lengths(args)
    return args


class WorkloadTests(unittest.TestCase):
    def test_fixed_defaults_preserve_old_tokens_and_arrivals(self):
        defaults = args_for()
        self.assertEqual((defaults.random_input_len, defaults.random_output_len), (128, 128))
        args = args_for("--random-input-len 5 --random-output-len 3 --shared-prefix-len 2")
        rng = Random(args.seed)
        prefix = [rng.randint(0, 10000) for _ in range(2)]
        expected = [prefix + [rng.randint(0, 10000) for _ in range(3)] for _ in range(args.num_requests)]
        arrivals = np.random.default_rng(args.seed).exponential(1 / 8, args.num_requests).cumsum().tolist()
        requests = build_workload(args)
        self.assertEqual([r.prompt for r in requests], expected)
        self.assertEqual(make_prompts(args.num_requests, 5, 2, args.seed), expected)
        self.assertEqual([r.arrival_s for r in requests], arrivals)
        self.assertTrue(all(r.output_len == 3 and r.profile == "5:3" for r in requests))

    def test_weighted_largest_remainder_and_seeded_order(self):
        options = "--length-mix 3:1:0.6 6:2:0.3 9:4:0.1 --shared-prefix-len 3"
        args = args_for(options, num_requests=17)
        rows = build_workload(args)
        profiles = [r.profile for r in rows]
        self.assertEqual(Counter(profiles), {"3:1": 10, "6:2": 5, "9:4": 2})
        self.assertTrue(all(r.profile == f"{len(r.prompt)}:{r.output_len}" for r in rows))
        self.assertTrue(all(r.prompt[:3] == rows[0].prompt[:3] for r in rows))
        self.assertEqual(rows, build_workload(args))
        args.seed += 1
        self.assertNotEqual([r.profile for r in build_workload(args)], profiles)
        # Only two requests. All three weights tie, so declaration order breaks the tie.
        tiny = args_for("--length-mix 3:1:1 2:2:1 1:3:1", num_requests=2)
        self.assertEqual({r.profile for r in build_workload(tiny)}, {"3:1", "2:2"})

    def test_uniform_inclusive_and_independent_streams(self):
        inputs = "--input-len-distribution uniform --min-input-len 4 --max-input-len 6"
        outputs = "--output-len-distribution uniform --min-output-len 1 --max-output-len 3"
        args = args_for(f"{inputs} {outputs}", num_requests=50)
        rows = build_workload(args)
        self.assertIsNone(args.random_input_len)
        self.assertIsNone(args.random_output_len)
        self.assertEqual({len(r.prompt) for r in rows}, {4, 5, 6})
        self.assertEqual({r.output_len for r in rows}, {1, 2, 3})
        self.assertTrue(all(r.profile == "uniform" for r in rows))
        fixed_output = build_workload(args_for(inputs, num_requests=50))
        fixed_input = build_workload(args_for(outputs, num_requests=50))
        self.assertEqual([r.prompt for r in rows], [r.prompt for r in fixed_output])
        self.assertEqual([r.output_len for r in rows], [r.output_len for r in fixed_input])
        self.assertEqual([r.arrival_s for r in rows], [r.arrival_s for r in fixed_input])

    def test_changing_rate_and_warmup_preserves_content(self):
        args = args_for("--length-mix 256:2:1 513:5:1 --shared-prefix-len 256")
        regular = build_workload(args)
        warmup = build_workload(args, warmup=True)
        self.assertEqual(len(warmup), args.warmup_requests)
        self.assertTrue(all(r.arrival_s == 0 and r.prompt[:256] != regular[0].prompt[:256] for r in warmup))
        self.assertNotEqual(warmup[0].prompt[:256], warmup[1].prompt[:256])
        args.warmup_requests = 0
        self.assertEqual(build_workload(args, warmup=True), [])
        self.assertEqual(build_workload(args), regular)
        for rate in (0, float("inf")):
            args.request_rate = rate
            self.assertEqual(build_workload(args), [replace(r, arrival_s=0.0) for r in regular])

    def test_workload_fingerprint_tracks_actual_inputs_in_order(self):
        rows = build_workload(args_for("--random-input-len 3"))
        fingerprint = workload_fingerprint(rows)
        self.assertEqual(fingerprint, workload_fingerprint(build_workload(args_for("--random-input-len 3"))))
        self.assertNotEqual(fingerprint, workload_fingerprint(rows[::-1]))
        for change in (dict(output_len=1), dict(prompt=[-1, 0, 1]), dict(arrival_s=99.0)):
            changed = [replace(rows[0], **change), *rows[1:]]
            self.assertNotEqual(fingerprint, workload_fingerprint(changed))

    def test_validation_uses_paired_maxima_and_is_idempotent(self):
        # Both possible pairs need exactly 256 KV slots and a final token.
        cases = ["--length-mix 1:256:1 256:1:1", "--random-input-len 256 --random-output-len 1",
                 "--input-len-distribution uniform --min-input-len 1 --max-input-len 129"]
        for options in cases:
            with self.subTest(options=options):
                args = args_for(options, max_model_len=257, num_kvcache_blocks=1)
                before = json.dumps(vars(args), allow_nan=False)
                validate_lengths(args)
                self.assertEqual(before, json.dumps(vars(args), allow_nan=False))
        for settings in (dict(max_model_len=256), dict(num_kvcache_blocks=1), dict(chunked_prefill=False)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                args_for("--length-mix 128:1:99 256:2:1", num_requests=1, **settings)

    def test_invalid_lengths(self):
        cases = [
            "--random-input-len 0", "--random-output-len -2", "--min-output-len 2",
            "--output-len-distribution uniform --min-output-len 1",
            "--input-len-distribution uniform --min-input-len 5 --max-input-len 4",
            "--input-len-distribution uniform --min-input-len 3 --max-input-len 4 --random-input-len 4",
            "--shared-prefix-len -1", "--shared-prefix-len 4 --length-mix 3:2:5 5:6:1",
            "--length-mix 1:2:3 --output-len-distribution fixed",
            "--length-mix 1:2:3 --random-input-len 1",
            "--length-mix 1:2", "--length-mix 0:2:1", "--length-mix 2:3:0",
            "--length-mix 1:2:nan", "--length-mix 1:2:inf", "--length-mix 1:2:1 1:2:2",
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                args_for(options)


if __name__ == "__main__":
    unittest.main()
