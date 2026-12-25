"""Exercise the GPU replay contracts with the real CPU scheduler in normal CI."""
import unittest
from unittest.mock import patch

from benchmarks.workload import make_prompts
from nanovllm import LLM
from tests.gpu.cases import Case, cases_for, check_case
from tests.gpu.replay import Replay, check_cpu


class GPUCaseTests(unittest.TestCase):
    def replay(self, group, name):
        case = next(c for c in cases_for(group) if c.name == name)
        engine = LLM.simulated(clock=lambda: 0., advance=lambda dt: None,
                               max_num_batched_tokens=2048, max_num_seqs=32, max_model_len=4096, chunked_prefill=True)
        self.addCleanup(engine.exit)
        replay = Replay(engine, case, capture=False, graph=False)
        metrics = replay.run()
        return case, replay.steps, metrics

    def test_fixed_histories_must_fit_before_replacing_the_scheduler(self):
        engine = LLM.simulated(clock=lambda: 0., advance=lambda dt: None)
        self.addCleanup(engine.exit)
        original = engine.scheduler
        for case, reason in [
            (Case("short-context", [[1] * 256], [[2, 3]], budget=257), "max_model_len"),
            (Case("short-cache", [[1] * 256], [[2, 3]], logical_blocks=1), "KV cache"),
        ]:
            with self.subTest(case=case.name), self.assertRaisesRegex(ValueError, reason):
                Replay(engine, case, capture=False, graph=False).run()
            self.assertIs(engine.scheduler, original)
            self.assertEqual(engine.get_metrics()["accepted_requests"], 0)
        case = Case("exact-fit", [[1] * 256], [[2]], budget=257, logical_blocks=1)
        result = Replay(engine, case, capture=False, graph=False).run()
        self.assertEqual(result["output_tokens"], 1)
        self.assertEqual(engine.scheduler.max_model_len, 257)
        self.assertEqual(engine._scheduler_config.max_model_len, original.max_model_len)

    def test_all_suites_with_no_device_or_model_imports(self):
        names = set()
        with patch.dict("sys.modules", dict.fromkeys(("torch", "transformers", "flash_attn", "triton"))):
            for group in ("baseline", "prefix", "chunk", "pressure", "graph", "large"):
                cases = cases_for(group)
                self.assertEqual(cases, cases_for(group))
                for case in cases:
                    self.assertNotIn(case.name, names)
                    names.add(case.name)
                    self.assertEqual(len(case.prompts), len(case.arrivals))
                    for prompt, target in zip(case.prompts, case.outputs, strict=True):
                        self.assertTrue(prompt and target)
                        self.assertTrue(all(1 <= t <= 10_000 for t in prompt + target))
                        if group != "large":
                            self.assertLessEqual(len(prompt) + len(target), 4096)
                            self.assertLessEqual(case.max_seqs, 32)
                            self.assertLessEqual(case.budget, 2048)
                results = check_cpu(cases)
                self.assertEqual(len(results), len(cases))
                self.assertGreater(sum(r["samples"] for r in results.values()), 0)

    def test_cold_controls_match_shared_histories_and_benchmark(self):
        cases = {c.name: c for c in cases_for("prefix")}
        self.assertEqual(cases["shared-3"].prompts, make_prompts(3, 513, 512, 100))
        for cap in (1, 2, 3):
            case = cases[f"shared-{cap}"]
            for i in range(3):
                cold = cases[f"cold-{i}"]
                self.assertEqual((cold.prompts, cold.outputs), ([case.prompts[i]], [case.outputs[i]]))
            result = check_cpu([case])[case.name]
            self.assertEqual((result["prefill"], result["decode"], result["samples"]), (515, 21, 24))
            self.assertEqual(result["cache"]["intra_batch_tokens"], (cap - 1) * 512)
            self.assertEqual(result["cache"]["inter_batch_tokens"], (3 - cap) * 512)

    def test_trace_rejects_wrong_sample_and_replay_length(self):
        case, steps, metrics = self.replay("chunk", "mixed")
        steps[0]["rows"][1]["sample"] = True
        with self.assertRaisesRegex(AssertionError, "sample"):
            check_case(case, steps, metrics)
        case, steps, metrics = self.replay("pressure", "seed-7944")
        steps[3]["rows"][0].update(cached=512, new=258)
        with self.assertRaisesRegex(AssertionError, "step 4"):
            check_case(case, steps, metrics)

    def test_trace_rejects_stale_block_reference_or_counter(self):
        case, steps, metrics = self.replay("prefix", "shared-3")
        row = steps[0]["rows"][1]
        with patch.dict(row, refs=[1, 3, 1]), self.assertRaisesRegex(AssertionError, "references"):
            check_case(case, steps, metrics)
        # Two equally sized private tails must not be exchanged on decode.
        b, c = steps[1]["rows"][1:]
        b["table"][-1], c["table"][-1] = c["table"][-1], b["table"][-1]
        with self.assertRaisesRegex(AssertionError, "stale KV"):
            check_case(case, steps, metrics)
        case, steps, metrics = self.replay("chunk", "chunk-prefix")
        metrics["cache"]["intra_batch_tokens"] = 512
        with self.assertRaisesRegex(AssertionError, "intra_batch_tokens"):
            check_case(case, steps, metrics)

    def test_actual_graph_bucket_required_only_for_decode(self):
        for name, expected in (("graph-3", [None, 4, 4]), ("graph-7", [None, 8, 8]),
                               ("graph-17", [None, 32, 32]), ("graph-mixed", [None, None, None, 2])):
            case, steps, metrics = self.replay("graph", name)
            for step, bucket in zip(steps, expected, strict=True):
                step.update(graph_enabled=True, graph_bucket=bucket)
            check_case(case, steps, metrics)
            for step in steps:
                wrong = None if step["graph_bucket"] else 1
                with patch.dict(step, graph_bucket=wrong), self.assertRaisesRegex(AssertionError, "graph bucket"):
                    check_case(case, steps, metrics)
