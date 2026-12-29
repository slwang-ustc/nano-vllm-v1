"""Control-plane checks for the isolated eager comparison worker."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID

from benchmarks.engine_compare.worker import _online, check_sources, cuda_uuid, engine_settings, measure, read_cases, reset
from benchmarks.runner import SimulationClock
from benchmarks.workload import workload_fingerprint
from nanovllm import LLM, SamplingParams


def request(length, output, arrival=0):
    return dict(prompt=[7] * length, output_len=output, arrival_s=arrival)


class CompareWorkerTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimulationClock()
        self.engine = LLM.simulated(clock=self.clock, advance=self.clock.advance,
                                    max_num_seqs=4, max_num_batched_tokens=4,
                                    num_kvcache_blocks=16, chunked_prefill=True)
        self.addCleanup(self.engine.exit)
        self.engine.model_runner.config = self.engine._scheduler_config
        self.syncs = []

    def test_only_v1_receives_chunked_settings_for_preflight_and_execution(self):
        for limit in (256, 1024):
            original = engine_settings("A", limit)
            v1 = engine_settings("B", limit)
            self.assertNotIn("chunked_prefill", original)
            self.assertTrue(v1["chunked_prefill"])
            self.assertEqual(v1["max_num_seqs"], limit)
            self.assertLess(v1["max_num_batched_tokens"], v1["max_model_len"])
            self.assertEqual({k: v1[k] for k in original}, original)

    def trial(self, *requests, name="S1"):
        case = dict(case=name, offline=name.startswith("D"), requests=requests)
        return measure(self.engine, case, SamplingParams, 128, lambda: self.syncs.append(self.clock()),
                       clock=self.clock, sleep=self.clock.advance)

    def test_online_records_emitted_tokens_in_input_order(self):
        # A's add_request returns None and step only reports final sequences.
        add = self.engine.add_request

        def submit(*args):
            add(*args)

        with patch.object(self.engine, "add_request", submit):
            result = self.trial(request(6, 4), request(1, 1))
        first, second = result["requests"]
        self.assertEqual([first["workload_index"], second["workload_index"]], [0, 1])
        self.assertEqual(result["steps"], 5)
        self.assertEqual(len(self.syncs), 2)
        self.assertEqual(result["output_tokens"], 5)
        self.assertAlmostEqual(first["ttft_ms"], 1.04 + 1.03)
        self.assertEqual(first["ttft_ms"], second["ttft_ms"])
        self.assertGreater(first["latency_ms"], second["latency_ms"])
        self.assertAlmostEqual(first["tpot_ms"], 1.01)
        self.assertEqual(len(first["itl_ms"]), 3)
        self.assertEqual(second["itl_ms"], [])
        self.assertIsNone(second["tpot_ms"])
        self.assertNotIn("postprocess", vars(self.engine.scheduler))

    def test_overlap_and_submission_lag_from_planned_time(self):
        result = self.trial(request(1, 4), request(1, 1), request(2, 1, 0.0005), name="S2")
        self.assertEqual(result["overlap_count"], 1)
        last = result["requests"][-1]
        self.assertAlmostEqual(last["submission_lag_ms"], 1.02 - 0.5)
        self.assertAlmostEqual(last["ttft_ms"], 1.02 + 1.03 - 0.5)
        self.assertEqual(last["ttft_ms"], last["latency_ms"])

    def test_burst_counts_preemption_without_double_counting_tokens(self):
        # Fill two blocks in the first step. The first decode needs one more.
        self.engine.model_runner.config.max_num_batched_tokens = 512
        reset(self.engine, 2, 2)
        second = request(256, 3)
        second["prompt"][0] = 8
        result = self.trial(request(256, 3), second, name="calibration")
        self.assertEqual(result["preemptions"], 1)
        self.assertEqual(result["output_tokens"], 6)
        self.assertEqual([len(r["itl_ms"]) for r in result["requests"]], [2, 2])
        self.assertNotIn("_preempt", vars(self.engine.scheduler))
        self.assertFalse(hasattr(self.engine.scheduler, "preempt"))

    def test_original_scheduler_preemption_is_counted_and_hook_restored(self):
        # Exercise the original method name without requiring a second checkout.
        seq = SimpleNamespace(seq_id=1, num_completion_tokens=0)
        waiting = []
        preempt = waiting.append

        def postprocess(seqs):
            seqs[0].num_completion_tokens += 1

        scheduler = SimpleNamespace(waiting=waiting, preempt=preempt, postprocess=postprocess)

        def step():
            scheduler.preempt(waiting.pop())
            scheduler.postprocess([waiting.pop()])
            return [(seq.seq_id, [42])], 1

        engine = SimpleNamespace(scheduler=scheduler, step=step, is_finished=lambda: not waiting,
                                 add_request=lambda prompt, params: waiting.append(seq))
        *_, count = _online(engine, [[7]], [None], [0], lambda: None, self.clock, self.clock.advance)
        self.assertEqual(count, 1)
        self.assertIs(scheduler.preempt, preempt)
        self.assertIs(scheduler.postprocess, postprocess)

    def test_idle_gap_and_arrival_validation(self):
        result = self.trial(request(1, 1), request(1, 1, 0.25))
        self.assertAlmostEqual(result["elapsed_s"], 0.25101)
        self.assertAlmostEqual(result["requests"][-1]["ttft_ms"], 1.01)
        for arrival in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.trial(request(1, 1, arrival))
        with self.assertRaises(ValueError):
            self.trial(request(1, 1, 1), request(1, 1, 0))

    def test_offline_uses_actual_outputs_and_two_synchronizations(self):
        with patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
            result = self.trial(request(2, 5), request(1, 1), name="D1")
        self.assertEqual(self.syncs, [0, result["elapsed_s"]])
        self.assertFalse(generate.call_args.kwargs["use_tqdm"])
        self.assertEqual(result["completed_requests"], 2)
        self.assertEqual(result["output_tokens"], 6)
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertNotIn("ttft_ms", result["requests"][0])

    def test_bad_output_is_rejected(self):
        def generate(*args, **kwargs):
            self.clock.advance(1)
            return [{"token_ids": tokens}]

        with patch.object(self.engine, "generate", generate):
            for tokens in ([], [1, 2], [-1], [128], [True]):
                with self.assertRaisesRegex(RuntimeError, "Invalid output"):
                    self.trial(request(1, 1), name="D1")

    def test_scheduler_reset_preserves_physical_capacity(self):
        self.trial(request(259, 1))
        self.assertTrue(self.engine.scheduler.block_manager.hash_to_block_ids)
        reset(self.engine, 4, 12)
        self.assertEqual(self.engine.model_runner.config.num_kvcache_blocks, 16)
        self.assertEqual(self.engine.scheduler.max_num_seqs, 4)
        self.assertFalse(self.engine.scheduler.block_manager.hash_to_block_ids)
        self.assertEqual(self.engine.get_metrics()["accepted_requests"], 0)
        with self.assertRaises(ValueError):
            reset(self.engine, 4, 17)
        self.engine.add_request([1], SamplingParams(max_tokens=1))
        with self.assertRaises(RuntimeError):
            reset(self.engine, 4, 12)

    def test_reset_checks_original_and_v1_prefix_indexes(self):
        # The original engine rebuilds the scheduler directly, without reset_scheduler().
        class Scheduler:
            def __init__(self, config):
                self.max_num_seqs = config.max_num_seqs
                self.max_num_batched_tokens = config.max_num_batched_tokens
                slots = range(config.num_kvcache_blocks)
                self.block_manager = SimpleNamespace(
                    blocks=slots, free_block_ids=slots, used_block_ids=set(),
                    block_size=config.kvcache_block_size, **index,
                )

        index = {"hash_to_block_id": {}}
        runner = self.engine.model_runner
        engine = SimpleNamespace(model_runner=runner, scheduler=Scheduler(runner.config), is_finished=lambda: True)
        reset(engine, 2, 8)
        for index in ({}, {"hash_to_block_id": {7: 0}}, {"hash_to_block_ids": {7: {0: None, 1: None}}}):
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, "prefix cache index"):
                reset(engine, 2, 8)

    def test_reject_foreign_submodule(self):
        repo = Path(__file__).resolve().parents[1]
        check_sources(repo)
        with patch.dict(sys.modules, {"nanovllm.foreign": SimpleNamespace(__file__=__file__)}):
            with self.assertRaisesRegex(RuntimeError, "nanovllm.foreign"):
                check_sources(repo)

    def test_uuid_exposed_as_text_or_bytes(self):
        uid = UUID(int=12345678)
        for value in (uid, str(uid), f"GPU-{uid}", uid.bytes, SimpleNamespace(bytes=list(uid.bytes))):
            self.assertEqual(cuda_uuid(value), uid)

    def test_shared_workload_verifies_fingerprint_and_limit(self):
        req = request(2, 3)
        trial = dict(case="smoke", max_num_seqs=1, requests=[req],
                     fingerprint=workload_fingerprint([SimpleNamespace(**req)]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps([trial]))
            self.assertEqual(read_cases(path), [trial])
            path.write_text(json.dumps([dict(trial, max_num_seqs=2)]))
            with self.assertRaisesRegex(ValueError, "sequence limit"):
                read_cases(path)
            req["prompt"][0] += 1
            path.write_text(json.dumps([trial]))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                read_cases(path)
