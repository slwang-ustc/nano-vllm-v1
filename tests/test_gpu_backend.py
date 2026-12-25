"""Exercise the P0 hardware harness with CPU tensors and real scheduler/runner calls."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nanovllm import LLM
from nanovllm.engine.ipc import StepBatch, StepRow
from tests.gpu.cases import cases_for
from tests.gpu.logits import load_logits


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU PyTorch required for runner instrumentation")
        from tests.gpu import backend
        cls.torch = torch
        cls.backend = backend

    def setUp(self):
        from nanovllm.layers.embed_head import ParallelLMHead

        torch, backend = self.torch, self.backend
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, NANO_P0_PHASE=str(self.path)))
        stack.enter_context(patch.object(torch, "cuda", SimpleNamespace(reset_peak_memory_stats=lambda: None)))
        stack.enter_context(patch.object(backend, "_memory", return_value={"peak": 123}))
        stack.enter_context(patch.object(backend.model_runner, "_to_cuda",
                                         lambda data, dtype=torch.int32: torch.tensor(data, dtype=dtype, device="cpu")))

        class Model:
            def __init__(self):
                with patch("torch.distributed.get_rank", return_value=0), \
                        patch("torch.distributed.get_world_size", return_value=1):
                    self.lm_head = ParallelLMHead(10001, 2)
                self.lm_head.weight.data.zero_()
                self.lm_head.weight.data[:2].copy_(torch.eye(2))

            def __call__(self, ids, positions):
                return torch.stack((ids, positions), dim=1).float()

            def compute_logits(self, hidden):
                return self.lm_head(hidden)

        def initialize(runner, config, rank, connection, *, on_phase):
            runner.block_size, runner.rank = config.kvcache_block_size, rank
            runner.connection, runner.enforce_eager = connection, True
            runner.model, runner.warmup_memory = Model(), {"peak": 77}
            runner.sampler = lambda logits, temperatures: logits.argmax(-1)

        stack.enter_context(patch.object(backend.model_runner.ModelRunner, "__init__", initialize))
        stack.enter_context(patch.object(backend.model_runner.ModelRunner, "exit"))
        self.engine = LLM.simulated(clock=perf_counter, advance=lambda _: None,
                                    max_num_seqs=32, max_num_batched_tokens=2048, num_kvcache_blocks=64,
                                    chunked_prefill=True, hf_config=SimpleNamespace(vocab_size=10001))
        self.cfg = self.engine._scheduler_config
        self.runner = backend.ObservedRunner(self.cfg, 0, [], on_phase=None)
        self.engine.model_runner = self.runner
        self.addCleanup(self.engine.exit)

    def test_capture_and_force_each_sampled_row_in_request_order(self):
        sampler = self.runner.sampler
        cold, steps = {}, 0
        for case in cases_for("chunk") + cases_for("prefix"):
            report = self.backend._record_case(self.engine, case, False, self.path, None, cold)
            steps += report["system"]["steps"]
            self.assertIs(self.runner.sampler, sampler)
            matrices = load_logits(self.path, case)
            for logits, prompt, forced in zip(matrices, case.prompts, case.outputs, strict=True):
                # The identity head exposes the previous input token and its position.
                self.assertEqual(logits[:, 0].tolist(), prompt[-1:] + forced[:-1])
                self.assertEqual(logits[:, 1].tolist(), list(range(len(prompt)-1, len(prompt)-1+len(forced))))
            if case.name.startswith("shared-"):
                self.assertEqual(len(report["comparisons"]), 24)
                self.assertTrue(all(row["passed"] for row in report["comparisons"]))
                for row in report["comparisons"]:
                    self.assertEqual(row["target_id"], case.outputs[row["request"]][row["position"]])
        self.engine.exit()
        self.backend.check_ranks(self.path, 1, steps)
        events = [json.loads(line) for line in (self.path / "rank-0.jsonl").read_text().splitlines()]
        self.assertTrue(any(e.get("head_calls") == 0 for e in events))

    def test_real_dispatch_vs_independent_cold_requests(self):
        # Check the test harness with the fake model and real engine scheduling.
        for group in ("chunk", "prefix", "pressure"):
            control = self.path / group
            control.mkdir()
            cases = cases_for(group)
            info = self.backend.isolated_reference(self.engine, cases, control)
            self.assertEqual(info["requests"], sum(len(c.outputs) for c in cases))
            cold = {}
            for case in cases:
                report = self.backend._record_case(self.engine, case, False, self.path, control, cold)
                checks = [r for r in report["comparisons"] if r["source"] == "reference"]
                self.assertEqual(len(checks), sum(map(len, case.outputs)))
                self.assertTrue(all(r["passed"] and r["total_variation"] == 0 for r in checks))
                if case.name == "chunk-300":
                    self.assertEqual((checks[0]["step"], checks[0]["new_tokens"]), (3, 44))
                if case.name == "shared-3":
                    self.assertEqual(checks[0]["batch_tokens"], 515)
                    self.assertEqual(checks[8]["cached_tokens"], 512)

    def test_worker_pair_roundtrips_through_offline_comparison(self):
        from tests.gpu import worker
        from tests.gpu.execute import write_json
        from tests.gpu.numerics import protocol
        from tests.gpu.offline import compare_saved
        from tests.gpu.plan import inputs
        from tests.gpu.report import summarize

        manifest = dict(version=2, stage="chunk", settings={}, inputs=inputs("chunk"),
                        numerics=protocol("chunk", reference="engine"),
                        model=dict(model="unused", fingerprint="cpu", vocab_size=10001))
        write_json(self.path / "manifest.json", manifest)

        def cpu_engine(**kwargs):
            self.assertTrue(kwargs["enforce_eager"])
            engine = LLM.simulated(clock=perf_counter, advance=lambda _: None,
                                   max_num_seqs=8, max_num_batched_tokens=2048, num_kvcache_blocks=64,
                                   chunked_prefill=True, hf_config=SimpleNamespace(vocab_size=10001))
            engine.model_runner = self.backend.ObservedRunner(engine._scheduler_config, 0, [], on_phase=None)
            return engine

        fake_cuda = SimpleNamespace(device_count=lambda: 1, nccl=SimpleNamespace(version=lambda: (0, 0)),
                                    reset_peak_memory_stats=lambda: None)
        with patch.object(self.torch, "cuda", fake_cuda), patch.object(self.torch, "manual_seed"), \
                patch.object(self.backend, "LLM", side_effect=cpu_engine), redirect_stdout(StringIO()), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="fake-device"):
            for phase, reference in (("isolated", None), ("eager", "isolated")):
                path = self.path / phase
                path.mkdir()
                write_json(path / "phase.json", dict(phase=phase, devices=[dict(uuid="fake-device")],
                                                     reference=reference))
                worker.main(path)
        meta, rows = compare_saved(self.path / "isolated", self.path / "eager")
        self.assertEqual(meta["reference"]["numerics"]["reference"], "engine")
        stats = json.loads((self.path / "eager/summary.json").read_text())["by_source"]["reference"]
        self.assertGreater(stats.pop("different_row_counts"), 0)
        self.assertEqual(stats, summarize(rows)["reference"])
        self.assertEqual((stats["review"], stats["positions"]), (0, 13))
        self.assertEqual(len((self.path / "eager/positions.csv").read_text().splitlines()), 14)

    def test_rank_trace_requires_identical_packets_buckets_heads_and_capacity(self):
        other = self.backend.ObservedRunner(self.cfg, 1, [], on_phase=None)
        packet = StepBatch([StepRow([4], 0, [0])], [0], False)
        self.runner.run(packet, [1.0])
        other.run(packet)
        self.engine.exit()
        other.exit()
        ranks = self.backend.check_ranks(self.path, 2, 1)
        self.assertEqual([r["runtime_peak"] for r in ranks], [123, 123])
        path = self.path / "rank-1.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for event, key in ((0, "capacity"), (1, "digest"), (1, "bucket"), (1, "head_calls")):
            with self.subTest(key=key), patch.dict(events[event], {key: 999}):
                path.write_text("".join(json.dumps(e) + "\n" for e in events))
                with self.assertRaisesRegex(AssertionError, "rank 1"):
                    self.backend.check_ranks(self.path, 2, 1)
        path.write_text(json.dumps(events[0]) + "\n")
        with self.assertRaisesRegex(AssertionError, "shut down"):
            self.backend.check_ranks(self.path, 2, 1)

    def test_padding_cannot_overwrite_protected_slot(self):
        torch, runner = self.torch, self.runner
        runner.active = 3
        slots = torch.tensor([2, 3, 4, -1], dtype=torch.int32)
        # On a 4 -> 3 transition the padded row can retain its previous page.
        tables = torch.tensor([[0], [0], [0], [2]], dtype=torch.int32)
        runner.graph_vars = {"slot_mapping": slots, "block_tables": tables}
        runner.kv_cache = torch.full((2, 2, 3, 256, 2, 8), float("nan"), dtype=torch.bfloat16)
        graph = Mock()
        replay = runner._observe_replay(4, graph)
        replay()  # Byte comparison must handle uninitialized NaNs.
        self.assertEqual(runner.last_bucket, 4)
        slots[3] = 1
        with self.assertRaisesRegex(AssertionError, "padded"):
            replay()
        graph.replay.assert_called_once()
        slots[3] = -1
        tables[3, 0] = -1
        with self.assertRaisesRegex(AssertionError, "Invalid physical page"):
            replay()
        tables[3, 0] = 2
        for block in (0, 2):
            with self.subTest(block=block):
                cell = runner.kv_cache[1, 1, block, 0]
                graph.replay.side_effect = cell.zero_
                with self.assertRaisesRegex(AssertionError, "protected"):
                    replay()
                cell.fill_(float("nan"))
                slots[0] = block * runner.block_size
                replay()  # A valid row may write this particular slot.
                slots[0] = 2

    def test_real_sampling_and_benchmark_integration(self):
        smoke = self.backend._sample(self.engine, 8, 1)
        self.assertEqual(smoke["system"]["output_tokens"], 64)
        settings = dict(model="unused", tensor_parallel_size=1, gpu_memory_utilization=0.4)
        with patch("benchmarks.runner.seed_sampler"):
            for offline in (True, False):
                report = self.backend._bench(self.engine, settings, offline)
                self.assertEqual(report["warmup"]["requests"], 2)
                self.assertEqual(len(report["requests"]), 32)
                self.assertEqual(report["system"]["output_tokens"], 1024)
                self.assertEqual(report["system"]["kv_blocks_used"], 0)
