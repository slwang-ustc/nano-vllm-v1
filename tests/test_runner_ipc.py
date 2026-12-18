from contextlib import ExitStack
import multiprocessing
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from nanovllm.engine.ipc import StepBatch, receive_batch, send_batch
from nanovllm.engine.sequence import Sequence


def echo_batches(reader, writer):
    with reader, writer:
        while (batch := receive_batch(reader)) is not None:
            send_batch([writer], batch)


class RunnerPipeTests(unittest.TestCase):
    def test_multiprocess_large_payload_and_shutdown(self):
        # This is a single step well over the old fixed 1 MiB buffer.
        seq = Sequence([100_000] * 300_000)
        seq.num_new_tokens = len(seq)
        seq.block_table = list(range(seq.num_blocks))
        batch = StepBatch.from_sequences([seq])
        self.assertGreater(len(pickle.dumps(batch)), 2**20)

        ctx = multiprocessing.get_context("spawn")
        reader, sender = ctx.Pipe(duplex=False)
        replies, writer = ctx.Pipe(duplex=False)
        worker = ctx.Process(target=echo_batches, args=(reader, writer))
        worker.start()
        reader.close()
        writer.close()
        try:
            send_batch([sender], batch)
            self.assertTrue(replies.poll(15))
            self.assertEqual(receive_batch(replies), batch)
            send_batch([sender], None)
            worker.join(10)
            self.assertEqual(worker.exitcode, 0)
            self.assertIsNone(receive_batch(replies))  # EOF on worker shutdown
        finally:
            sender.close()
            replies.close()
            if worker.is_alive():
                worker.terminate()
                worker.join(5)

    def test_decode_sends_only_new_tokens_once_for_all_workers(self):
        seq = Sequence(list(range(40960)))
        seq.append_token(777)
        seq.num_cached_tokens = 40960
        seq.num_new_tokens = 1
        seq.block_table = list(range(seq.num_blocks))
        batch = StepBatch.from_sequences([seq])
        seq.block_table.clear()
        self.assertTrue(batch.decode_only)
        self.assertEqual(batch.rows[0].token_ids, [777])
        self.assertEqual(batch.rows[0].cached, 40960)
        self.assertEqual(len(batch.rows[0].block_table), 161)
        self.assertEqual(batch.sample_indices, [0])

        workers = [Mock(), Mock()]
        with patch("nanovllm.engine.ipc.pickle.dumps", wraps=pickle.dumps) as dumps:
            send_batch(workers, batch)
            dumps.assert_called_once()
        payload = workers[0].send_bytes.call_args.args[0]
        self.assertIs(payload, workers[1].send_bytes.call_args.args[0])
        self.assertLess(len(payload), 1024)

    def test_final_single_prompt_token_is_not_decode(self):
        seq = Sequence(list(range(257)))
        seq.num_cached_tokens = 256
        seq.num_new_tokens = 1
        seq.block_table = [2, 5]
        batch = StepBatch.from_sequences([seq])
        self.assertEqual(batch.sample_indices, [0])
        self.assertFalse(batch.decode_only)
        seq.num_new_tokens = 2
        with self.assertRaises(ValueError):
            StepBatch.from_sequences([seq])

    def test_shutdown_still_reaches_live_worker_if_one_pipe_broke(self):
        dead, live = Mock(), Mock()
        dead.send_bytes.side_effect = BrokenPipeError
        with self.assertRaises(BrokenPipeError):
            send_batch([dead, live], StepBatch([], [], False))
        send_batch([dead, live], None)
        live.send_bytes.assert_called_once()
        self.assertIsNone(pickle.loads(live.send_bytes.call_args.args[0]))

    def test_serialization_error_is_distinct_from_partial_delivery(self):
        from nanovllm.engine.ipc import BatchPreparationError

        first, second = Mock(), Mock()
        batch = StepBatch([], [], False)
        with patch("nanovllm.engine.ipc.pickle.dumps", side_effect=ValueError("encoding failed")):
            with self.assertRaisesRegex(BatchPreparationError, "encoding failed"):
                send_batch([first, second], batch)
        first.send_bytes.assert_not_called()
        second.send_bytes.assert_not_called()
        second.send_bytes.side_effect = BrokenPipeError
        with self.assertRaises(BrokenPipeError):
            send_batch([first, second], batch)
        first.send_bytes.assert_called_once()


class RunnerExecutionTests(unittest.TestCase):
    """Run the real input preparation and dispatch with CPU tensors and a fake model."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU PyTorch required for runner metadata tests")
        from nanovllm.engine import model_runner
        cls.torch = torch
        cls.module = model_runner

    def setUp(self):
        torch = self.torch
        self.runner = self.module.ModelRunner.__new__(self.module.ModelRunner)
        self.runner.rank = 0
        self.runner.connection = []
        self.runner.block_size = 256
        self.runner.enforce_eager = False
        self.runner.model = Mock()
        self.runner.sampler = Mock(return_value=torch.tensor([99]))
        self.contexts = []

        def forward(tokens, positions):
            self.contexts.append(self.module.get_context())
            return tokens

        def to_cpu(values, dtype=torch.int32):
            return torch.tensor(values, dtype=dtype, device="cpu")

        self.runner.model.side_effect = forward
        upload = patch.object(self.module, "_to_cuda", to_cpu)
        upload.start()
        self.addCleanup(upload.stop)

    def test_pure_chunk_writes_kv_without_sampling_or_head_on_any_rank(self):
        seq = Sequence(list(range(300)))
        seq.num_new_tokens = 128
        seq.block_table = [4]
        self.assertEqual(self.runner.call("run", [seq]), ([], []))
        self.runner.rank = 1
        self.assertEqual(self.runner.run(StepBatch.from_sequences([seq])), ([], []))
        self.assertEqual(self.runner.model.call_count, 2)
        self.runner.model.compute_logits.assert_not_called()
        self.runner.sampler.assert_not_called()
        self.assertEqual(self.contexts[0].slot_mapping.tolist(), list(range(1024, 1152)))
        self.assertIsNone(self.module.get_context().slot_mapping)

    def test_malformed_step_is_rejected_before_dispatch(self):
        from nanovllm.engine.ipc import BatchPreparationError

        writer = Mock()
        self.runner.connection = [writer]
        with self.assertRaisesRegex(BatchPreparationError, "Invalid token range"):
            self.runner.call("run", [Sequence([5])])
        self.runner.model.assert_not_called()
        writer.send_bytes.assert_not_called()

    def test_mixed_batch_selects_matching_temperature_and_indices(self):
        chunk = Sequence(list(range(300)))
        chunk.num_cached_tokens = 255
        chunk.num_new_tokens = 2
        chunk.block_table = [2, 7]
        decode = Sequence([101, 102])
        decode.append_token(103)
        decode.temperature = 0.5
        decode.num_cached_tokens = 2
        decode.num_new_tokens = 1
        decode.block_table = [8]
        seqs = [chunk, decode]
        self.assertEqual(self.runner.call("run", seqs), ([99], [1]))
        tokens, positions = self.runner.model.call_args.args
        self.assertEqual(tokens.tolist(), [255, 256, 103])
        self.assertEqual(positions.tolist(), [255, 256, 2])
        ctx = self.contexts[0]
        self.assertEqual(ctx.slot_mapping.tolist(), [767, 1792, 2050])
        self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 2, 3])
        self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 257, 260])
        self.assertEqual(ctx.block_tables.tolist(), [[2, 7], [8, -1]])
        self.assertEqual(ctx.seq_need_compute_logits.tolist(), [1])
        self.assertEqual(self.runner.sampler.call_args.args[1].tolist(), [0.5])

        self.runner.rank = 1
        self.runner.run(StepBatch.from_sequences(seqs))
        self.assertEqual(self.runner.model.compute_logits.call_count, 2)
        self.runner.sampler.assert_called_once()

    def test_decode_only_pads_slots_and_never_replays_for_prefill(self):
        runner, torch = self.runner, self.torch
        runner.graph_bs = [2]
        runner.graphs = {2: Mock()}
        runner.graph_vars = {key: torch.zeros(2, dtype=torch.int32) for key in
                             ("input_ids", "positions", "slot_mapping", "context_lens")}
        runner.graph_vars.update(block_tables=torch.zeros((2, 1)), outputs=torch.zeros((2, 4)))
        seq = Sequence([5])
        seq.num_new_tokens = 1
        seq.block_table = [6]
        self.assertEqual(runner.call("run", [seq]), ([99], [0]))
        runner.graphs[2].replay.assert_not_called()

        seq.append_token(99)
        seq.num_cached_tokens = 1
        self.assertEqual(runner.call("run", [seq]), ([99], [0]))
        runner.graphs[2].replay.assert_called_once()
        self.assertEqual(runner.graph_vars["slot_mapping"].tolist(), [1537, -1])
        self.assertEqual(runner.graph_vars["context_lens"].tolist(), [2, 1])
        self.assertEqual(runner.model.compute_logits.call_args.args[0].shape, (1, 4))

    def test_warmup_profiles_sampling_without_kv_or_overshooting_budget(self):
        runner = self.runner
        runner.config = SimpleNamespace(max_num_batched_tokens=128, max_model_len=40960, max_num_seqs=8)
        with patch.object(self.torch.cuda, "empty_cache"), patch.object(self.torch.cuda, "reset_peak_memory_stats"):
            runner.warmup_model()
        self.assertEqual(self.contexts[0].cu_seqlens_q.tolist(), [0, 128])
        self.assertEqual(self.contexts[0].slot_mapping.tolist(), [])
        self.assertIsNone(self.contexts[0].block_tables)
        runner.model.compute_logits.assert_called_once()
        runner.sampler.assert_called_once()

    def test_kv_cache_uses_minimum_capacity_across_ranks(self):
        runner, torch = self.runner, self.torch
        runner.config = SimpleNamespace(
            gpu_memory_utilization=1.0,
            hf_config=SimpleNamespace(num_key_value_heads=2, num_hidden_layers=1, hidden_size=2,
                                      num_attention_heads=2, torch_dtype=torch.float16),
        )
        runner.world_size = 2
        runner.model.modules.return_value = []
        stats = {"allocated_bytes.all.peak": 0, "allocated_bytes.all.current": 0}
        local_limit = torch.tensor(8)
        phases = []

        def reduce_min(tensor, op):
            self.assertEqual(phases, ["profile"])
            self.assertEqual(op, self.module.dist.ReduceOp.MIN)
            tensor.fill_(3)

        with patch.object(torch.cuda, "mem_get_info", return_value=(8192, 8192)), \
             patch.object(torch.cuda, "memory_stats", return_value=stats), \
             patch.object(torch, "tensor", return_value=local_limit) as make_limit, \
             patch.object(self.module.dist, "all_reduce", side_effect=reduce_min):
            runner.allocate_kv_cache(phases.append)
        self.assertEqual(make_limit.call_args.args[0], 8)
        self.assertEqual(runner.config.num_kvcache_blocks, 3)
        self.assertEqual(runner.kv_cache.shape[2], 3)


class RunnerLifecycleTests(unittest.TestCase):
    def setUp(self):
        try:
            from nanovllm.engine import model_runner
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                self.skipTest("CPU PyTorch required to import the runner")
            raise
        self.runner = model_runner.ModelRunner
        self.config = SimpleNamespace(hf_config=SimpleNamespace(torch_dtype="bfloat16"), model="unused",
                                      kvcache_block_size=256, enforce_eager=False, tensor_parallel_size=2)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.torch = stack.enter_context(patch.object(model_runner, "torch"))
        self.dist = stack.enter_context(patch.object(model_runner, "dist"))
        self.torch.get_default_device.side_effect = AttributeError("cleared default device")
        self.torch.get_default_dtype.return_value = "float64"
        self.load = Mock()
        stack.enter_context(patch.dict("sys.modules", {
            "nanovllm.models.qwen3": SimpleNamespace(Qwen3ForCausalLM=Mock()),
            "nanovllm.layers.sampler": SimpleNamespace(Sampler=Mock()),
            "nanovllm.utils.loader": SimpleNamespace(load_model=self.load),
        }))
        self.warm = stack.enter_context(patch.object(self.runner, "warmup_model"))
        self.allocate = stack.enter_context(patch.object(self.runner, "allocate_kv_cache"))
        self.capture = stack.enter_context(patch.object(self.runner, "capture_cudagraph"))

    def test_failed_startup_restores_defaults_and_releases_group(self):
        for stage in (self.load, self.warm, self.allocate, self.capture):
            with self.subTest(stage=stage):
                reader = Mock()
                self.torch.reset_mock()
                self.dist.reset_mock()
                stage.side_effect = RuntimeError("startup failed")
                with self.assertRaisesRegex(RuntimeError, "startup failed"):
                    self.runner(self.config, 1, reader)
                stage.side_effect = None
                self.torch.get_default_device.assert_not_called()
                self.torch.set_default_device.assert_not_called()
                self.torch.device.assert_called_once_with("cuda")
                self.torch.device.return_value.__exit__.assert_called_once()
                self.torch.set_default_dtype.assert_has_calls([call("bfloat16"), call("float64")])
                self.dist.destroy_process_group.assert_called_once_with()
                reader.close.assert_called_once_with()

    def test_phase_notifications_precede_collectives(self):
        timeline = []
        self.dist.init_process_group.side_effect = lambda *a, **kw: timeline.append("init")
        self.warm.side_effect = lambda: timeline.append("warmup")
        self.capture.side_effect = lambda: timeline.append("capture")
        runner = self.runner(self.config, 0, [], on_phase=timeline.append)
        self.assertEqual(timeline, ["device", "init", "model", "warmup", "cache", "capture"])
        runner.graphs, runner.graph_pool = {}, None
        runner.call("exit")

    def test_failed_group_initialization_leaves_existing_group_alone(self):
        self.dist.init_process_group.side_effect = RuntimeError("cannot create group")
        with self.assertRaisesRegex(RuntimeError, "cannot create group"):
            self.runner(self.config, 0, [])
        self.dist.destroy_process_group.assert_not_called()

    def test_synchronize_failure_does_not_leak_group(self):
        self.config.enforce_eager = True
        runner = self.runner(self.config, 0, [])
        self.dist.destroy_process_group.assert_not_called()
        self.torch.cuda.synchronize.side_effect = RuntimeError("synchronize failed")
        with self.assertRaisesRegex(RuntimeError, "synchronize failed"):
            runner.call("exit")
        self.dist.destroy_process_group.assert_called_once_with()
