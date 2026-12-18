"""Exercise the real spawn and IPC paths without starting a model or a process group."""
import multiprocessing
import os
import time
import unittest
from types import SimpleNamespace

from nanovllm.engine.ipc import StepBatch, StepRow, receive_batch, send_batch


class FakeRunner:
    def __init__(self, config, rank, connection, *, on_phase):
        self.connection = connection
        self.config = config
        if rank == 1 and config.failure == "device":
            raise RuntimeError("no device")
        if rank == 1 and config.failure == "crash":
            os._exit(17)
        on_phase("device")
        if rank == 1 and config.failure == "model":
            raise ValueError("weights missing")
        on_phase("model")
        if rank == 1 and config.failure == "profile":
            raise RuntimeError("memory stats failed")
        on_phase("profile")
        if rank == 1 and config.failure == "kv":
            raise MemoryError("KV allocation failed")
        if rank == 0 and config.failure == "master":
            raise RuntimeError("master failed")
        on_phase("cache")
        if rank == 1 and config.failure == "late":
            raise RuntimeError("graph capture failed")
        if rank == 1 and config.failure == "hang":
            time.sleep(60)

    def loop(self):
        if self.config.failure == "no_read":
            time.sleep(60)
        while (batch := receive_batch(self.connection)) is not None:
            with self.config.count.get_lock():
                self.config.count.value += len(batch.rows[0].token_ids)

    def exit(self):
        self.config.closed = True


class WorkerTests(unittest.TestCase):
    def setUp(self):
        from nanovllm.engine.workers import WorkerGroup

        self.workers = WorkerGroup(startup_timeout=10, send_timeout=5)
        self.addCleanup(self.workers.close, terminate=True)
        self.config = SimpleNamespace(tensor_parallel_size=2, failure=None,
                                      count=multiprocessing.get_context("spawn").Value("i", 0))
        self.children = set(multiprocessing.active_children())

    def test_worker_and_rank_zero_startup_failures_close_other_ranks(self):
        self.config.tensor_parallel_size = 3
        for fault, message in (
            ("device", "rank 1.*no device"),
            ("model", "rank 1.*weights missing"),
            ("profile", "rank 1.*memory stats failed"),
            ("kv", "rank 1.*MemoryError.*KV allocation failed"),
            ("late", "rank 1.*graph capture failed"),
            ("crash", "rank 1.*exited"),
            ("master", "master failed"),
        ):
            with self.subTest(fault=fault):
                self.config.failure = fault
                self.config.closed = False
                with self.assertRaisesRegex(RuntimeError, message):
                    self.workers.start(self.config, FakeRunner)
                self.assertEqual(set(multiprocessing.active_children()) - self.children, set())
                if fault == "late":
                    self.assertTrue(self.config.closed)

    def test_startup_timeout_reaps_stalled_worker(self):
        self.config.failure = "hang"
        self.workers.startup_timeout = 1
        with self.assertRaisesRegex(TimeoutError, "rank 1"):
            self.workers.start(self.config, FakeRunner)
        self.assertFalse(set(multiprocessing.active_children()) - self.children)

    def test_send_timeout_with_stalled_worker(self):
        self.config.failure = "no_read"
        self.workers.send_timeout = 0.5
        master = self.workers.start(self.config, FakeRunner)
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            send_batch(master.connection, StepBatch([StepRow([100_000] * 500_000, 0, [])], [], False))
        self.assertLess(time.monotonic() - start, 5)
        self.workers.close(terminate=True)
        self.assertFalse(set(multiprocessing.active_children()) - self.children)

    def test_restart_and_large_messages_maintain_frame_boundaries(self):
        self.config.tensor_parallel_size = 3
        for cycle in (1, 2):
            master = self.workers.start(self.config, FakeRunner)
            for length in (300_000, 1, 2):
                send_batch(master.connection, StepBatch([StepRow([100_000] * length, 0, [])], [], False))
            send_batch(master.connection, None)
            self.workers.close()
            self.assertEqual(self.config.count.value, cycle * 2 * 300_003)
            self.assertFalse(set(multiprocessing.active_children()) - self.children)
