"""Tensor-parallel worker startup, dispatch channels and process cleanup."""
import os
from multiprocessing import get_context
from multiprocessing.connection import wait
from time import monotonic

from nanovllm.engine.ipc import BatchWriter


def _worker(runner_type, config, rank, channel, status):
    def checkpoint(phase):
        status.send(phase)
        status.recv()  # Rank 0 releases the group only when every rank is ready.

    with channel, os.fdopen(channel.fileno(), "rb", closefd=False) as stream:
        with status:
            try:
                runner = runner_type(config, rank, stream, on_phase=checkpoint)
            except BaseException as exc:
                status.send(f"{type(exc).__name__}: {exc}"[:2048])
                return
            checkpoint("ready")
        runner.loop()


class WorkerGroup:
    """Rank 0 owns its local runner. This group owns the other ranks and pipes."""

    def __init__(self, *, startup_timeout=600, send_timeout=60):
        self.startup_timeout = startup_timeout
        self.send_timeout = send_timeout
        self._processes = []
        self._senders = []

    def start(self, config, runner_type):
        ctx = get_context("spawn")
        statuses = {}
        master = None
        try:
            for rank in range(1, config.tensor_parallel_size):
                parent, child = ctx.Pipe()
                statuses[parent] = rank
                with child:
                    channel, sender = ctx.Pipe(duplex=False)
                    self._senders.append(sender)
                    with channel:
                        process = ctx.Process(target=_worker, args=(runner_type, config, rank, channel, child))
                        process.start()
                        self._processes.append(process)

            def checkpoint(phase):
                self._wait_for(statuses, phase)

            writers = [BatchWriter(pipe, self.send_timeout) for pipe in self._senders]
            master = runner_type(config, 0, writers, on_phase=checkpoint)
            checkpoint("ready")
            return master
        except BaseException as error:
            try:
                try:
                    self.close(terminate=True)
                finally:
                    if master is not None:
                        master.exit()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise
        finally:
            for status in statuses:
                status.close()

    def _wait_for(self, statuses, phase):
        # Gate each collective phase on all ranks finishing local preparation.
        deadline = monotonic() + self.startup_timeout
        pending = statuses.copy()
        while pending:
            ready = wait(pending, timeout=max(0, deadline - monotonic()))
            if not ready:
                ranks = ", ".join(f"rank {rank}" for rank in pending.values())
                raise TimeoutError(f"Timed out waiting for TP {ranks} during {phase}")
            for status in ready:
                rank = pending.pop(status)
                try:
                    message = status.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"TP rank {rank} exited during {phase}") from exc
                if message != phase:
                    raise RuntimeError(f"TP rank {rank} failed during {phase}: {message}")
        for status, rank in statuses.items():
            try:
                status.send(None)
            except OSError as exc:
                raise RuntimeError(f"TP rank {rank} exited during {phase}") from exc

    def close(self, *, terminate=False):
        for sender in self._senders:
            sender.close()
        for worker in self._processes:
            if not terminate:
                worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(timeout=5)
            worker.close()
        self._processes.clear()
        self._senders.clear()
