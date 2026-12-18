"""Stateless, per-step inputs sent from rank 0 to tensor-parallel workers."""
from __future__ import annotations

import os
import pickle
import select
from io import BufferedReader
from math import ceil
from multiprocessing.connection import Connection
from time import monotonic
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from nanovllm.engine.sequence import Sequence


class BatchPreparationError(RuntimeError):
    """This batch has not been sent to any rank or run locally."""


class BatchWriter:
    """Bound the entire write to one worker's POSIX pipe, including partial writes."""

    def __init__(self, pipe: Connection, timeout: float):
        self.pipe = pipe
        self.timeout = timeout
        os.set_blocking(pipe.fileno(), False)
        self._poll = select.poll()
        self._poll.register(pipe.fileno(), select.POLLOUT)

    def send_bytes(self, payload: bytes):
        fd = self.pipe.fileno()
        deadline = monotonic() + self.timeout
        data = payload
        while data:
            try:
                written = os.write(fd, data)
                if written == len(data):
                    return
                data = memoryview(data)[written:]
            except BlockingIOError:
                pass
            remaining = deadline - monotonic()
            if remaining <= 0 or not self._poll.poll(ceil(remaining * 1000)):
                raise TimeoutError


class StepRow(NamedTuple):
    token_ids: list[int]
    cached: int
    block_table: list[int]


class StepBatch(NamedTuple):
    rows: list[StepRow]
    sample_indices: list[int]
    decode_only: bool

    @classmethod
    def from_sequences(cls, seqs: list[Sequence]) -> StepBatch:
        rows, sample_indices = [], []
        decode_only = True
        for i, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            end = start + seq.num_new_tokens
            if not 0 <= start < end <= len(seq):
                raise ValueError("Invalid token range in scheduled sequence")
            # Keep the table self-contained after preemption or prefix reuse.
            rows.append(StepRow(seq[start:end], start, seq.block_table.copy()))
            if end == len(seq):
                sample_indices.append(i)
            if seq.num_new_tokens != 1 or start < seq.num_prompt_tokens or end != len(seq):
                decode_only = False
        return cls(rows, sample_indices, decode_only)


def send_batch(connections: list[Connection | BatchWriter], batch: StepBatch | None):
    """Serialize once. Worker pipes have a write deadline even during shutdown."""
    if not connections:
        return
    try:
        payload = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise BatchPreparationError(str(exc)) from exc
    for rank, connection in enumerate(connections, start=1):
        try:
            connection.send_bytes(payload)
        except TimeoutError as exc:
            if batch is not None:
                raise TimeoutError(f"Timed out sending batch to TP rank {rank}") from exc
        except OSError:
            # On shutdown, still notify surviving workers before NCCL teardown.
            if batch is not None:
                raise


def receive_batch(connection: Connection | BufferedReader) -> StepBatch | None:
    try:
        # A persistent buffered stream retains bytes prefetched from the next
        # pickle. Each load consumes exactly one object, regardless of its size.
        if isinstance(connection, BufferedReader):
            return pickle.load(connection)
        return pickle.loads(connection.recv_bytes())
    except EOFError:
        # The parent exited without an explicit shutdown message.
        return None
