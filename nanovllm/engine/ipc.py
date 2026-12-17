"""Stateless, per-step inputs sent from rank 0 to tensor-parallel workers."""
from __future__ import annotations

import pickle
from multiprocessing.connection import Connection
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from nanovllm.engine.sequence import Sequence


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


def send_batch(connections: list[Connection], batch: StepBatch | None):
    """Each pipe frames one whole step. None terminates the worker."""
    if not connections:
        return
    payload = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
    for connection in connections:
        try:
            connection.send_bytes(payload)
        except BrokenPipeError:
            # On shutdown, still notify surviving workers before NCCL teardown.
            if batch is not None:
                raise


def receive_batch(connection: Connection) -> StepBatch | None:
    try:
        payload = connection.recv_bytes()
    except EOFError:
        # The parent exited without an explicit shutdown message.
        return None
    return pickle.loads(payload)
