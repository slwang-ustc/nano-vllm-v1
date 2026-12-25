"""Rank-zero metrics. All timestamps use one monotonic clock, in seconds."""
from dataclasses import dataclass, field

from nanovllm.engine.sequence import Sequence


@dataclass
class _Request:
    arrival: float
    scheduled: float | None = None
    first: float | None = None
    last: float | None = None
    intervals: list[float] = field(default_factory=list)

    def token(self, now: float):
        if self.last is None:
            self.first = now
        else:
            self.intervals.append((now - self.last) * 1000)
        self.last = now

    def finish(self, seq: Sequence) -> dict:
        assert self.scheduled is not None and self.first is not None and self.last is not None
        decode_ms = (self.last - self.first) * 1000
        return {
            "request_id": seq.seq_id,
            "finish_reason": seq.finish_reason,
            "prompt_tokens": seq.num_prompt_tokens,
            "output_tokens": seq.num_completion_tokens,
            "cached_tokens": seq.cached_prompt_tokens,
            "intra_batch_tokens": seq.intra_batch_tokens,
            "inter_batch_tokens": seq.cached_prompt_tokens - seq.intra_batch_tokens,
            "preemptions": seq.preemptions,
            "queue_ms": (self.scheduled - self.arrival) * 1000,
            "prefill_ms": (self.first - self.scheduled) * 1000,
            "ttft_ms": (self.first - self.arrival) * 1000,
            "decode_ms": decode_ms,
            "latency_ms": (self.last - self.arrival) * 1000,
            "tpot_ms": decode_ms / len(self.intervals) if self.intervals else None,
            "itl_ms": self.intervals,
        }


class EngineMetrics:
    """Bounded counters by default. Opt in to retaining per-request records until drain()."""

    def __init__(self, detailed: bool, now: float):
        self.detailed = detailed
        self.reset(now)

    def reset(self, now: float):
        self.start = now
        self.pending: dict[int, _Request] = {}
        self.completed: list[dict] = []
        self.accepted = self.finished = self.cancelled = self.inputs = self.outputs = 0
        self.kv_capacity_requests = 0
        self.prefill = self.decode = self.steps = self.batch_sum = 0
        self.peak_waiting = self.peak_running = self.peak_batch = self.peak_blocks = 0
        self.last_step = {}

    def add(self, seq: Sequence, arrival: float, waiting: int):
        self.accepted += 1
        self.peak_waiting = max(self.peak_waiting, waiting)
        if self.detailed:
            self.pending[seq.seq_id] = _Request(arrival)

    def cancel(self, request_id: int):
        self.pending.pop(request_id, None)
        self.cancelled += 1

    def cancel_pending(self):
        self.pending.clear()
        self.cancelled = self.accepted - self.finished

    def scheduled(self, scheduler, seqs: list[Sequence], now: float):
        self.steps += 1
        self.batch_sum += len(seqs)
        self.peak_batch = max(self.peak_batch, len(seqs))
        self.peak_running = max(self.peak_running, len(scheduler.running))
        self.peak_waiting = max(self.peak_waiting, len(scheduler.waiting))
        self.peak_blocks = max(self.peak_blocks, len(scheduler.block_manager.used_block_ids))
        self.prefill += scheduler.last_prefill_tokens
        self.decode += scheduler.last_decode_tokens
        self.last_step = {
            "batch_limit": scheduler.batch_limit,
            "batch_size": len(seqs),
            "prefill_budget": scheduler.prefill_budget,
            "prefill_tokens": scheduler.last_prefill_tokens,
            "decode_tokens": scheduler.last_decode_tokens,
        }
        if self.detailed:
            for seq in seqs:
                request = self.pending[seq.seq_id]
                if request.scheduled is None:
                    request.scheduled = now

    def processed(self, seqs: list[Sequence], indices: list[int], now: float):
        # Empty sampling indices are a real prefill-only step, not a first-token event.
        self.outputs += len(indices)
        self.last_step["output_tokens"] = len(indices)
        for index in indices:
            seq = seqs[index]
            if self.detailed:
                self.pending[seq.seq_id].token(now)
            if seq.is_finished:
                self.finished += 1
                if seq.finish_reason == "kv_capacity":
                    self.kv_capacity_requests += 1
                self.inputs += seq.num_prompt_tokens
                if self.detailed:
                    self.completed.append(self.pending.pop(seq.seq_id).finish(seq))

    def snapshot(self, scheduler, now: float) -> dict:
        elapsed = max(0.0, now - self.start)
        blocks = scheduler.block_manager
        used = len(blocks.used_block_ids)
        capacity = used + len(blocks.free_block_ids)
        return {
            "elapsed_s": elapsed,
            "accepted_requests": self.accepted,
            "cancelled_requests": self.cancelled,
            "completed_requests": self.finished,
            "kv_capacity_requests": self.kv_capacity_requests,
            "kv_capacity_rate": self.kv_capacity_requests / self.finished if self.finished else 0.0,
            "prompt_tokens": self.inputs,
            "output_tokens": self.outputs,
            "requests_per_s": self.finished / elapsed if elapsed else 0.0,
            "output_tokens_per_s": self.outputs / elapsed if elapsed else 0.0,
            "total_tokens_per_s": (self.inputs + self.outputs) / elapsed if elapsed else 0.0,
            "running": len(scheduler.running),
            "waiting": len(scheduler.waiting),
            "peak_running": self.peak_running,
            "peak_waiting": self.peak_waiting,
            "kv_blocks_used": used,
            "kv_blocks_total": capacity,
            "kv_usage": used / capacity if capacity else 0.0,
            "peak_kv_usage": self.peak_blocks / capacity if capacity else 0.0,
            "cache": scheduler.cache_stats,
            "preemptions": scheduler.preemptions,
            "steps": self.steps,
            "mean_batch_size": self.batch_sum / self.steps if self.steps else 0.0,
            "max_batch_size": self.peak_batch,
            "scheduled_prefill_tokens": self.prefill,
            "scheduled_decode_tokens": self.decode,
            "last_step": self.last_step.copy(),
        }

    def drain(self) -> list[dict]:
        records, self.completed = self.completed, []
        return records
