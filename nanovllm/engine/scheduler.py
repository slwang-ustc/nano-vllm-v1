from collections import deque

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence, SequenceStatus


class Scheduler:
    def __init__(self, config: Config):
        self.dynamic_chunked_prefill = getattr(config, "dynamic_chunked_prefill", False)
        self.adaptive_batching = getattr(config, "adaptive_batching", False)
        self.enable_chunked = getattr(config, "chunked_prefill", False) or self.dynamic_chunked_prefill
        self.max_model_len = config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        if self.max_model_len < 2 or self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise ValueError("Invalid model length or batch limits")
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.reset_stats()

    def is_finished(self):
        return not self.waiting and not self.running

    def reset_stats(self):
        """Reset warmup counters and policy state without invalidating cached KV."""
        if not self.is_finished():
            raise RuntimeError("Cannot reset scheduler statistics with active requests")
        self._requests = self._hit_requests = 0
        self._prompt_tokens = self._cached_tokens = 0
        self.preemptions = self._previous_preemptions = 0
        self.batch_limit = self.max_num_seqs
        if self.adaptive_batching:
            self.batch_limit = min(8, max(1, self.max_num_seqs // 2))
        self.prefill_budget = self.max_num_batched_tokens
        self.last_prefill_tokens = self.last_decode_tokens = 0

    @property
    def cache_stats(self) -> dict:
        return {
            "requests": self._requests,
            "hit_requests": self._hit_requests,
            "prompt_tokens": self._prompt_tokens,
            "cached_tokens": self._cached_tokens,
            "token_hit_rate": self._cached_tokens / self._prompt_tokens if self._prompt_tokens else 0.0,
            "request_hit_rate": self._hit_requests / self._requests if self._requests else 0.0,
        }

    def add(self, seq: Sequence):
        self.add_batch([seq])

    def add_batch(self, seqs: list[Sequence]):
        # A malformed prompt must not leave earlier requests in the queue.
        for seq in seqs:
            self._validate(seq)
        self.waiting.extend(seqs)

    def _validate(self, seq: Sequence):
        if len(seq) >= self.max_model_len:
            raise ValueError("Prompt must leave room for an output token within max_model_len")
        if not self.enable_chunked and len(seq) > self.max_num_batched_tokens:
            raise ValueError("Prompt exceeds max_num_batched_tokens. Enable chunked_prefill or raise the budget.")
        bm = self.block_manager
        seq.block_size = bm.block_size
        # The final sampled token is returned without ever needing its own KV slot.
        need = min(len(seq) + seq.max_tokens, self.max_model_len) - 1
        if need > len(bm.blocks) * bm.block_size:
            raise ValueError("The request cannot fit in the KV cache even when running alone")

    def _update_batch_limit(self):
        if not self.adaptive_batching:
            return
        bm = self.block_manager
        usage = len(bm.used_block_ids) / len(bm.blocks)
        if self.preemptions != self._previous_preemptions or usage >= 0.9:
            self.batch_limit = max(1, self.batch_limit // 2)
        elif self.waiting and usage <= 0.7:
            self.batch_limit = min(self.max_num_seqs, self.batch_limit + max(1, self.max_num_seqs // 32))

    def _schedule_running(self, queue: deque[Sequence], scheduled: list[Sequence], budget: int,
                          lower_priority: deque[Sequence] | None = None) -> int:
        """Append runnable work in order, reclaiming only unscheduled tails."""
        bm = self.block_manager
        while queue and budget:
            seq = queue[0]
            while (capacity := bm.append_capacity(seq)) == 0:
                victims = lower_priority or queue
                if victims[-1] is seq:
                    # Earlier scheduled requests hold the remaining blocks.
                    return budget
                self.preempt(victims.pop())
            n = min(len(seq) - seq.num_cached_tokens, budget, capacity)
            seq.num_new_tokens = n
            bm.may_append(seq)
            scheduled.append(queue.popleft())
            budget -= n
        return budget

    def _admit(self, scheduled: list[Sequence], budget: int) -> int:
        bm = self.block_manager
        while self.waiting and budget and len(self.running) < self.batch_limit:
            seq = self.waiting[0]
            prefix = bm.get_cached_blocks(seq)
            _, idle_tokens, n = bm.get_token_layout(seq, prefix)
            available = len(bm.free_block_ids) * bm.block_size - idle_tokens
            # A preempted sequence may now include more tokens than a whole step.
            if self.enable_chunked or seq.preemptions:
                n = min(n, budget, available)
            if n <= 0 or n > budget or n > available:
                break
            seq.num_new_tokens = n
            bm.allocate(seq, prefix)
            if not seq.preemptions:
                seq.cached_prompt_tokens = seq.num_cached_tokens
                self._requests += 1
                self._hit_requests += int(seq.cached_prompt_tokens > 0)
                self._prompt_tokens += seq.num_prompt_tokens
                self._cached_tokens += seq.cached_prompt_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled.append(seq)
            budget -= n
        return budget

    def schedule(self) -> list[Sequence]:
        self._update_batch_limit()
        self._previous_preemptions = self.preemptions
        decode: deque[Sequence] = deque()
        partial: deque[Sequence] = deque()
        for seq in self.running:
            if seq.num_completion_tokens and seq.num_cached_tokens + 1 == len(seq):
                decode.append(seq)
            else:
                partial.append(seq)

        scheduled: list[Sequence] = []
        total = self.max_num_batched_tokens
        remaining = self._schedule_running(decode, scheduled, total, partial)
        self.last_decode_tokens = total - remaining
        # Scale the remaining budget by its fraction of the original token budget.
        self.prefill_budget = remaining
        if self.dynamic_chunked_prefill and remaining:
            self.prefill_budget = max(1, remaining * remaining // total)
        budget = self._schedule_running(partial, scheduled, self.prefill_budget)
        self.running.clear()
        self.running.extend(scheduled)
        self.running.extend(decode)
        self.running.extend(partial)
        if self.preemptions == self._previous_preemptions:
            budget = self._admit(scheduled, budget)
        self.last_prefill_tokens = self.prefill_budget - budget
        if not scheduled and not self.is_finished():
            raise RuntimeError("No schedulable work despite pending requests")
        return scheduled

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        seq.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], seq_need_compute_logits: list[int]):
        expected = [i for i, seq in enumerate(seqs) if seq.num_context_tokens == len(seq)]
        if len(token_ids) != len(expected) or list(seq_need_compute_logits) != expected:
            raise ValueError("Sampled tokens must correspond to the fully computed sequences")

        for seq in seqs:
            self.block_manager.commit(seq)
            seq.num_cached_tokens += seq.num_new_tokens
            seq.num_new_tokens = 0

        for i, token_id in zip(expected, token_ids):
            seq = seqs[i]
            seq.append_token(token_id)
            if ((not seq.ignore_eos and token_id == self.eos)
                    or seq.num_completion_tokens == seq.max_tokens
                    or len(seq) >= self.max_model_len):
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
