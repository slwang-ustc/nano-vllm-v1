from collections import deque
from itertools import chain, islice

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence, SequenceStatus


class PromptBudgetError(ValueError):
    def __init__(self, seq: Sequence):
        self.request_id = seq.seq_id
        super().__init__(f"Request {seq.seq_id} exceeds max_num_batched_tokens after prefix reuse. "
                         "Enable chunked_prefill or raise the budget.")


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
        self._inflight: tuple[Sequence, ...] = ()
        self.reset_stats()

    def is_finished(self):
        return not self.waiting and not self.running

    def reset_stats(self):
        """Reset warmup counters and policy state without invalidating cached KV."""
        if not self.is_finished():
            raise RuntimeError("Cannot reset scheduler statistics with active requests")
        self._requests = self._hit_requests = 0
        self._prompt_tokens = self._cached_tokens = 0
        self._intra_batch_tokens = 0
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
            "intra_batch_tokens": self._intra_batch_tokens,
            "inter_batch_tokens": self._cached_tokens - self._intra_batch_tokens,
            "token_hit_rate": self._cached_tokens / self._prompt_tokens if self._prompt_tokens else 0.0,
            "request_hit_rate": self._hit_requests / self._requests if self._requests else 0.0,
        }

    def add(self, seq: Sequence):
        self.add_batch([seq])

    def add_batch(self, seqs: list[Sequence]):
        # A malformed prompt must not leave earlier requests in the queue.
        for i, seq in enumerate(seqs):
            self._validate(seq)
            if not self.enable_chunked and len(seq) > self.max_num_batched_tokens:
                earlier = chain(self.running, self.waiting, islice(seqs, i))
                if not self._prefix_possible(seq, earlier):
                    raise PromptBudgetError(seq)
        self.waiting.extend(seqs)

    def cancel_waiting(self, request_ids: set[int]) -> list[int]:
        cancelled = [seq.seq_id for seq in self.waiting if seq.seq_id in request_ids]
        self.waiting = deque(seq for seq in self.waiting if seq.seq_id not in request_ids)
        return cancelled

    def _prefix_possible(self, seq: Sequence, earlier) -> bool:
        """Reject only impossible cold prompts here. Admission checks actual hits."""
        size = self.block_manager.block_size
        excess = len(seq) - self.max_num_batched_tokens
        blocks = (excess + size - 1) // size
        if blocks * size >= len(seq):  # The last prompt token still needs a forward pass.
            return False
        required = self.block_manager.missing_prefix_tokens(seq, blocks)
        if not required:
            return True
        # A queued prompt or a decode may supply the last required block.
        # An unknown generated suffix is never counted as a cache hit.
        for other in earlier:
            if other.num_prompt_tokens + other.max_tokens - 1 >= required:
                known = min(len(other), required)
                if other[:known] == seq[:known]:
                    return True
        return False

    def _validate(self, seq: Sequence):
        if len(seq) >= self.max_model_len:
            raise ValueError("Prompt must leave room for an output token within max_model_len")
        bm = self.block_manager
        if len(seq) > bm.capacity:
            raise ValueError(f"Prompt length {len(seq)} exceeds KV cache capacity of {bm.capacity} tokens")
        seq.block_size = bm.block_size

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
                          batch_prefixes: dict[int, int],
                          lower_priority: deque[Sequence] | None = None) -> int:
        """Append runnable work in order, reclaiming only unscheduled tails."""
        bm = self.block_manager
        while queue and budget:
            seq = queue[0]
            # Plan the whole token-budget chunk before checking KV capacity, as
            # in 357860a. Reclaim unscheduled tails, including our own if needed.
            n = min(len(seq) - seq.num_cached_tokens, budget)
            while not bm.can_append(seq, n):
                victims = lower_priority or queue
                victim = victims.pop()
                self.preempt(victim)
                if victim is seq:
                    return budget
            seq.num_new_tokens = n
            bm.may_append(seq, batch_prefixes)
            scheduled.append(queue.popleft())
            budget -= n
        return budget

    def _admit(self, scheduled: list[Sequence], budget: int, batch_prefixes: dict[int, int]) -> int:
        bm = self.block_manager
        while self.waiting and budget and len(self.running) < self.batch_limit:
            seq = self.waiting[0]
            prefix = bm.get_cached_blocks(seq, batch_prefixes)
            _, idle_tokens, n = bm.get_token_layout(seq, prefix)
            if self.enable_chunked:
                n = min(n, budget)
            elif n > self.max_num_batched_tokens and not self.running:
                # No remaining decode can supply a missing prefix. Recompute
                # an already accepted history in chunks only to avoid deadlock.
                if not seq.preemptions:
                    raise PromptBudgetError(self.waiting.popleft())
                n = budget
            if n > budget or not bm.can_allocate(idle_tokens + n):
                break
            seq.num_new_tokens = n
            intra_batch_tokens = bm.allocate(seq, prefix, batch_prefixes)
            if not seq.preemptions:
                seq.cached_prompt_tokens = seq.num_cached_tokens
                seq.intra_batch_tokens = intra_batch_tokens
                self._intra_batch_tokens += intra_batch_tokens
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
        if self._inflight:
            raise RuntimeError("Finish the current batch before scheduling another step")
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
        # Only rows already selected for this forward pass can supply new prefixes.
        # The index expires on return, even when execution or validation fails.
        batch_prefixes: dict[int, int] = {}
        total = self.max_num_batched_tokens
        remaining = self._schedule_running(decode, scheduled, total, batch_prefixes, partial)
        self.last_decode_tokens = total - remaining
        # Scale the remaining budget by its fraction of the original token budget.
        self.prefill_budget = remaining
        if self.dynamic_chunked_prefill and remaining:
            self.prefill_budget = max(1, remaining * remaining // total)
        budget = self._schedule_running(partial, scheduled, self.prefill_budget, batch_prefixes)
        self.running.clear()
        self.running.extend(scheduled)
        self.running.extend(decode)
        self.running.extend(partial)
        if self.preemptions == self._previous_preemptions:
            budget = self._admit(scheduled, budget, batch_prefixes)
        self.last_prefill_tokens = self.prefill_budget - budget
        if not scheduled and not self.is_finished():
            raise RuntimeError("No schedulable work despite pending requests")
        self._inflight = tuple(scheduled)
        return scheduled

    def preempt(self, seq: Sequence):
        if seq.num_new_tokens:
            raise RuntimeError("Cannot preempt a sequence selected for the current step")
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        seq.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(seq)

    def abort(self):
        """Discard all logical KV state on engine shutdown, including pending writes."""
        for seq in chain(self.running, self.waiting):
            if seq.block_table:
                self.block_manager.deallocate(seq)
        self.running.clear()
        self.waiting.clear()
        self._inflight = ()
        self.block_manager.hash_to_block_id.clear()

    def _get_finish_reason(self, seq: Sequence) -> str | None:
        if not seq.ignore_eos and seq.last_token == self.eos:
            return "eos"
        if seq.num_completion_tokens >= seq.max_tokens:
            return "max_tokens"
        if len(seq) >= self.max_model_len:
            return "max_model_len"
        # The token just sampled needs a KV slot only if we run another forward pass.
        if seq.num_cached_tokens >= self.block_manager.capacity:
            return "kv_capacity"
        return None

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], seq_need_compute_logits: list[int]):
        # A consumer cannot finish without the writer of its same-step prefix.
        if tuple(seqs) != self._inflight:
            raise ValueError("Expected the complete scheduled batch in its original order")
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
            seq.finish_reason = self._get_finish_reason(seq)
            if seq.finish_reason is not None:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
        self._inflight = ()
