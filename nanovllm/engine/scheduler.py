from collections import deque
from itertools import chain

from nanovllm.config import Config, validate_scheduler_limits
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
        validate_scheduler_limits(self.max_num_batched_tokens, self.max_num_seqs,
                                  self.max_model_len, self.enable_chunked)
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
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
        self.preemptions = 0
        self._preempted_this_step = False
        self.batched_seqs_limit = self.max_num_seqs
        if self.adaptive_batching:
            self.batched_seqs_limit = min(8, max(1, self.max_num_seqs // 2))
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

    def add(self, seq: Sequence | list[Sequence], *, require_idle: bool = False) -> None:
        """Validate the entire submission before changing any sequence or queue."""
        seqs = seq if isinstance(seq, list) else [seq]
        bm = self.block_manager
        capacity = bm.capacity
        for request in seqs:
            if not isinstance(request, Sequence):
                raise TypeError("Expected a Sequence or a list of Sequence objects")
            if len(request) >= self.max_model_len:
                raise ValueError(f"Prompt length {len(request)} must be < max_model_len ({self.max_model_len})")
            if len(request) > capacity:
                raise ValueError(f"Prompt length {len(request)} exceeds KV cache capacity of {capacity} tokens")
        if require_idle and not self.is_finished():
            raise RuntimeError("Drain pending requests with step() before calling generate()")
        for request in seqs:
            request.block_size = bm.block_size
        self.waiting.extend(seqs)

    def _record_cache_stats(self, seq: Sequence, intra_batch_tokens: int) -> None:
        """Count prompt reuse only on first admission, even if the request is replayed."""
        if seq.preemptions:
            return
        seq.cached_prompt_tokens = seq.num_cached_tokens
        seq.intra_batch_tokens = intra_batch_tokens
        self._intra_batch_tokens += intra_batch_tokens
        self._requests += 1
        self._hit_requests += int(seq.cached_prompt_tokens > 0)
        self._prompt_tokens += seq.num_prompt_tokens
        self._cached_tokens += seq.cached_prompt_tokens

    def _update_batched_seqs_limit(self) -> None:
        if not self.adaptive_batching:
            return
        bm = self.block_manager
        usage = len(bm.used_block_ids) / len(bm.blocks)
        if self._preempted_this_step or usage >= 0.9:
            self.batched_seqs_limit = max(1, self.batched_seqs_limit // 2)
        elif self.waiting and usage <= 0.7:
            increment = max(1, self.max_num_seqs // 32)
            self.batched_seqs_limit = min(self.max_num_seqs, self.batched_seqs_limit + increment)

    def _begin_prefill(self, remaining: int) -> int:
        """Set one shared budget for unfinished prefills and new admissions."""
        total = self.max_num_batched_tokens
        self.last_decode_tokens = total - remaining
        self.prefill_budget = remaining
        if self.dynamic_chunked_prefill and remaining:
            self.prefill_budget = max(1, remaining * remaining // total)
        return self.prefill_budget

    def schedule(self) -> list[Sequence]:
        if self._inflight:
            raise RuntimeError("Finish the current batch before scheduling another step")
        # Adjust the limit using the previous step's flag before starting this step.
        self._update_batched_seqs_limit()
        self._preempted_this_step = False
        bm = self.block_manager
        scheduled: list[Sequence] = []
        token_budget = self.max_num_batched_tokens

        # Schedule running requests first.
        in_prefill = False
        while len(scheduled) < len(self.running) and token_budget:
            seq = self.running[len(scheduled)]
            num_pending_tokens = len(seq) - seq.num_cached_tokens
            if not seq.num_completion_tokens or num_pending_tokens != 1:
                # An unfinished chunk spent the previous step's entire prefill
                # budget, so only the last running sequence can be partial.
                assert seq is self.running[-1]
                token_budget = self._begin_prefill(token_budget)
                in_prefill = True
            num_new_tokens = min(num_pending_tokens, token_budget)

            # Reclaim unscheduled tails until the whole planned chunk fits.
            while not bm.can_append(seq, num_new_tokens):
                preempted_seq = self.running.pop()
                self._preempt(preempted_seq)
                if preempted_seq is seq:
                    break

            # Self-preemption leaves only already scheduled requests in running.
            if seq.status == SequenceStatus.WAITING:
                break
            seq.num_new_tokens = num_new_tokens
            bm.may_append(seq)
            scheduled.append(seq)
            token_budget -= num_new_tokens

        if not in_prefill:
            token_budget = self._begin_prefill(token_budget)

        # Schedule waiting requests in order only if this step had no preemptions.
        if not self._preempted_this_step:
            while self.waiting and token_budget and len(self.running) < self.batched_seqs_limit:
                seq = self.waiting[0]
                prefix_cached_blocks = bm.get_prefix_cached_blocks(seq)
                num_pending_tokens = len(seq) - len(prefix_cached_blocks) * bm.block_size

                if not self.enable_chunked and num_pending_tokens > token_budget:
                    break
                num_new_tokens = min(num_pending_tokens, token_budget)
                if not bm.can_allocate(prefix_cached_blocks, num_new_tokens):
                    break

                seq.num_new_tokens = num_new_tokens
                intra_batch_tokens = bm.allocate(seq, prefix_cached_blocks)
                self._record_cache_stats(seq, intra_batch_tokens)
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                scheduled.append(seq)
                token_budget -= num_new_tokens

        self.last_prefill_tokens = self.prefill_budget - token_budget
        if not scheduled and not self.is_finished():
            raise RuntimeError("No schedulable work despite pending requests")
        self._inflight = tuple(scheduled)
        return scheduled

    def _preempt(self, seq: Sequence) -> None:
        """Release a sequence already removed from running and queue it for replay."""
        if seq.num_new_tokens:
            raise RuntimeError("Cannot preempt a sequence selected for the current step")
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        seq.preemptions += 1
        self.preemptions += 1
        self._preempted_this_step = True
        self.waiting.appendleft(seq)

    def abort(self):
        """Discard all logical KV state on engine shutdown, including pending writes."""
        bm = self.block_manager
        for seq in chain(self.running, self.waiting):
            if seq.block_table:
                bm.deallocate(seq)
        self.running.clear()
        self.waiting.clear()
        self._inflight = ()
        bm.hash_to_block_ids.clear()
        for block in bm.blocks:
            block.hash = -1
            block.token_ids = []
        bm.pending_block_ids.clear()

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
        self.block_manager.pending_block_ids.clear()
        self._inflight = ()
