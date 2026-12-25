import atexit
from copy import copy
from dataclasses import fields
from math import isfinite
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.ipc import BatchPreparationError
from nanovllm.engine.metrics import EngineMetrics
from nanovllm.engine.scheduler import PromptBudgetError, Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.workers import WorkerGroup
from nanovllm.sampling_params import SamplingParams


class LLMEngine:
    # Only device-backed engines have workers, even at TP=1.
    _workers = None
    _failure = None

    def __init__(self, model, **kwargs):
        if model is None:
            raise ValueError("Use LLM.simulated() for CPU-only scheduling")
        import torch
        from transformers import AutoTokenizer
        from nanovllm.engine.model_runner import ModelRunner

        config_fields = {field.name for field in fields(Config)}
        config = Config(model, **{k: v for k, v in kwargs.items() if k in config_fields})
        visible = torch.cuda.device_count()
        if config.tensor_parallel_size > visible:
            raise ValueError(f"TP={config.tensor_parallel_size} requires more than {visible} visible GPUs")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self._workers = WorkerGroup()
        self.model_runner = self._workers.start(config, ModelRunner)
        try:
            self._init_scheduler(config, perf_counter)
        except BaseException as error:
            try:
                self.exit()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise
        atexit.register(self.exit)

    def _init_scheduler(self, config, clock):
        self.scheduler = Scheduler(config)
        self._scheduler_config = config
        self._clock = clock
        self._metrics = EngineMetrics(config.enable_metrics, clock())
        self._retry_batch = None
        self._recovering = False

    @classmethod
    def simulated(cls, *, clock, advance, **settings):
        """Exercise the real scheduler with token IDs and a virtual clock, without a model."""
        settings.setdefault("num_kvcache_blocks", 4096)
        settings.setdefault("enable_metrics", True)
        config = Config(None, **settings)
        engine = cls.__new__(cls)
        engine.tokenizer = None
        engine.model_runner = _SimulatedRunner(advance)
        engine._init_scheduler(config, clock)
        return engine

    def _check_open(self):
        if self._failure is not None:
            raise RuntimeError(f"Engine failed and must be recreated. Cause: {self._failure}")
        if self.model_runner is None:
            raise RuntimeError("Engine has been closed")

    def _check_submission(self):
        self._check_open()
        # An interrupted generate() may have queued work beyond the failed
        # step. A new call must never take ownership of its remaining outputs.
        if self._recovering and not self.is_finished():
            raise RuntimeError("Drain interrupted requests with step() before submitting new work, or exit()")
        self._recovering = False

    def exit(self):
        if self.model_runner is None:
            return
        atexit.unregister(self.exit)
        runner, self.model_runner = self.model_runner, None
        try:
            if self._failure is not None and self._workers is not None:
                # A partial dispatch may have stranded peers inside a collective.
                # Never send another batch or shutdown message down those pipes.
                try:
                    self._workers.close(terminate=True)
                finally:
                    runner.exit()
            else:
                try:
                    runner.call("exit")
                finally:
                    if self._workers is not None:
                        self._workers.close()
        finally:
            self._retry_batch = None
            if hasattr(self, "scheduler"):
                self.scheduler.abort()
            if hasattr(self, "_metrics"):
                self._metrics.cancel_pending()

    def _fail(self, error):
        self._failure = f"{type(error).__name__}: {error}"
        try:
            self.exit()
        except Exception as cleanup_error:
            # Preserve the execution error even if CUDA teardown fails too.
            self._failure += f" (cleanup failed: {cleanup_error})"

    def _sequence(self, prompt, sampling_params):
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Simulation accepts token IDs only")
            prompt = self.tokenizer.encode(prompt)
        return Sequence(prompt, sampling_params)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,
                    *, arrival_time: float | None = None) -> int:
        """arrival_time, when supplied, is a timestamp on the engine's monotonic clock."""
        self._check_submission()
        now = self._clock()
        if arrival_time is not None and (not isfinite(arrival_time) or arrival_time > now):
            raise ValueError("arrival_time must be finite and no later than the current time")
        seq = self._sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        self._metrics.add(seq, now if arrival_time is None else arrival_time, len(self.scheduler.waiting))
        return seq.seq_id

    def step(self, *, return_finish_reason: bool = False):
        """Return finished (request ID, token IDs) rows, optionally with a reason, and their total length."""
        self._check_open()
        if self._retry_batch is None:
            started = self._clock()
            try:
                seqs = self.scheduler.schedule()
            except PromptBudgetError as error:
                self._metrics.cancel(error.request_id)
                raise
            except BaseException as error:
                self._fail(error)
                raise
            if not seqs:
                return [], 0
        else:
            seqs, started = self._retry_batch
        try:
            token_ids, indices = self.model_runner.call("run", seqs)
        except BaseException as error:
            if isinstance(error, BatchPreparationError) or (self._workers is None and isinstance(error, Exception)):
                # No device or worker has seen this batch. Keep the exact writer/
                # reader ordering and reservations for the next step().
                self._retry_batch = seqs, started
                self._recovering = True
            else:
                self._fail(error)
            raise
        self._retry_batch = None
        try:
            self._metrics.scheduled(self.scheduler, seqs, started)
            self.scheduler.postprocess(seqs, token_ids, indices)
            self._metrics.processed(seqs, indices, self._clock())
        except BaseException as error:
            self._fail(error)
            raise
        outputs = []
        total = 0
        for seq in seqs:
            if seq.is_finished:
                row = (seq.seq_id, seq.completion_token_ids)
                outputs.append((*row, seq.finish_reason) if return_finish_reason else row)
                total += len(seq)
        return outputs, total

    def is_finished(self):
        return self.scheduler.is_finished()

    def get_metrics(self) -> dict:
        """Return current counters and rates since initialization or the last reset."""
        return self._metrics.snapshot(self.scheduler, self._clock())

    def drain_request_metrics(self) -> list[dict]:
        """Consume completed records when enable_metrics=True, without resetting counters."""
        return self._metrics.drain()

    def reset_metrics(self, *, start_time: float | None = None):
        """Start a fresh measurement window. Existing cached KV remains reusable."""
        if not self.is_finished():
            raise RuntimeError("Cannot reset metrics while requests are in flight")
        self.scheduler.reset_stats()
        self._metrics.reset(self._clock() if start_time is None else start_time)

    def reset_scheduler(self, *, chunked_prefill: bool | None = None, adaptive_batching: bool | None = None,
                        dynamic_chunked_prefill: bool | None = None):
        """Drop logical KV mappings and metrics, optionally switching idle scheduling policies."""
        if self.model_runner is None or not self.is_finished():
            raise RuntimeError("Resetting the scheduler requires an open, idle engine")
        # Preserve the actual per-rank KV capacity and effective context limit.
        # Reconstructing Config would reload the model configuration.
        config = copy(self._scheduler_config)
        if chunked_prefill is not None:
            config.chunked_prefill = chunked_prefill
        if adaptive_batching is not None:
            config.adaptive_batching = adaptive_batching
        if dynamic_chunked_prefill is not None:
            config.dynamic_chunked_prefill = dynamic_chunked_prefill
        config.chunked_prefill = config.chunked_prefill or config.dynamic_chunked_prefill
        self._init_scheduler(config, self._clock)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        self._check_submission()
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(prompts) != len(sampling_params):
            raise ValueError("Expected one SamplingParams per prompt")
        seqs = [self._sequence(prompt, sp) for prompt, sp in zip(prompts, sampling_params)]
        if use_tqdm:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        submitted = set()
        try:
            arrived = self._clock()
            self.scheduler.add_batch(seqs)
            for seq in seqs:
                submitted.add(seq.seq_id)
                self._metrics.add(seq, arrived, len(self.scheduler.waiting))
            del seqs
            outputs = {}
            num_total_tokens = 0
            t = perf_counter()
            while not self.is_finished():
                output, num_step_tokens = self.step(return_finish_reason=True)
                num_total_tokens += num_step_tokens
                if use_tqdm:
                    total_throughput = num_total_tokens / (perf_counter() - t)
                    pbar.set_postfix({"total_throughput": f"{int(total_throughput)}tok/s"})
                for seq_id, token_ids, reason in output:
                    outputs[seq_id] = token_ids, reason
                    if use_tqdm:
                        pbar.update(1)
        except PromptBudgetError:
            # No running requests at a late rejection. Discard only unstarted
            # prompts owned by this generate() call, preserving other submitters.
            if submitted:
                for request_id in self.scheduler.cancel_waiting(submitted):
                    self._metrics.cancel(request_id)
            raise
        finally:
            if submitted and not self.is_finished():
                self._recovering = True
            if use_tqdm:
                pbar.close()
        return [
            {
                "text": self.tokenizer.decode(token_ids) if self.tokenizer else "",
                "token_ids": token_ids,
                "finish_reason": reason,
            }
            for _, (token_ids, reason) in sorted(outputs.items())
        ]


class _SimulatedRunner:
    """Synthetic time and output tokens for control-plane tests, never model performance."""

    def __init__(self, advance):
        self.advance = advance

    def call(self, method, seqs=None):
        if method == "exit":
            return
        self.advance(0.001 + 0.00001 * sum(s.num_new_tokens for s in seqs))
        indices = [i for i, s in enumerate(seqs) if s.num_context_tokens == len(s)]
        return [1] * len(indices), indices
