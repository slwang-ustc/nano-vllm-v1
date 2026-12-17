import atexit
from copy import copy
from dataclasses import fields
from math import isfinite
from multiprocessing import get_context
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.metrics import EngineMetrics
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class LLMEngine:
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
        self.ps = []
        self._senders = []
        self.model_runner = None
        ctx = get_context("spawn")
        try:
            for rank in range(1, config.tensor_parallel_size):
                reader, writer = ctx.Pipe(duplex=False)
                self._senders.append(writer)
                process = ctx.Process(target=ModelRunner, args=(config, rank, reader))
                try:
                    process.start()
                finally:
                    reader.close()
                self.ps.append(process)
            self.model_runner = ModelRunner(config, 0, self._senders)
            self._init_scheduler(config, perf_counter)
        except BaseException:
            if self.model_runner is not None:
                self.exit()
            else:
                self._close_workers(terminate=True)
            raise
        atexit.register(self.exit)

    def _init_scheduler(self, config, clock):
        self.scheduler = Scheduler(config)
        self._scheduler_config = config
        self._clock = clock
        self._metrics = EngineMetrics(config.enable_metrics, clock())

    @classmethod
    def simulated(cls, *, clock, advance, **settings):
        """Exercise the real scheduler with token IDs and a virtual clock, without a model."""
        settings.setdefault("num_kvcache_blocks", 4096)
        settings.setdefault("enable_metrics", True)
        config = Config(None, **settings)
        engine = cls.__new__(cls)
        engine.tokenizer = None
        engine.ps = []
        engine._senders = []
        engine.model_runner = _SimulatedRunner(advance)
        engine._init_scheduler(config, clock)
        return engine

    def _close_workers(self, *, terminate=False):
        for sender in self._senders:
            sender.close()
        for worker in self.ps:
            if not terminate:
                worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
            worker.close()
        self.ps.clear()
        self._senders.clear()

    def exit(self):
        if self.model_runner is None:
            return
        atexit.unregister(self.exit)
        try:
            self.model_runner.call("exit")
        finally:
            self.model_runner = None
            self._close_workers()

    def _sequence(self, prompt, sampling_params):
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Simulation accepts token IDs only")
            prompt = self.tokenizer.encode(prompt)
        return Sequence(prompt, sampling_params)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,
                    *, arrival_time: float | None = None) -> int:
        """arrival_time, when supplied, is a timestamp on the engine's monotonic clock."""
        now = self._clock()
        if arrival_time is not None and (not isfinite(arrival_time) or arrival_time > now):
            raise ValueError("arrival_time must be finite and no later than the current time")
        seq = self._sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        self._metrics.add(seq, now if arrival_time is None else arrival_time, len(self.scheduler.waiting))
        return seq.seq_id

    def step(self):
        started = self._clock()
        seqs = self.scheduler.schedule()
        self._metrics.scheduled(self.scheduler, seqs, started)
        token_ids, indices = self.model_runner.call("run", seqs)
        self.scheduler.postprocess(seqs, token_ids, indices)
        self._metrics.processed(seqs, indices, self._clock())
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, sum(len(seq) for seq in seqs if seq.is_finished)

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
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(prompts) != len(sampling_params):
            raise ValueError("Expected one SamplingParams per prompt")
        seqs = [self._sequence(prompt, sp) for prompt, sp in zip(prompts, sampling_params)]
        arrived = self._clock()
        self.scheduler.add_batch(seqs)
        for seq in seqs:
            self._metrics.add(seq, arrived, len(self.scheduler.waiting))
        del seqs
        if use_tqdm:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        outputs = {}
        num_total_tokens = 0
        t = perf_counter()
        while not self.is_finished():
            output, num_step_tokens = self.step()
            num_total_tokens += num_step_tokens
            if use_tqdm:
                total_throughput = num_total_tokens / (perf_counter() - t)
                pbar.set_postfix({"total_throughput": f"{int(total_throughput)}tok/s"})
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        if use_tqdm:
            pbar.close()
        return [
            {"text": self.tokenizer.decode(outputs[sid]) if self.tokenizer else "", "token_ids": outputs[sid]}
            for sid in sorted(outputs)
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
