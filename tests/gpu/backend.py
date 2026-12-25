"""Test-only runner instrumentation, including ranks created by multiprocessing.spawn."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine import model_runner

from .logits import save_logits
from .numerics import controls
from .replay import Replay, comparisons


def _memory():
    return dict(allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated(),
                reserved_peak=torch.cuda.max_memory_reserved())


class ObservedRunner(model_runner.ModelRunner):
    """The original forward, graph and TP operations run unmodified."""

    def __init__(self, config, rank, connection, *, on_phase):
        self.log = Path(os.environ["NANO_P0_PHASE"]) / f"rank-{rank}.jsonl"
        self.observing = False
        super().__init__(config, rank, connection, on_phase=on_phase)
        self._record(event="ready", rank=rank, capacity=config.num_kvcache_blocks,
                     memory=_memory(), warmup=self.warmup_memory)
        self.head_calls = 0
        self.model.lm_head.register_forward_hook(self._count_head)
        if not self.enforce_eager:
            for size, graph in self.graphs.items():
                self.graphs[size] = SimpleNamespace(replay=self._observe_replay(size, graph))
        self.observing = True

    def _record(self, **data):
        with self.log.open("a", encoding="utf-8") as stream:
            print(json.dumps(data, allow_nan=False), file=stream)

    def warmup_model(self):
        super().warmup_model()
        self.warmup_memory = _memory()

    def _count_head(self, module, args, output):
        self.head_calls += 1

    def _observe_replay(self, bucket, graph):
        def replay():
            self.last_bucket = bucket
            if self.active == bucket:
                graph.replay()
                return
            slots = self.graph_vars["slot_mapping"][:bucket].tolist()
            if any(slot != -1 for slot in slots[self.active:]):
                raise AssertionError("A padded graph row can overwrite KV")
            # A padded row reads the first slot of its previous physical page.
            # Compare bytes so unchanged, uninitialized NaNs also compare equal.
            pages = self.graph_vars["block_tables"][self.active:bucket, 0].tolist()
            guarded = [p for p in {0, *pages} if p * self.block_size not in slots]
            if any(not 0 <= p < self.kv_cache.size(2) for p in guarded):
                raise AssertionError("Invalid physical page in padded graph row")
            before = self.kv_cache[:, :, guarded, 0].view(torch.uint8)
            graph.replay()
            if not torch.equal(self.kv_cache[:, :, guarded, 0].view(torch.uint8), before):
                raise AssertionError("CUDA graph changed a protected KV slot")
        return replay

    def run(self, batch, temperatures=None):
        if not self.observing:  # engine warmup has no allocated KV pool yet
            return super().run(batch, temperatures)
        self.last_bucket, self.active, self.head_calls = None, len(batch.rows), 0
        torch.cuda.reset_peak_memory_stats()
        result = super().run(batch, temperatures)
        if self.head_calls != int(bool(batch.sample_indices)):
            raise AssertionError("LM head was not gated by the sampled rows")
        self._record(event="step", digest=sha256(json.dumps(batch).encode()).hexdigest(),
                     bucket=self.last_bucket, head_calls=self.head_calls, memory=_memory())
        return result

    def exit(self):
        super().exit()
        self._record(event="closed")


def check_ranks(directory, tp, expected_steps):
    reference = None
    stats = []
    for rank in range(tp):
        events = [json.loads(line) for line in (directory / f"rank-{rank}.jsonl").read_text().splitlines()]
        if ([e["event"] for e in events] != ["ready"] + ["step"] * expected_steps + ["closed"]
                or events[0]["rank"] != rank):
            raise AssertionError(f"TP rank {rank} missed a step or did not shut down cleanly")
        rows = events[1:-1]
        trace = (events[0]["capacity"], [(r["digest"], r["bucket"], r["head_calls"]) for r in rows])
        if reference is not None and reference != trace:
            raise AssertionError(f"TP rank {rank} differs from rank zero")
        reference = trace
        stats.append(dict(**events[0], runtime_peak=max(r["memory"]["peak"] for r in rows)))
    return stats


def _capture(engine, case, graph, path):
    replay = Replay(engine, case, capture=True, graph=graph)
    try:
        system = replay.run()
    finally:
        (path / f"{case.name}.steps.json").write_text(json.dumps(replay.steps, indent=2))
    tensors = [torch.stack(rows) for rows in replay.logits]
    return system, tensors, replay.steps


def _record_case(engine, case, graph, path, reference, cold):
    system, tensors, steps = _capture(engine, case, graph, path)
    save_logits(path, case, tensors)
    if case.name.startswith("cold-"):
        cold[int(case.name.split("-")[1])] = tensors[0]
    checks = comparisons(case, tensors, reference, cold)
    samples = [[] for _ in case.prompts]
    for step_no, step in enumerate(steps, 1):
        batch_tokens = sum(r["new"] for r in step["rows"])
        head_rows = sum(r["sample"] for r in step["rows"])
        for row in step["rows"]:
            if row["sample"]:
                samples[row["request"]].append(dict(step=step_no, batch_tokens=batch_tokens,
                                                    head_rows=head_rows, graph_bucket=step["graph_bucket"],
                                                    new_tokens=row["new"], cached_tokens=row["cached"]))
    for row in checks:
        row.update(samples[row["request"]][row["position"]])
    return dict(case=case.name, system=system, comparisons=checks)


def isolated_reference(engine, cases, path):
    """Rebuild the scheduler for each request, without sharing, chunking or preemption."""
    requests = steps = samples = 0
    for case in cases:
        matrices = []
        for single in controls(case):
            stats, (logits,), _ = _capture(engine, single, False, path)
            if stats["cache"]["cached_tokens"] or stats["preemptions"]:
                raise AssertionError("Isolated reference was not cold")
            matrices.append(logits)
            requests += 1
            steps += stats["steps"]
            samples += len(logits)
        save_logits(path, case, matrices)
    return dict(cases=len(cases), requests=requests, samples=samples, steps=steps)


def _sample(engine, count, length):
    # Real sampling, separate from the forced-history comparisons.
    engine.reset_scheduler()
    prompts = [[1 + i] * length for i in range(count)]
    seen = []
    sampler = engine.model_runner.sampler

    def capture(logits, temperatures):
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite logits in sampling smoke test")
        seen.append(len(logits))
        return sampler(logits, temperatures)

    with patch.object(engine.model_runner, "sampler", capture):
        outputs = engine.generate(prompts, SamplingParams(max_tokens=8, ignore_eos=True), False)
    metrics = engine.get_metrics()
    vocab = engine._scheduler_config.hf_config.vocab_size
    if (len(outputs) != count or seen != [count] * 8 or metrics["kv_blocks_used"]
            or any(len(o["token_ids"]) != 8 or any(t < 0 or t >= vocab for t in o["token_ids"]) for o in outputs)):
        raise AssertionError("Incorrect samples, batching or KV release")
    return dict(length=length, requests=count, system=metrics, outputs=outputs)


def _bench(engine, settings, offline):
    from time import perf_counter, sleep

    from benchmarks.cli import parse_args
    from benchmarks.runner import run_workload

    args = parse_args([
        "--model", settings["model"], "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", "4096", "--max-num-batched-tokens", "2048", "--max-num-seqs", "32",
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]), "--enforce-eager", "--chunked-prefill",
        "--num-requests", "32", "--random-input-len", "128", "--random-output-len", "32",
        "--warmup-requests", "2", "--seed", "100", *([] if offline else ["--request-rate", "0"]),
    ], offline=offline)
    report = run_workload(engine, args, perf_counter, sleep)
    system = report["system"]
    if (system["completed_requests"], system["output_tokens"], system["kv_blocks_used"]) != (32, 1024, 0):
        raise AssertionError("Benchmark totals differ from the requested workload")
    return report


def run_engine(phase, settings, cases, path, reference):
    graph = phase == "graph"
    bench = phase in ("online", "offline")
    os.environ["NANO_P0_PHASE"] = str(path)
    torch.manual_seed(100)
    with patch.object(model_runner, "ModelRunner", model_runner.ModelRunner if bench else ObservedRunner):
        engine = LLM(enforce_eager=not graph, **settings)
    results, cold = [], {}
    try:
        if bench:
            return _bench(engine, settings, phase == "offline")
        if phase == "isolated":
            control = isolated_reference(engine, cases, path)
        elif phase in ("memory", "smoke"):
            points = [(1, 32)] if phase == "smoke" else [(1, 2048), (1, 1), (8, 1), (32, 1)]
            for count, length in points:
                results.append(_sample(engine, count, length))
        else:
            for case in cases:
                print(f"Running {case.name}", flush=True)
                results.append(_record_case(engine, case, graph, path, reference, cold))
    finally:
        engine.exit()
    if phase == "isolated":
        return dict(**control, ranks=check_ranks(path, 1, control["steps"]))
    ranks = check_ranks(path, settings["tensor_parallel_size"], sum(r["system"]["steps"] for r in results))
    flagged = [dict(case=result["case"], **c) for result in results
               for c in result.get("comparisons", []) if not c["passed"]]
    return dict(ranks=ranks, results=results, review=len(flagged),
                first_difference=flagged[0] if flagged else None)
