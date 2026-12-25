"""Run isolated serving workloads on a real engine or a CPU scheduling simulation."""
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
import os
import platform
import sys
import time

from benchmarks.gpu_monitor import monitor_gpus
from benchmarks.metrics import summarize, summarize_profiles
from benchmarks.workload import build_workload, validate_fixed_length, workload_fingerprint


class SimulationClock:
    """Virtual time advances only on synthetic execution and idle gaps."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def seed_sampler(seed: int):
    """Seed rank-zero sampling only in a real engine process."""
    import torch
    torch.manual_seed(seed)


def _policies(args):
    return dict(chunked_prefill=args.chunked_prefill, adaptive_batching=args.adaptive_batching,
                dynamic_chunked_prefill=args.dynamic_chunked_prefill)


@contextmanager
def engine_session(args):
    """Share a single engine among trials with identical resource limits."""
    if getattr(args, "dry_run", False):
        raise ValueError("A dry run cannot start an engine")
    from nanovllm import LLM

    settings = dict(max_model_len=args.max_model_len, max_num_batched_tokens=args.max_num_batched_tokens,
                    max_num_seqs=args.max_num_seqs, enable_metrics=True, **_policies(args))
    if args.simulate:
        clock = SimulationClock()
        wait = clock.advance
        engine = LLM.simulated(clock=clock, advance=wait, num_kvcache_blocks=args.num_kvcache_blocks, **settings)
    else:
        seed_sampler(args.seed)
        clock, wait = time.perf_counter, time.sleep
        engine = LLM(args.model, tensor_parallel_size=args.tensor_parallel_size,
                     gpu_memory_utilization=args.gpu_memory_utilization,
                     enforce_eager=args.enforce_eager, **settings)
    try:
        yield engine, clock, wait
    finally:
        engine.exit()


def _validate_inputs(engine, prompts, params, arrivals, profiles):
    n = len(prompts)
    if len(params) != n or len(arrivals) != n or (profiles is not None and len(profiles) != n):
        raise ValueError("Expected matching prompt, sampling, arrival and profile counts")
    if any(not isfinite(t) or t < 0 or (i and t < arrivals[i - 1]) for i, t in enumerate(arrivals)):
        raise ValueError("Arrival offsets must be finite, nonnegative and nondecreasing")
    scheduler = engine.scheduler
    capacity = scheduler.block_manager.capacity
    for prompt, sampling in zip(prompts, params):
        validate_fixed_length(len(prompt), sampling.max_tokens, scheduler.max_model_len, capacity)


def measure(engine, prompts, params, arrivals, clock, wait, *, trace=None, profiles=None):
    """Replay scheduled arrivals. Match completions to input indices even when reordered."""
    if not isinstance(params, (list, tuple)):
        params = [params] * len(prompts)
    _validate_inputs(engine, prompts, params, arrivals, profiles)
    return _replay(engine, prompts, params, arrivals, clock, wait, trace=trace, profiles=profiles)


def _replay(engine, prompts, params, arrivals, clock, wait, *, profiles, trace=None):
    n = len(prompts)
    submitted = {}
    records = []
    i = 0
    start = clock()
    engine.reset_metrics(start_time=start)
    while i < n or not engine.is_finished():
        now = clock()
        while i < n and start + arrivals[i] <= now:
            request_id = engine.add_request(prompts[i], params[i], arrival_time=start + arrivals[i])
            submitted[request_id] = i
            i += 1
        if engine.is_finished():
            wait(max(0.0, start + arrivals[i] - clock()))
            continue
        engine.step()
        records.extend(engine.drain_request_metrics())
        if trace is not None:
            snap = engine.get_metrics()
            trace.append(dict(step=snap["steps"], elapsed_s=snap["elapsed_s"],
                              running=snap["running"], waiting=snap["waiting"],
                              kv_usage=snap["kv_usage"], preemptions=snap["preemptions"],
                              **snap["last_step"]))
    system = engine.get_metrics()
    if len(records) != n or len(submitted) != n or {r["request_id"] for r in records} != submitted.keys():
        raise RuntimeError("Completion records do not match submitted requests.")
    for row in records:
        idx = submitted[row["request_id"]]
        if row["output_tokens"] != params[idx].max_tokens or row["prompt_tokens"] != len(prompts[idx]):
            raise RuntimeError(f"Unexpected token count for request {row['request_id']}")
        row["workload_index"] = idx
        row["arrival_s"] = arrivals[idx]
        row["profile"] = profiles[idx] if profiles is not None else f"{len(prompts[idx])}:{params[idx].max_tokens}"
    return system, records


def _prepare(requests):
    from nanovllm import SamplingParams

    return dict(
        prompts=[r.prompt for r in requests],
        params=[SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=r.output_len) for r in requests],
        arrivals=[r.arrival_s for r in requests],
        profiles=[r.profile for r in requests],
    )


def _generate(engine, prompts, params, profiles):
    """Time the complete offline generate call, including final detokenization."""
    engine.reset_metrics()
    outputs = engine.generate(prompts, params, use_tqdm=False)
    system = engine.get_metrics()
    # generate assigns monotonic sequence IDs in input order. Completion order can differ.
    rows = sorted(engine.drain_request_metrics(), key=lambda r: r["request_id"])
    if len(outputs) != len(prompts) or len(rows) != len(prompts):
        raise RuntimeError("Missing output or offline completion record")
    for i, (row, output) in enumerate(zip(rows, outputs)):
        if (row["prompt_tokens"] != len(prompts[i]) or row["output_tokens"] != params[i].max_tokens
                or len(output["token_ids"]) != params[i].max_tokens):
            raise RuntimeError(f"Unexpected lengths for offline request {i}")
        row.update(workload_index=i, arrival_s=0.0, profile=profiles[i])
    return system, rows


def _reset_sampling(args, clock):
    if not args.simulate:
        seed_sampler(args.seed)
    elif isinstance(clock, SimulationClock):
        # Identical virtual intervals across repeats regardless of previous idle gaps.
        clock.now = 0.0


def _warmup(engine, args, clock, wait):
    engine.reset_scheduler(**_policies(args))
    elapsed = 0.0
    if args.warmup_requests:
        inputs = _prepare(build_workload(args, warmup=True))
        _reset_sampling(args, clock)
        system, _ = measure(engine, clock=clock, wait=wait, **inputs)
        elapsed = system["elapsed_s"]
        # reset_metrics alone would allow hits on prefixes computed by warmup.
        engine.reset_scheduler()
    return dict(requests=args.warmup_requests, elapsed_s=elapsed, cache_reset=True)


def _environment_id(args):
    """Detect changes of host, device selection and model path without a device probe."""
    if args.simulate:
        return "simulation"
    fields = [platform.node(), os.path.realpath(args.model), getattr(sys.modules.get("torch"), "__version__", "")]
    fields.extend(os.environ.get(name, "<unset>") for name in
                  ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"))
    return sha256("\0".join(fields).encode()).hexdigest()


def run_workload(engine, args, clock, wait):
    """Run one trial. Model initialization and request warmup are outside the timed window."""
    # Validate the measured requests before warmup submits any work.
    requests = build_workload(args)
    inputs = _prepare(requests)
    _validate_inputs(engine, **inputs)
    warmup = _warmup(engine, args, clock, wait)
    fingerprint = workload_fingerprint(requests)
    trace = [] if args.record_steps else None
    _reset_sampling(args, clock)
    with monitor_gpus(0 if args.simulate else args.gpu_monitor_interval) as samples:
        if args.offline:
            system, records = _generate(engine, inputs["prompts"], inputs["params"], inputs["profiles"])
        else:
            system, records = _replay(engine, clock=clock, wait=wait, trace=trace, **inputs)

    system["effective_max_model_len"] = engine.scheduler.max_model_len
    system["environment_id"] = _environment_id(args)
    thresholds = {"ttft_ms": args.slo_ttft_ms, "tpot_ms": args.slo_tpot_ms, "latency_ms": args.slo_e2e_ms}
    limits = {key: value for key, value in thresholds.items() if value is not None}
    elapsed = system["elapsed_s"]
    return dict(mode="simulation" if args.simulate else "inference", config=vars(args).copy(),
                workload_fingerprint=fingerprint, warmup=warmup, system=system, requests=records,
                summary=summarize(records, elapsed, limits), profiles=summarize_profiles(records, elapsed, limits),
                gpu_samples=samples, step_trace=trace)


def benchmark(args):
    if getattr(args, "matrix", False):
        raise ValueError("Use the sweep runner for an experiment matrix")
    with engine_session(args) as (engine, clock, wait):
        return run_workload(engine, args, clock, wait)
