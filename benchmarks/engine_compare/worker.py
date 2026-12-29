"""Isolated single-engine process for the paired eager benchmark."""
import atexit
from contextlib import redirect_stdout
from copy import copy
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID


SETTINGS = dict(tensor_parallel_size=1, enforce_eager=True, gpu_memory_utilization=0.80,
                max_model_len=4096, max_num_batched_tokens=2048, kvcache_block_size=256)
V1_SETTINGS = dict(chunked_prefill=True, adaptive_batching=False,
                   dynamic_chunked_prefill=False, enable_metrics=False)


def cuda_uuid(value):
    """PyTorch may expose CUuuid bytes or a printable device UUID."""
    raw = getattr(value, "bytes", value)
    if isinstance(raw, (bytes, bytearray, memoryview)) or hasattr(value, "bytes"):
        return UUID(bytes=bytes(raw))
    return UUID(str(value).removeprefix("GPU-"))


def check_sources(repo):
    root = repo / "nanovllm"
    sources = {}
    for name, module in list(sys.modules.items()):
        if name == "nanovllm" or name.startswith("nanovllm."):
            # engine, layers and models may be PEP 420 namespace packages.
            file = getattr(module, "__file__", None)
            paths = [file] if file else list(getattr(module, "__path__", ()))
            if len(paths) != 1 or not Path(paths[0]).resolve().is_relative_to(root):
                raise RuntimeError(f"Unexpected engine module {name} from {paths}")
            sources[name] = str(Path(paths[0]).resolve())
    if "nanovllm" not in sources:
        raise RuntimeError("No engine was imported")
    return sources


def load_engine(repo):
    if not sys.flags.isolated or not __debug__:
        raise RuntimeError("Run this worker with python -I -B and assertions enabled")
    if not (repo / "nanovllm" / "__init__.py").is_file() or "nanovllm" in sys.modules:
        raise RuntimeError("Expected an unpacked engine checkout and a fresh interpreter")
    sys.path.insert(0, str(repo))
    import nanovllm
    import nanovllm.engine.model_runner
    check_sources(repo)
    return nanovllm


def versions():
    import torch
    packages = ("transformers", "tokenizers", "triton", "flash-attn", "numpy", "xxhash", "safetensors", "tqdm")
    return dict(python=sys.version, executable=sys.executable, cuda=torch.version.cuda,
                nccl=torch.cuda.nccl.version(), torch=torch.__version__,
                dependencies={p: version(p) for p in packages})


def engine_settings(engine, max_seqs):
    if engine not in ("A", "B"):
        raise ValueError(f"Unknown engine {engine}")
    settings = dict(SETTINGS, max_num_seqs=max_seqs)
    if engine == "B":
        settings.update(V1_SETTINGS)
    return settings


def verify(engine, repo, model, max_seqs):
    """Compare the runtime and parsed local model before allocating any GPU."""
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none", HF_HUB_OFFLINE="1")
    repo = Path(repo).resolve(strict=True)
    model = str(Path(model).resolve(strict=True))
    load_engine(repo)
    import torch
    from transformers import AutoTokenizer
    from nanovllm.config import Config

    if torch.cuda.device_count():
        raise RuntimeError("CPU preflight requires a disabled device mask")
    config = Config(model, **engine_settings(engine, max_seqs))
    hf = config.hf_config
    if (getattr(hf, "dtype", None) != torch.bfloat16 or hf.torch_dtype != hf.dtype
            or hf.model_type != "qwen3" or config.max_model_len != SETTINGS["max_model_len"]):
        raise RuntimeError("Expected dense BF16 Qwen3 with dtype and torch_dtype and a 4096-token context")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    sample = "Nano-vLLM 单卡比较"
    ids = tokenizer.encode(sample)
    if tokenizer.decode(ids) != sample or tokenizer.eos_token_id != hf.eos_token_id:
        raise RuntimeError("Unexpected tokenizer round trip or EOS")
    check_sources(repo)
    keys = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "head_dim",
            "num_attention_heads", "num_key_value_heads", "vocab_size", "eos_token_id",
            "rope_theta", "rope_scaling", "attention_bias", "tie_word_embeddings", "max_position_embeddings")
    return dict(**versions(), max_model_len=config.max_model_len, dtype=str(hf.dtype), torch_dtype=str(hf.torch_dtype),
                config={key: getattr(hf, key) for key in keys},
                tokenizer=dict(type=type(tokenizer).__name__, eos=tokenizer.eos_token_id, ids=ids))


def check_idle(engine):
    scheduler = engine.scheduler
    blocks = scheduler.block_manager
    if (not engine.is_finished() or getattr(scheduler, "_inflight", ())
            or getattr(engine, "_retry_batch", None) or blocks.used_block_ids
            or len(blocks.free_block_ids) != len(blocks.blocks)):
        raise RuntimeError("Engine still has requests or live KV blocks")


def reset(engine, max_seqs, kv_blocks):
    """Change only the scheduler's admission limit and logical pool."""
    check_idle(engine)
    config = copy(engine.model_runner.config)
    if not 1 <= kv_blocks <= config.num_kvcache_blocks or not 1 <= max_seqs <= config.max_num_seqs:
        raise ValueError("Logical limits exceed physical engine configuration")
    config.num_kvcache_blocks = kv_blocks
    config.max_num_seqs = max_seqs
    if hasattr(engine, "reset_scheduler"):
        engine._scheduler_config = config
        engine.reset_scheduler()
    else:
        engine.scheduler = type(engine.scheduler)(config)
    check_idle(engine)
    scheduler = engine.scheduler
    blocks = scheduler.block_manager
    # Original Nano-vLLM and older V1 versions index a single block per hash.
    prefix_index = getattr(blocks, "hash_to_block_ids", None)
    if prefix_index is None:
        prefix_index = getattr(blocks, "hash_to_block_id", None)
    if prefix_index != {}:
        raise RuntimeError("Scheduler reset did not initialize an empty prefix cache index")
    if (len(blocks.blocks) != kv_blocks
            or scheduler.max_num_seqs != max_seqs
            or scheduler.max_num_batched_tokens != config.max_num_batched_tokens
            or blocks.block_size != config.kvcache_block_size):
        raise RuntimeError("Scheduler reset did not apply the requested limits")


def _events(row, arrival, submitted, timestamps):
    if (len(timestamps) != row["output_tokens"] or not isfinite(submitted)
            or any(not isfinite(t) for t in timestamps) or submitted < arrival
            or timestamps[0] < submitted or any(a > b for a, b in zip(timestamps, timestamps[1:]))):
        raise RuntimeError("Invalid token event count or time order")
    count = len(timestamps) - 1
    row.update(arrival_s=arrival, submitted_s=submitted, submission_lag_ms=(submitted - arrival) * 1000,
               token_times_s=timestamps, ttft_ms=(timestamps[0] - arrival) * 1000,
               latency_ms=(timestamps[-1] - arrival) * 1000,
               tpot_ms=(timestamps[-1] - timestamps[0]) * 1000 / count if count else None,
               itl_ms=[(b - a) * 1000 for a, b in zip(timestamps, timestamps[1:])])


def _online(engine, prompts, params, arrivals, sync, clock, sleep):
    # Both engines append to waiting in add_request. Only V1 returns an ID.
    scheduler = engine.scheduler
    postprocess = scheduler.postprocess
    # Original Nano-vLLM and older V1 versions call preempt().
    preempt_name = "_preempt" if hasattr(scheduler, "_preempt") else "preempt"
    preempt = getattr(scheduler, preempt_name)
    preemptions = 0
    indices = {}
    results = [None] * len(prompts)
    events = [[] for _ in prompts]
    submitted = []

    def count_preemption(seq):
        nonlocal preemptions
        preemptions += 1
        return preempt(seq)

    def observe(seqs, *args):
        before = [seq.num_completion_tokens for seq in seqs]
        postprocess(seqs, *args)
        now = clock() - start
        for seq, previous in zip(seqs, before):
            current = seq.num_completion_tokens
            if current == previous:
                continue  # An unfinished prefill chunk can yield a discarded sample.
            if current != previous + 1:
                raise RuntimeError("Unexpected number of tokens emitted in a step")
            events[indices[seq.seq_id]].append(now)

    with patch.object(scheduler, "postprocess", observe), patch.object(scheduler, preempt_name, count_preemption):
        sync()
        start = clock()
        i = steps = 0
        while i < len(prompts) or not engine.is_finished():
            while i < len(prompts) and arrivals[i] <= clock() - start:
                engine.add_request(prompts[i], params[i])
                submitted.append(clock() - start)
                indices[scheduler.waiting[-1].seq_id] = i
                i += 1
            if engine.is_finished():
                sleep(max(1e-9, arrivals[i] - (clock() - start)))
                continue
            completed, _ = engine.step()
            steps += 1
            for seq_id, tokens in completed:
                index = indices[seq_id]
                if results[index] is not None:
                    raise RuntimeError("Duplicate completion")
                results[index] = tokens
        sync()
        elapsed = clock() - start
    return elapsed, results, submitted, events, steps, preemptions


def measure(engine, case, sampling, vocab, sync, clock=time.perf_counter, sleep=time.sleep):
    requests = case["requests"]
    prompts = [req["prompt"] for req in requests]
    params = [sampling(temperature=0.6, ignore_eos=True, max_tokens=req["output_len"]) for req in requests]
    arrivals = [req["arrival_s"] for req in requests]
    if (not prompts or any(not isfinite(t) or t < 0 or (i and t < arrivals[i - 1])
                           for i, t in enumerate(arrivals)) or (case["offline"] and any(arrivals))):
        raise ValueError("Invalid arrivals")
    if any(not prompt or any(type(t) is not int or not 0 <= t < vocab for t in prompt)
           or type(param.max_tokens) is not int or param.max_tokens <= 0
           or len(prompt) + param.max_tokens > SETTINGS["max_model_len"]
           for prompt, param in zip(prompts, params)):
        raise ValueError("Invalid prompt or generation length")
    if case["offline"]:
        sync()
        start = clock()
        generated = engine.generate(prompts, params, use_tqdm=False)
        sync()
        elapsed = clock() - start
        outputs = [item["token_ids"] for item in generated]
    else:
        elapsed, outputs, submitted, events, steps, preemptions = _online(
            engine, prompts, params, arrivals, sync, clock, sleep)

    check_idle(engine)
    if not isfinite(elapsed) or elapsed <= 0 or len(outputs) != len(prompts):
        raise RuntimeError("Invalid measurement or incomplete batch")
    rows = []
    for i, tokens in enumerate(outputs):
        if (tokens is None or len(tokens) != requests[i]["output_len"]
                or any(type(t) is not int or not 0 <= t < vocab for t in tokens)):
            raise RuntimeError(f"Invalid output at workload index {i}")
        row = dict(workload_index=i, prompt_tokens=len(prompts[i]), output_tokens=len(tokens))
        if not case["offline"]:
            _events(row, arrivals[i], submitted[i], events[i])
        rows.append(row)
    result = dict(elapsed_s=elapsed, completed_requests=len(rows), prompt_tokens=sum(map(len, prompts)),
                  output_tokens=sum(map(len, outputs)), requests=rows,
                  output_sha256=sha256(json.dumps(outputs).encode()).hexdigest())
    if not case["offline"]:
        result["steps"] = steps
        result["preemptions"] = preemptions
        if case["case"] == "S2":
            second = next(i for i, t in enumerate(arrivals) if t > 0)
            result["overlap_count"] = sum(ts[0] <= submitted[second] < ts[-1] for ts in events[:second])
    return result


def _write(directory, name, data):
    with (directory / f"{name}.json").open("x") as out:
        json.dump(data, out, allow_nan=False)
    print(name, {k: data[k] for k in ("elapsed_s", "physical_kv_blocks", "compile_count") if k in data},
          flush=True)


def _warmups(vocab):
    rng = random.Random(0)
    for n, length, output in ((2, 128, 8), (1, 128, 2), (1, 3072, 3), (16, 128, 4)):
        yield dict(case="warmup", seed=0, max_num_seqs=n, offline=True, requests=[
            dict(prompt=[rng.randrange(vocab) for _ in range(length)], output_len=output, arrival_s=0)
            for _ in range(n)
        ])


def read_cases(path):
    from benchmarks.workload import workload_fingerprint

    cases = json.loads(path.read_text())
    names = set()
    for case in cases:
        name = case["case"]
        if name not in {"D1", "D2", "S1", "S2", "S3", "smoke", "calibration"} or name in names:
            raise ValueError("Unknown or duplicate case")
        names.add(name)
        if case["max_num_seqs"] != len(case["requests"]):
            raise ValueError(f"Incorrect sequence limit for {name}")
        if workload_fingerprint(SimpleNamespace(**req) for req in case["requests"]) != case["fingerprint"]:
            raise ValueError(f"Workload fingerprint mismatch for {name}")
    return cases


def run(path):
    job = json.loads(path.read_text())
    repo = Path(job["repo"]).resolve(strict=True)
    if job["engine"] not in ("A", "B"):
        raise ValueError("Unknown engine")
    if not job["uuid"].startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != job["uuid"]:
        raise RuntimeError("Expected one specific GPU UUID in CUDA_VISIBLE_DEVICES")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    cases = read_cases(path.parent / job["workload_path"])
    sys.path.pop(0)
    package = load_engine(repo)
    if hasattr(package.LLM, "reset_scheduler") != (job["engine"] == "B"):
        raise ValueError("Checkout does not match the requested engine API")
    import numpy as np
    import torch
    from torch._dynamo import utils

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device")
    device = torch.cuda.get_device_properties(0)
    if cuda_uuid(device.uuid) != UUID(job["uuid"][4:]):
        raise RuntimeError("CUDA device UUID mismatch")

    settings = engine_settings(job["engine"], job["max_num_seqs"])
    started = time.perf_counter()
    engine = package.LLM(job["model"], **settings)
    atexit.unregister(engine.exit)
    try:
        torch.cuda.synchronize()
        startup = time.perf_counter() - started
        runner = engine.model_runner
        config = runner.config
        hf = config.hf_config
        if (any(getattr(config, k) != v for k, v in settings.items())
                or not runner.enforce_eager or hasattr(runner, "graphs") or runner.world_size != 1
                or hf.dtype != torch.bfloat16 or hf.torch_dtype != hf.dtype
                or runner.kv_cache.dtype != hf.dtype or next(runner.model.parameters()).dtype != hf.dtype):
            raise RuntimeError("Effective model or eager engine configuration mismatch")
        physical = runner.kv_cache.shape[2]
        if config.num_kvcache_blocks != physical:
            raise RuntimeError("Incorrect physical KV block count")
        limit = physical if job["kv_blocks"] is None else job["kv_blocks"]

        def trial(case):
            reset(engine, case["max_num_seqs"], limit)
            random.seed(case["seed"])
            np.random.seed(case["seed"])
            torch.manual_seed(case["seed"])
            utils.clear_compilation_metrics()
            result = measure(engine, case, package.SamplingParams, hf.vocab_size, torch.cuda.synchronize)
            result.update(compile_count=sum(not c.is_runtime for c in utils.get_compilation_metrics()),
                          physical_kv_blocks=physical, kv_blocks=len(engine.scheduler.block_manager.blocks),
                          kv_blocks_used=len(engine.scheduler.block_manager.used_block_ids),
                          engine=job["engine"], **{k: v for k, v in case.items() if k != "requests"})
            return result

        warmups = [trial(case) for case in _warmups(hf.vocab_size)]
        runtime = dict(engine=job["engine"], physical_kv_blocks=physical, kv_blocks=limit, settings=settings,
                       device=device.name, uuid=job["uuid"], startup_s=startup, warmups=warmups,
                       dtype=str(hf.dtype), modules=check_sources(repo), **versions())
        _write(path.parent, "runtime", runtime)
        for case in cases:
            result = trial(case)
            check_sources(repo)
            _write(path.parent, case["case"], result)
    finally:
        engine.exit()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--check":
        with redirect_stdout(sys.stderr):
            details = verify(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
        print(json.dumps(details, sort_keys=True, allow_nan=False))
    elif len(sys.argv) == 2:
        run(Path(sys.argv[1]))
    else:
        raise SystemExit("Expected JOB.json or --check ENGINE REPO MODEL MAX_SEQS")
