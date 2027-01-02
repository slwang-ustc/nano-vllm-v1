# Engine architecture

**English** · [简体中文](../zh-CN/architecture.md) · [Project home](../../README.md)

Nano-vLLM-v1 runs a single engine on one host. The engine owns the request
queues and the mapping from sequences to cache blocks. Inference workers own
the model shards and the GPU memory that stores keys and values. This split
also lets the CPU simulator exercise the same scheduling decisions without
allocating model weights.

## From prompt to result

| Stage | What happens | Source |
|---|---|---|
| Submit | Tokenize text or accept token IDs, create sequences with request IDs, then call `Scheduler.add()` to validate and enqueue the submission before counting it. | [LLMEngine](../../nanovllm/engine/llm_engine.py) |
| Schedule | Prioritize decode, continue partial prompts and admit new requests within token, sequence and cache limits. | [Scheduler](../../nanovllm/engine/scheduler.py) |
| Reserve | Pin matching blocks, allocate space for writes and index the blocks that will become full this step so later rows can share them. | [BlockManager](../../nanovllm/engine/block_manager.py) |
| Execute | Build positions, attention metadata and physical KV slots. Run the model, then sample only rows that have reached the end of their current input. | [ModelRunner](../../nanovllm/engine/model_runner.py) |
| Postprocess | Validate the batch, advance cached lengths, append sampled tokens, release finished requests' block references and clear pending block IDs. | [Scheduler](../../nanovllm/engine/scheduler.py) |
| Observe | Record step counts and, when enabled, the times at which output tokens became available. | [EngineMetrics](../../nanovllm/engine/metrics.py) |

The engine runs this loop until both queues are empty. A partial prefill can
advance the [KV cache](kv-cache.md) without emitting a token. See the
[scheduler walkthrough](scheduler.md) for a mixed batch worked step by step.

## Running a dense Qwen3 checkpoint

Use Python 3.10–3.12, NVIDIA GPUs, CUDA-enabled PyTorch and NCCL. The project
also depends on FlashAttention, Triton, Transformers and xxhash. See the
[package metadata](../../pyproject.toml) for version constraints. From the
repository root, install the project in your GPU environment.

```bash
python -m pip install -e .
```

The runner constructs [Qwen3ForCausalLM](../../nanovllm/models/qwen3.py).
Use a local dense checkpoint with its tokenizer, `config.json` and all weight
shards. The [weight loader](../../nanovllm/utils/loader.py) reads
`*.safetensors` directly in the model directory. Check that every shard listed
in the checkpoint index is present before launch.

Replace the model path and save the following as a Python script. The main
guard keeps spawned workers from launching the engine again.

```python
from nanovllm import LLM, SamplingParams


def main():
    llm = LLM(
        "/path/to/Qwen3-14B",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_num_batched_tokens=1024,
        adaptive_batching=True,
        dynamic_chunked_prefill=True,
        enable_metrics=True,
    )
    try:
        prompts = ["Explain prefix caching.", "What is a decode step?"]
        params = [SamplingParams(temperature=0.6, max_tokens=n) for n in (128, 64)]
        for result in llm.generate(prompts, params):
            print(result["text"], len(result["token_ids"]), result["finish_reason"])
        print(llm.get_metrics()["cache"])
        print(llm.drain_request_metrics())
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
```

`generate()` accepts a list of strings or a list of token ID lists. Pass one
[SamplingParams](../../nanovllm/sampling_params.py) for the whole batch or one
per prompt. The sampler requires `temperature > 1e-10`. Each result is a
dictionary with `text`, `token_ids` and `finish_reason`, returned in input order.
The [scheduler](scheduler.md#kv-capacity-per-request) reports `eos` (unless
`ignore_eos=True`), `max_tokens`, `max_model_len` or `kv_capacity` in that
priority order. For chat messages, apply the tokenizer's chat template first,
as shown in [example.py](../../example.py).

For manual scheduling, `add_request()` returns the request ID. By default,
`step()` returns a list of completed `(request_id, output_token_ids)` pairs and
the sum of input and output lengths for those requests.
Before calling `generate()` with new prompts, use `step()` until `is_finished()`
so that you receive all pending results with their request IDs.
`step(return_finish_reason=True)` returns
`(request_id, output_token_ids, finish_reason)` triples with the same token total.
Use the [metrics API](metrics.md) for actual per-step work and first-token timing.

## Execution and tensor parallelism

| [Engine option](../../nanovllm/config.py) | Default | Behavior |
|---|---|---|
| `tensor_parallel_size` | `1` | One process per GPU, 1–8 ranks on one host. |
| `max_model_len` | `40960` | Capped by the checkpoint's maximum position count. |
| `gpu_memory_utilization` | `0.9` | Fraction of total device memory used to calculate the KV budget after profiling. |
| `enforce_eager` | `False` | Set to `True` to disable CUDA Graphs. Selected operators still use `torch.compile`. |
| `enable_metrics` | `False` | Keep completed request timings until the caller drains them. |

Before starting workers the engine resolves the context limit and checks the
[scheduling budget](scheduler.md#configuration-and-submission-checks). Warmup
uses the smaller of these two values as its input length. With chunking off
and an automatic budget, a longer context can increase warmup work and change
the memory available for KV.

Start one Python process. The engine spawns the remaining ranks and initializes
NCCL at `tcp://localhost:2333`. Keep that port free. Select a tensor-parallel
size that fits the visible GPUs and evenly divides attention heads, KV heads,
vocabulary size and the sharded linear dimensions.

- **Initialization.** Each rank loads its weights and runs a synthetic forward
  pass to measure peak memory before allocating KV. All ranks use the smallest
  available block count. [Worker startup](../../nanovllm/engine/workers.py) checks
  each rank at device setup, weight loading, memory profiling, KV allocation
  and final readiness after optional graph capture. Rank 0 waits up to 600 seconds
  for peers at each checkpoint. The [benchmark](benchmark.md) warms up requests separately.
- **Dispatch.** Rank 0 serializes one [StepBatch](../../nanovllm/engine/ipc.py)
  and sends it over a dedicated pipe to each worker. Each row carries the
  current token slice, cached offset and complete block table. A worker can
  reconstruct positions after preemption without receiving the full history.
  Each POSIX pipe write has a 60-second deadline per batch and worker.
  Large messages can exceed 1 MiB. The pipe deadline does not interrupt a
  running GPU kernel or NCCL collective.
- **Attention.** [Triton writes KV](../../nanovllm/layers/attention.py) to the
  selected slots. All eager batches, including pure decode, use variable-length
  FlashAttention. CUDA Graph replay uses `flash_attn_with_kvcache` and requires
  a block table, a captured batch size large enough for the batch and exactly
  one decode token per row. A one-token prompt still counts as prefill.
  Padded rows have slot `-1` so they skip KV writes.
- **Sampling.** All ranks skip the language model head when there are no
  eligible rows. Otherwise they compute their vocabulary shards and gather
  logits on rank 0 for sampling. Call `exit()` to release workers and pipes.

### Recovering from a failed step

If scheduling, batch execution, metric updates or postprocessing fail inside
`step()`, the engine cancels unfinished requests, releases resources and
re-raises the original exception. This includes `BatchPreparationError` before
dispatch and errors while advancing the CPU simulation clock. The engine
discards the batch. Create a new `LLM` instance to continue.

If `generate()` stops between steps, for example because a progress update
fails, the engine may still be open with requests in its queues. In that case,
call `step()` until `is_finished()` returns true before submitting new work,
or call `exit()` to cancel the remaining requests.

## Validation

Run the [test suite](../../tests) from the repository root. NumPy and xxhash
cover scheduling and simulation. Install CPU PyTorch to include the runner tests
that use CPU tensors and mocked device calls.

```bash
python -m unittest discover -s tests -v
```

CPU tests cover scheduling, cache ownership, metric calculations, pipe messages
larger than 1 MiB and [experiment recovery](experiments.md). The table below is
a hardware checklist. Use a fixed token history when comparing logits, since
stochastic sampling can change later inputs.

Run `python -B -m tests.gpu plan` to list the [GPU test stages](../../tests/gpu/plan.py)
without accessing a device. The launcher selects one, two or four physical GPUs
from indices 0–3, subject to stage restrictions. The `prefix` stage runs on one
GPU. The `tp` stage compares a subset of cases at TP2 or TP4 against TP1.
TP8 and the long-history workloads below require separate experiments.

| Hardware check | What to verify |
|---|---|
| Single GPU, eager execution | Compare chunked and full prefill logits for 300 tokens with a 128-token budget, 1025 with 1024, and mixed prompts of lengths 1 and 300 with 256. |
| Prefix reuse | Compare logits for 513-token prompts sharing 512 tokens across the same step and separate steps against independent cold runs. Verify all block references are released. |
| TP 2 and 8 with long histories | Decode 512 sequences of length 1024 and 128 of length 4096. Check rank agreement, peak memory and IPC cost. |
| CUDA Graphs | Compare pure decode against eager execution, including padded batches. Check that prefill and mixed batches follow the eager path. |
| Worker lifecycle | Repeat startup and shutdown, including a controlled worker failure. Check that the port, pipes and process group are released. |
| Policy comparisons | Run repeated short and shared-prefix workloads. Check warmup isolation, device samples, throughput, tail latency, preemptions and cache hits. |
