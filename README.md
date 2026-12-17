# Nano-vLLM-v1

A lightweight [vLLM](https://github.com/vllm-project/vllm) implementation built from scratch. While built upon the foundation of [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm), this project significantly re-engineers the core architecture to **reproduce the [vLLM v1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)** and introduces **Chunked Prefill**.

## Key Features

* 🚀 **Fast inference** - Comparable online inference speeds and offline throughput performance to vLLM v1.
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Paged Attention, Prefix Caching, Chunked Prefill, Tensor Parallelism, Torch Compilation, and full reproduction of the vLLM v1 scheduling strategy, etc.

## Quick Start

### CPU-only scheduler tests and benchmarks

The CPU simulator uses the real scheduler and KV block manager with a virtual
clock and synthetic token IDs. Its timings do not measure model performance.
See [design, metrics and GPU validation checklist](docs/scheduling-and-benchmark.md).

The [experiment guide](docs/benchmark-experiments.md) covers mixed lengths,
four-way scheduling ablations, parameter sweeps, warmup isolation and resuming
partial runs. Both benchmark entry points accept the same experiment settings,
except that arrival rates and per-step tracing apply only to serving.

```bash
python -m unittest discover -s tests -v
python serving_bench.py --simulate --num-requests 32 --request-rate 0 \
    --random-input-len 513 --shared-prefix-len 512 --random-output-len 16 \
    --max-num-batched-tokens 128 --max-num-seqs 8 \
    --adaptive-batching --dynamic-chunked-prefill \
    --record-steps --json-output /tmp/nanovllm-sim.json
python bench.py --simulate --num-requests 8 --json-output /tmp/nanovllm-offline.json
```

Preview and run the [32-trial CPU example](benchmarks/configs/mixed-scheduling.json).
It uses 40 requests per trial with three input/output length pairs, two arrival
rates, two token budgets, four scheduling policies and two seeds.

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json --dry-run
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu
```

Append `--resume` with the same settings to reuse completed trials. Inspect
`summary.csv` for paired comparisons, `profiles.csv` for length-specific
latencies and `runs/` for full reports. Use `--warmup-requests 0` to skip
request warmup. On real hardware, model initialization still profiles memory
before allocating KV blocks. Every measured trial starts with a cold logical
prefix cache and fresh scheduler statistics.

Use `adaptive_batching=True` for KV-aware request admission and
`dynamic_chunked_prefill=True` for decode-aware prefill budgeting. Both default
to off. Dynamic prefill enables chunking automatically. Call `llm.get_metrics()`
for system counters and cache hit rates. Set `enable_metrics=True` to collect
per-request timings and consume them with `llm.drain_request_metrics()`.

### Model inference

See `example.py` (offline) and `serving_bench.py` (online) for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:

offline usage example:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1, chunked_prefill=True)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

online benchmarking:
```
python serving_bench.py \
--model /path/to/Qwen3-14B/ \
--request-rate 10 \
--num-requests 1024 \
--tensor-parallel-size 1 \
--max-num-batched-tokens 1024 \
--max-num-seqs 1024 \
--random-input-len 128 \
--random-output-len 100 \
--chunked-prefill \
--enforce-eager
```
