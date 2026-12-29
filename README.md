<h1 align="center">
  <img src="assets/logo.png" alt="Nano-vLLM-v1" width="510">
</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

Nano-vLLM-v1 is a lightweight engine for learning how LLM inference works.

It builds on [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)'s automatic
prefix caching and chunked prefill, adding [vLLM V1-style](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
mixed prefill and decode, four scheduling policies and request-level metrics.
Its [offline and online benchmarks](#benchmarks) support CPU simulation and real
GPU inference with fixed, uniformly sampled or mixed request lengths.

## Key features

- **Inference** — paged KV cache, automatic prefix caching, FlashAttention,
  tensor parallelism, selected `torch.compile` kernels and CUDA Graphs for eligible decode batches.
- **Scheduling** — continuous batching, chunked prefill and preemption with
  recomputation. Enable adaptive batching and dynamic chunked prefill independently.
- **Experiments** — mix request lengths, sweep parameters and resume interrupted
  runs. Inspect latency percentiles, cache hit rates and throughput under latency targets.

Use `--ablation scheduling` to compare four policies on identical workloads.
All four enable chunked prefill.

| Policy | Admission limit | Prefill budget |
|---|---|---|
| `static` Static baseline | Fixed | Full budget left after decode |
| `adaptive` Adaptive batching | Adjusts to cache pressure and queue demand | Full budget left after decode |
| `dynamic` Dynamic chunked prefill | Fixed | Scales with decode demand |
| `both` Both policies enabled | Adjusts to cache pressure and queue demand | Scales with decode demand |

## How Nano-vLLM-v1 differs from Nano-vLLM

Both engines support chunked prefill and prefix caching. This comparison uses
[Nano-vLLM at `bb823b3`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8).

| Area | Nano-vLLM | Nano-vLLM-v1 |
|---|---|---|
| Scheduling | Prefill takes priority. Each step runs [prefill or decode](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L73). | [Decode runs first](docs/en/scheduler.md). Prefill can use the remaining budget in the same step. |
| Load control | Fixed sequence and token limits | Optional adaptive admission and dynamic prefill budgets within those limits |
| Prefix caching | [Reuses matching KV blocks](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L92) | [Shares full prefix blocks within a batch](docs/en/kv-cache.md), falls back to older copies after eviction, and tracks same-step and earlier-step reuse separately |
| Tensor-parallel worker messages | [Fixed 1 MiB shared buffer](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L41-L48) | [Per-worker pipes](nanovllm/engine/ipc.py) carry the current token slice and block table |
| Benchmarking | [Offline throughput test](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/bench.py) | Offline and serving workloads, CPU simulation and [paired policy comparisons](docs/en/experiments.md) |

Suppose one request is decoding when a 300-token prompt arrives with no cached
prefix. Given a 256-token budget, Nano-vLLM prefills 256 tokens and defers decode.
With static chunking enabled, Nano-vLLM-v1 decodes one token and prefills 255 in the same step.

## Single-GPU performance

We replayed identical requests on **Nano-vLLM** (blue, `bb823b3`) and **Nano-vLLM-v1**
(orange, `665cfc7`) using Qwen3-14B in BF16 on one NVIDIA A100 80GB PCIe.
Both engines ran in eager mode with CUDA Graphs disabled.

Nano-vLLM-v1 used the **`static` scheduling policy** throughout. Each step scheduled
decode first, then used the remaining token budget for chunked prefill. Adaptive
batching and dynamic chunked prefill were disabled.

Each bar shows the median of four runs. The online tests replay arrivals in process,
excluding HTTP overhead.

### Offline throughput

The left group covers 256 requests with uniformly sampled input and output lengths.
The right group mixes 64 short, medium and long prompts. Throughput is measured
in output tokens per second. Higher is better.

<p align="center">
  <img src="assets/engine-comparison/offline-throughput-en.png" width="720" alt="Offline throughput for uniform and mixed request lengths">
</p>

### Poisson arrivals with 1,024 requests

At the same arrival rate, Nano-vLLM-v1 had lower **end-to-end latency**,
**time per output token (TPOT)** and **inter-token latency (ITL)** than Nano-vLLM.
Time to first token (TTFT) was higher. These results held for all four statistics
shown from left to right (mean, P50, P95 and P99). All latencies are in milliseconds.
Lower is better.

<table>
  <tr><th width="50%">End-to-end latency</th><th width="50%">Time per output token</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s3-e2e-en.png" alt="End-to-end latency under Poisson arrivals"></td>
    <td><img src="assets/engine-comparison/s3-tpot-en.png" alt="Time per output token under Poisson arrivals"></td>
  </tr>
  <tr><th width="50%">Time to first token</th><th width="50%">Inter-token latency</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s3-ttft-en.png" alt="Time to first token under Poisson arrivals"></td>
    <td><img src="assets/engine-comparison/s3-itl-en.png" alt="Inter-token latency under Poisson arrivals"></td>
  </tr>
</table>

### A burst of long prompts during decode

Eight long prompts arrived 500 ms after the first 16 requests. The charts cover
only those 16 requests. They emitted tokens in lockstep, so the four statistics
coincide. The longest pause is the largest gap between consecutive tokens in each request.

<table>
  <tr><th width="50%">End-to-end latency</th><th width="50%">Time per output token</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s2-e2e-en.png" alt="End-to-end latency of the first 16 requests"></td>
    <td><img src="assets/engine-comparison/s2-tpot-en.png" alt="Time per output token of the first 16 requests"></td>
  </tr>
  <tr><th width="50%">Time to first token</th><th width="50%">Longest pause</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s2-ttft-en.png" alt="Time to first token of the first 16 requests"></td>
    <td><img src="assets/engine-comparison/s2-max-itl-en.png" alt="Longest pause per first-wave request"></td>
  </tr>
</table>

### Reproduce the comparison

Follow the [setup guide](docs/en/engine-comparison.md). Set `NANO_VLLM_REPO` to the
upstream checkout, `QWEN3_MODEL` to the local checkpoint and `GPU_INDEX` to an idle GPU.
From the V1 repository root, run both suites in the same Python environment.

```bash
out="benchmarks/results/nano-vllm-vs-v1/$(date +%Y%m%d-%H%M%S)"
for suite in standard s3; do
    python -B -m benchmarks.engine_compare run --suite "$suite" \
        --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL" \
        --gpu "$GPU_INDEX" --output-dir "$out/$suite" || break
done
```

The offline and burst charts are in `$out/standard/report/`. The 1,024-request charts
are in `$out/s3/report/`. See [how to export the SVG charts as PNGs](docs/en/engine-comparison.md#export-the-readme-charts).

## Architecture

```mermaid
flowchart LR
    A["Python API or benchmark"] --> E["LLM engine"]
    E --> S["Scheduler"]
    S <--> K["KV block manager"]
    S -->|Batch| R["Model runner"]
    R -->|Sampled tokens| E
    E -.-> M["Metrics"]
```

## Quick start

Use **Python 3.10–3.12** from the repository root. To try the scheduler
without a GPU or model weights, skip to [Benchmarks](#benchmarks).

### Generate text on GPU

In a CUDA environment with NCCL and a compatible PyTorch build, run
`python -m pip install -e .`. Replace the path below with a local dense
Qwen3 checkpoint containing the model config, tokenizer and safetensors weights.

```python
from nanovllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM("/path/to/Qwen3-14B", enforce_eager=True, chunked_prefill=True)
    try:
        params = SamplingParams(temperature=0.6, max_tokens=128)
        outputs = llm.generate(["Explain prefix caching."], params)
        print(outputs[0]["text"])
    finally:
        llm.exit()
```

The step budget `max_num_batched_tokens` must cover `max_num_seqs` and, with
chunking off, the effective `max_model_len`. If omitted, the engine
[sets it automatically](docs/en/scheduler.md#configuration-and-submission-checks).
Each prompt must be shorter than the context limit and fit in the KV cache.
The engine validates the entire batch before enqueueing any requests.

Each result includes `text`, `token_ids` and `finish_reason`. The engine
allocates space for output as needed.
If [KV capacity](docs/en/scheduler.md#kv-capacity-per-request) cuts generation
short, `finish_reason` is `kv_capacity` and the result keeps the last sampled token.
See [example.py](example.py) for chat templates.

If a [scheduling step fails](docs/en/architecture.md#recovering-from-a-failed-step),
the engine cancels unfinished requests and closes. Create a new `LLM` instance to continue.

## Benchmarks

All four examples use the same 20 measured requests. Each `--length-mix` entry specifies
`input_tokens:output_tokens:weight`, giving 12 short, 6 medium and 2 long requests.

- **CPU simulation** uses a virtual clock to check scheduling. Install dependencies with `python -m pip install numpy xxhash`.
- **GPU inference** uses the [GPU setup](#generate-text-on-gpu) above. Replace `/path/to/Qwen3-14B` with your checkpoint directory. The examples use one GPU and exclude 10 warmup requests from the results.

### Offline benchmark

[`bench.py`](bench.py) submits the entire batch to `LLM.generate()` and reports
batch completion time and token throughput.

**CPU simulation**

```bash
python bench.py --simulate --num-requests 20 --seed 33 --warmup-requests 0 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill
```

**GPU inference**

```bash
python bench.py --model /path/to/Qwen3-14B --tensor-parallel-size 1 --enforce-eager \
    --num-requests 20 --seed 33 --warmup-requests 10 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill
```

### Online benchmark

[`serving_bench.py`](serving_bench.py) replays arrivals in process and measures
queueing, time to first token and inter-token latency. Use `--request-rate 8`
for an average of eight requests per second or `0` for a burst.

**CPU simulation**

```bash
python serving_bench.py --simulate --num-requests 20 --seed 33 --warmup-requests 0 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill \
    --request-rate 8 --record-steps --json-output /tmp/nanovllm-serving.json
```

**GPU inference**

```bash
python serving_bench.py --model /path/to/Qwen3-14B --tensor-parallel-size 1 --enforce-eager \
    --num-requests 20 --seed 33 --warmup-requests 10 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill \
    --request-rate 8 --record-steps --json-output /tmp/nanovllm-serving-gpu.json
```

Choose a fresh JSON output path for each run. Use `--overwrite` to replace an existing report.
For Qwen3-14B on eight GPUs, set `--tensor-parallel-size 8` in either GPU command.
See the [experiment guide](docs/en/experiments.md) for sweeps and policy comparisons.

## Documentation

If you're learning how LLM inference engines work, follow a request from the
queue to token generation. The guides walk through the code for scheduling and
KV cache reuse, then show how to measure their effects on throughput and latency.

| Guide | What you'll learn |
|---|---|
| [Architecture](docs/en/architecture.md) | Follow a request through the engine and configure GPU workers. |
| [Scheduler](docs/en/scheduler.md) | Tune admission, token budgets and preemption. |
| [KV cache](docs/en/kv-cache.md) | Trace block reuse and reproduce a prefix cache hit. |
| [Benchmarks](docs/en/benchmark.md) | Run offline batches or replay arrivals in process. |
| [Single-GPU comparison](docs/en/engine-comparison.md) | Reproduce the Nano-vLLM comparison, verify paired runs and export charts. |
| [Metrics](docs/en/metrics.md) | Interpret latency, throughput, goodput and cache statistics. |
| [Experiments](docs/en/experiments.md) | Compare policies, sweep settings and resume a run. |
| [CPU tests](docs/en/testing.md) | Replay scheduling decisions and reproduce a failing test case. |

## Acknowledgements and license

Based on [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) by Xingkai Yu,
with scheduling ideas from [vLLM](https://github.com/vllm-project/vllm).
Released under the [MIT License](LICENSE).
