# Run a benchmark

**English** · [简体中文](../zh-CN/benchmark.md) · [Project home](../../README.md)

Use the offline benchmark to time a complete batch. Use the serving benchmark
to see how requests queue when they arrive during generation. Both run inside
the Nano-vLLM-v1 process and exclude HTTP and network latency.
To run upstream Nano-vLLM and V1 on matching inputs, follow
the [single-GPU comparison guide](engine-comparison.md).

## Choose an entry point

Run commands from the repository root with Python 3.10–3.12. CPU simulation
requires NumPy and xxhash. Use `--help` on either script for the [CLI options](../../benchmarks/cli.py).

| Setting | [`bench.py`](../../bench.py) | [`serving_bench.py`](../../serving_bench.py) |
|---|---|---|
| Measured work | One `generate()` call, including text decoding on real models | Scheduled arrivals through completion of the last request |
| Default workload | 256 requests with independent uniform input and output lengths of 100–1024 tokens | 256 requests with 128 input and 128 output tokens each |
| Arrivals | Submit the entire batch together | Poisson arrivals at 8 requests/s by default |
| Warmup requests / seed | 1 / 0 | 50 / 100 |
| Token budget / maximum running sequences | 16384 / 512 | 40960 / 2048 |
| Requested context limit | 4096 | 40960 |

The table uses the default policy with chunking off. If you omit
`--max-num-batched-tokens`, the CLI starts at 16384 offline or 2048 online and
raises each point's budget to meet the [limits](scheduler.md#configuration-and-submission-checks).
With the default online context of 40960, enabling chunking brings the
default budget down to 2048.

**CPU simulation** runs the real scheduler and KV block manager with synthetic
outputs. Its virtual clock advances by 1 ms per step plus 0.01 ms per scheduled
token and skips ahead through idle gaps. Use it to check decisions and counts.
Only real inference can measure hardware throughput and latency.

Use a new path for each `--json-output` report. To replace an existing report,
pass `--overwrite` on the command line. The input configuration is always
protected, including paths that refer to the same file through links.
`--dry-run` ignores the configuration's `json_output`. To save a preview, pass
`--json-output` explicitly and choose a separate plan file.

## Replay a fixed workload

This burst submits 32 prompts together. Each prompt needs 513 input tokens,
so a budget of 128 requires [chunked prefill](scheduler.md). The first 512
tokens are identical across requests, allowing [prefix reuse](kv-cache.md)
once complete blocks become available.

```bash
python serving_bench.py --simulate --num-requests 32 --request-rate 0 \
    --random-input-len 513 --shared-prefix-len 512 --random-output-len 16 \
    --max-num-batched-tokens 128 --max-num-seqs 8 \
    --adaptive-batching --dynamic-chunked-prefill \
    --record-steps --json-output /tmp/nanovllm-prefix.json
```

The `--random-*-len` options fix the lengths. The runner randomizes the input
token IDs. A positive `--request-rate` specifies the mean Poisson arrival rate
in requests per second. Both `0` and `inf` select a burst. The serving clock
includes the initial wait, the time requests spend waiting during a step, and
the final drain. Only the serving entry point accepts arrival rates and step traces.

## Mix request lengths

Use **weighted pairs** to preserve the relationship between input and output
lengths. Each entry has the form `input_tokens:output_tokens:weight`.

```bash
python bench.py --simulate --num-requests 20 --seed 33 \
    --length-mix 32:8:60 257:16:30 513:32:10 \
    --chunked-prefill --max-num-batched-tokens 128 --max-num-seqs 16 \
    --json-output /tmp/nanovllm-offline.json
```

The report should contain 12 requests for `32:8`, 6 for `257:16` and 2 for
`513:32`. The [generator](../../benchmarks/workload.py) normalizes positive
weights, rounds each quota down and gives the remaining slots to the largest
fractional remainders. Ties follow declaration order. The seed then determines
the shuffle. Each pair must be unique. Use this mode on its own, without fixed
lengths, length lists or distribution flags.

Use **uniform ranges** to vary the two lengths independently. Both endpoints
are inclusive. You can configure just one side and keep the other side's default.

```bash
python serving_bench.py --simulate --num-requests 32 --warmup-requests 0 \
    --input-len-distribution uniform --min-input-len 64 --max-input-len 1024 \
    --output-len-distribution uniform --min-output-len 1 --max-output-len 32 \
    --chunked-prefill --max-num-batched-tokens 128 --max-num-seqs 16 --record-steps \
    --json-output /tmp/nanovllm-uniform.json
```

The runner groups uniform workloads under `uniform` and records actual lengths
per request. Each request has its own output target with `ignore_eos=True`.
Use `workload_index` to match a request across runs even if completion order
changes. The runner checks every input and output length before reporting.

### Check limits before a run

- Keep `--shared-prefix-len` within the shortest possible prompt.
- Fit input plus output within `--max-model-len`. The CLI checks each weighted
  pair separately and the sum of the two maxima for independent ranges.
- The step budget must cover `--max-num-seqs`. Without chunking, it must
  also cover `--max-model-len`, even for short prompts. The CLI checks the
  requested context limit, including during `--dry-run`. For a smaller budget,
  enable `--chunked-prefill` or `--dynamic-chunked-prefill`.
- Benchmarks require the full target output. Before request warmup, the runner
  checks each warmup and measured request against the engine's effective
  context limit and [KV capacity](scheduler.md#kv-capacity-per-request) `C`.
  A trial fails if `input + output - 1 > C`.
- Simulation also checks the largest configured request against
  `C = 256 * num_kvcache_blocks`. Use `--num-kvcache-blocks` (default 4096)
  to vary memory pressure in simulation.

## Replay the original benchmark inputs

`--legacy-workload` replays inputs from commit `357860a` of this repository
using today's scheduler. The default generator separates random streams, so
matching the seed alone does not reproduce those inputs. To replay the old
prompt IDs, output targets and arrival times with the original defaults, run

```bash
python bench.py --simulate --legacy-workload
python serving_bench.py --simulate --legacy-workload
```

Offline replay uses uniform lengths and seed 0 by default. Online replay uses
fixed lengths and seed 100. It skips the random draws for the original 50
warmup prompts even with `--warmup-requests 0`. Online seeds must fit in
32 bits across all repetitions. Omit `--length-mix` and shared prefixes.
Replay retains today's warmup isolation and timing rules. Check those rules
and the hardware before comparing historical throughput.

## Warmup and measurement

1. **Model initialization.** On GPUs the [model runner](../../nanovllm/engine/model_runner.py)
   profiles peak memory with synthetic inputs before allocating the KV cache.
   CPU simulation skips this stage.
2. **Request warmup.** The [benchmark runner](../../benchmarks/runner.py)
   sends a separate burst through the scheduler, cache and sampling paths.
   Its random stream is independent and its requests have no forced shared prefix.
   `--warmup-requests 0` skips only this stage.
3. **Measurement.** Every trial starts with fresh logical KV mappings, policy
   state and counters. The runner reseeds sampling or resets the virtual clock.
   Weights and compiled kernels can stay resident. The JSON `warmup` section
   records the excluded request count and elapsed time.

For actual inference, use the [GPU setup](architecture.md) and replace `--simulate`
with `--model /path/to/Qwen3-14B`. Omit the simulation-only KV block count.
See [metrics](metrics.md) for latency, goodput and device sampling, or
[experiments](experiments.md) for a GPU plan preview and paired comparisons.
