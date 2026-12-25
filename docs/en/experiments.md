# Compare scheduling policies and sweep parameters

**English** · [简体中文](../zh-CN/experiments.md) · [Project home](../../README.md)

Choose a [workload](benchmark.md), then vary its settings and compare scheduling
policies within Nano-vLLM-v1. Run the examples from the repository root.
To benchmark upstream Nano-vLLM and this engine together, use the
[single-GPU comparison guide](engine-comparison.md).

## Run the 32-trial CPU example

The [CPU config](../../benchmarks/configs/mixed-scheduling.json) uses three
warmup requests and 40 measured requests per trial. The input → output token
mix includes 24 requests at 32 → 8, 12 at 257 → 16 and 4 at 513 → 32.

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json --dry-run
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu
```

The first command prints the plan without generating prompts, loading an engine
or probing devices. It ignores the configuration's `json_output`. Add
`--json-output /tmp/nano-plan.json` on the CLI to save a separate plan.
The second command runs the trials. Choose a fresh output directory.

Two arrival patterns (burst and 1000 requests/s) × two token budgets (128 and 256)
× four policies × two seeds (33 and 34) give **32 trials**. A complete run yields
16 aggregate rows and 24 policy-to-baseline pairs. Simulated timing only checks
experiment behavior. Measure performance separately on real hardware.

## Isolate each scheduling change

`--ablation scheduling` enables chunked prefill throughout. Leave both policy
switches and their `--no-` forms unset. The runner controls them automatically.

| Policy | Adaptive admission | Dynamic prefill budget |
|---|---|---|
| `static` | Off | Off |
| `adaptive` | On | Off |
| `dynamic` | Off | On |
| `both` | On | On |

For each parameter point, repetition 1 uses the base seed. Each subsequent
repetition increments it by one and rotates the policy order. By default the generator
uses independent random streams for lengths, prompt tokens, arrivals and warmup.
Changing only the arrival rate preserves the prompt contents and lengths.

Within each repetition the policies receive identical requests. A SHA-256
`workload_fingerprint` covers the ordered token IDs, target lengths and arrival
times. Compare records by `workload_index` because engine request IDs can change.
See the [scheduler guide](scheduler.md) for the two control rules.

## Build a sweep

For either entry point, the [planner](../../benchmarks/sweep.py) deduplicates
each axis, combines all values and expands repetitions and policies.
This example runs 2 × 2 × 2 × 2 = **16 trials** with one policy.

```bash
python serving_bench.py --simulate --num-requests 16 --warmup-requests 2 \
    --request-rate-list 0 8 --max-num-batched-tokens-list 128 256 \
    --max-num-seqs-list 4 8 --repeat 2 --chunked-prefill \
    --output-dir benchmarks/results/sweep-cpu
```

| Axis | Constraint |
|---|---|
| `--request-rate-list` | Serving only. `0` and `inf` count as one burst setting. |
| `--max-num-batched-tokens-list`, `--max-num-seqs-list` | Each token budget must cover the sequence limit and, without chunking, the context limit. Any invalid combination stops the entire plan before execution. |
| `--input-len-list`, `--output-len-list` | Fixed lengths. The longer aliases are `--random-input-len-list` and `--random-output-len-list`. |
| `--num-kvcache-blocks-list` | Simulation only. Each block holds 256 tokens. |
| `--tensor-parallel-size-list`, `--gpu-memory-utilization-list` | For GPU runs, use supported TP sizes in 1–8 and memory fractions in (0, 1]. |

The CLI validates all combinations before executing any trial. Use a flat JSON
or YAML object with hyphenated keys or underscores, arrays for lists and native
booleans. Quote weighted length strings in YAML and install PyYAML to read it.
CLI options override file values, which override defaults. A scalar on the CLI
can replace a list in the file for the same axis, and vice versa. Choose one
form per axis within a single source. Pass `--dry-run`, `--resume` and
`--overwrite` on the CLI only. `--overwrite` applies to a single JSON output.
It never authorizes replacing a matrix directory or input configuration.

### Preview a GPU sweep

The CPU config includes simulation-only settings. This separate preview lists
four tensor-parallel sizes without checking device availability.

```bash
python serving_bench.py --model /path/to/Qwen3-14B --dry-run \
    --tensor-parallel-size-list 1 2 4 8 --enforce-eager \
    --request-rate 10 --num-requests 256 --chunked-prefill \
    --random-input-len 128 --random-output-len 100
```

Set the checkpoint path and select compatible TP sizes before removing
`--dry-run`. Trials run serially. The runner groups trials by model, TP,
GPU memory fraction, graph mode, context limit, batch limits and KV capacity.
Each real group runs in a separate process and can reuse one engine across
policy changes. Each trial starts with fresh logical cache and scheduler state.

## Read the results

Matrices default to a timestamped folder under `benchmarks/results/`.
`--output-dir` selects matrix output even for one point. Use `--json-output` for a standalone report.

| File | Contents |
|---|---|
| `plan.json` | Effective configuration, trial ID, parameter point, repetition, seed and policy |
| `runs/<run_id>.json` | Request details, system metrics, optional traces and samples, or failure reason |
| `runs.csv` | Status, effective resource limits and key measurements for each attempted trial |
| `profiles.csv` | Counts, latency P95 and throughput per length profile over the full trial window |
| `summary.csv`, `summary.json` | Valid counts, medians, sample standard deviations and paired changes per point and policy |

Check `paired_runs`, `missing_baselines`, `fingerprint_mismatches` and
`resource_mismatches` first. The [comparison code](../../benchmarks/comparison.py)
pairs successful trials with matching point, repetition, seed, workload fingerprint
and runtime conditions. It computes `100 × (policy − static) / static`
for each pair, then takes the median. A negative `ttft_p95_ms_delta_pct_median`
means lower P95 time to first token. A positive `output_tokens_per_s_delta_pct_median`
means higher output throughput. A P95 median summarizes per-trial P95 values.
Missing or zero baselines and undefined [metrics](metrics.md) contribute no
percentage. Empty statistics appear as JSON `null` or blank CSV fields.

The `static` policy is the V1 baseline. Without `--ablation scheduling`, matrix
trials use the label `single` and have no baseline pairs. The matrix includes
`itl_p95_ms_median` but does not compute a paired ITL percentage.
The separate [two-engine report](../../benchmarks/engine_compare/report.py) uses upstream Nano-vLLM
as the baseline. A **positive** latency `reduction_pct` there means lower
latency for V1. Offline `speedup` is V1 throughput divided by upstream throughput.

After a restart, available GPU memory can change even with an identical plan.
Compare `kv_blocks_total`, `effective_max_model_len` and `environment_id` in
`runs.csv`. A mismatch excludes the pair. If repeats of one policy at one
point span multiple conditions, `mixed_resources` is true and the runner keeps
the individual measurements but leaves group statistics and deltas empty.

Simulation uses the fixed ID `simulation`. For inference the ID hashes the host
name, model path, PyTorch version and device selection environment variables.
It does not verify physical GPU identity or file contents.

## Resume an interrupted matrix

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu --resume
```

Plan version 3 requires runtime resource checks. Version 1 predates same-step
prefix reuse and version 2 lacks these checks. Start a new directory for either
older format, and whenever hardware, code or weights change.
With a matching plan, the runner checks the report digest and regenerated
workload fingerprint, reruns missing, damaged or failed trials and rebuilds
the tables. Keep input configurations separate from generated files.
Failures stop the matrix unless `--continue-on-error` starts a fresh engine
for remaining trials. The CLI exits with a nonzero status for failed trials,
fingerprint or resource mismatches, and mixed runtime conditions.
