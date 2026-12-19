# Compare Nano-vLLM and Nano-vLLM-v1 on one GPU

**English** · [简体中文](../zh-CN/engine-comparison.md) · [Project home](../../README.md)

The [comparison tool](../../benchmarks/engine_compare/) runs the two engines in turn on one GPU
to compare offline throughput and in-process latency. Each pair shares a Python environment,
model weights, input token IDs, target output lengths and scheduled arrival times.
Scheduling, attention implementations and Python overhead can all affect performance.

## Prepare the environment

Use a trusted local [Nano-vLLM checkout](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8)
for A and this repository for B. Both Python packages are named `nanovllm`.
Keep the source trees separate and run the commands from the V1 root. The tool starts
each engine in a separate process and verifies where its modules were loaded from.
The [README charts](../../README.md#single-gpu-performance) use engine revisions
`bb823b3` (A) and `665cfc7` (B). These revisions identify the engine code.
Run the comparison tool from the checkout that contains `benchmarks/engine_compare/`.

An example setup uses an A100 80GB PCIe, Python 3.10.4, PyTorch 2.7.1+cu126, CUDA 12.6,
Triton 3.3.1, FlashAttention 2.8.1, NCCL 2.26.2, NumPy 2.2.6, safetensors 0.5.3
and xxhash 3.5.0. Both engines need the same Transformers version with BF16 in both
`dtype` and `torch_dtype`. To reuse an existing GPU stack, set `VIRTUAL_ENV_DIR`
to a new directory and run

```bash
python -m venv --system-site-packages "$VIRTUAL_ENV_DIR"
source "$VIRTUAL_ENV_DIR"/bin/activate
python -m pip install transformers==4.57.1 tokenizers==0.22.1
python -m pip check
```

Set `NANO_VLLM_REPO` to the original checkout and `QWEN3_MODEL` to a local Qwen3-14B BF16
checkpoint. Set `GPU_INDEX` to one available physical GPU (0–3). The tool respects device
masks and requires an idle GPU with ECC, recovery and row-remapping status available via
`nvidia-smi`. TCP port 2333 must be free.

## Preview and run

The default `standard` suite includes D1, D2, S1 and S2. Each suite calibrates independently
and writes to its own subdirectory. Choose a new parent path for each experiment.
Use `plan` to check both configurations on CPU and preview the workloads at the default
rate of 8 requests/s. Omit `--model` to check only the source trees and inputs.

```bash
out="benchmarks/results/nano-vllm-vs-v1/$(date +%Y%m%d-%H%M%S)"
suite=standard
run_dir="$out/$suite"

python -B -m benchmarks.engine_compare plan --suite "$suite" \
    --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL"
```

After checking the preview and GPU availability, start the measurement in the same shell.
The tool calibrates the arrival rate on the selected GPU.

```bash
python -B -m benchmarks.engine_compare run --suite "$suite" \
    --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL" \
    --gpu "$GPU_INDEX" --output-dir "$run_dir"
```

Add `--pilot-only` to `run` to stop after calibration.
To continue, keep the same `$run_dir` and suite and replace `--pilot-only` with `--resume`.
Completed pairs require a matching manifest and file digests. An interrupted pair
restarts on both engines and the earlier attempt remains available for inspection.
To add S3, keep `$out`, set `suite=s3`, recompute `run_dir` and repeat both commands.

## Workloads and calibration

Lengths are input → output tokens. The tool uses synthetic token IDs and shuffles
mixed-length requests. Each case sets the sequence limit to the request count.
This avoids a lower limit affecting the two engines differently through per-step
selection or active request counts. KV capacity can still constrain concurrency.

| Case | Arrival pattern | Requests |
|---|---|---|
| D1 | Offline batch | 256, input and output lengths drawn uniformly from 100 to 1,024 in upstream order with seed 0 |
| D2 | Offline batch | 32 × 128→64, 20 × 512→128, 12 × 3,072→32 |
| S1 | In-process Poisson arrivals | Double the D2 counts, 128 total |
| S2 | In-process burst during decode | 16 × 128→128 scheduled at 0 ms, 8 × 3,072→32 scheduled at 500 ms |
| S3 | In-process Poisson arrivals | 16 times the D2 counts, 1,024 total |

For calibration, the tool generates the same length mix with seed 90 and submits
all requests to each engine at once. Burst throughput is the request count divided
by elapsed seconds. S1 uses 128 calibration requests and sets the common arrival rate
to 80% of the lower throughput. S3 uses 1,024 calibration requests and 90% of the
lower throughput. Each rate stays fixed over four rounds and describes one shared
load point. It does not estimate saturation. The charts exclude calibration and the
S2 overlap check.

## Measurement protocol

- Run on one GPU at TP1 in eager mode with CUDA Graphs disabled and native `torch.compile`
  enabled. The context limit is 4,096 tokens, the step budget is 2,048 tokens, each KV
  block holds 256 tokens and the GPU memory fraction is 0.80. Both schedulers use
  the smaller physical KV capacity found during calibration. V1 uses static chunked
  prefill with adaptive batching, dynamic chunking and built-in request records disabled.
- Each process warms up with 2 × 128→8, 1 × 128→2, 1 × 3,072→3 and 16 × 128→4.
  The tool resets the scheduler, logical KV cache and sampling seed before each case.
  Sampling uses temperature 0.6 and ignores EOS. Token contents may differ. The tool
  checks actual output lengths, token ranges and KV release.
- The engine order over four rounds is AB, BA, AB, BA. Each engine runs D2, S2, S1
  and D1 in that order per round, or only S3 in the separate suite. The seeds are
  100–103, with D1 fixed at 0. S2 adds 10,000 to the second wave's input seed.
- Offline throughput divides the actual output token count by wall time around
  `generate`, including detokenization. Online replay uses `add_request` and `step`
  in process, admitting requests between steps. The tool timestamps newly emitted
  tokens after scheduler postprocessing. Online timings exclude HTTP and detokenization.

## Charts and statistics

The report uses grouped vertical bar charts with both engines side by side.
The default suite produces 10 charts. One shows D1 and D2 output throughput in tokens/s,
four show S1 latencies and five show S2 latencies. S3 produces four separate latency charts.

Both `run` and `report` default to Chinese labels (`--chart-language zh-CN`).
Use `--chart-language en` for English labels and filenames ending in `-en.svg`.
The language affects only the charts. Keep the same language when resuming a run.

Each latency chart shows **Mean, P50, P95 and P99** on the horizontal axis and milliseconds
on the vertical axis. For each engine, the tool computes these four statistics separately
within each round, then takes the median of each statistic across the four rounds.
Each offline throughput bar also shows one engine's median across the four rounds.

| Latency chart | Samples within a round |
|---|---|
| Time to first token (TTFT) | Scheduled arrival to first output token per request, including the wait for admission |
| Time per output token (TPOT) | Time between the first and last output tokens divided by (output token count − 1) per request |
| End-to-end latency (E2E) | Scheduled arrival to last output token per request |
| Inter-token latency (ITL) | All gaps between consecutive output tokens across the selected requests, one sample per gap |
| Longest pause (S2 only) | The maximum of all inter-token gaps in each selected request, one sample per request |

S1 and S3 include all requests. **All five S2 charts cover only the 16 first-wave requests.**
The eight long prompts in the second wave add load during decode. The longest-pause chart
summarizes the distribution of those 16 per-request maxima.

The [report generator](../../benchmarks/engine_compare/report.py) records individual trials
in `trials.csv` and matches A and B within each round in `pairs.csv`. In `summary.json`,
P25, median and P75 are computed separately for each engine and for the paired changes.
Throughput speedup is `B/A`. Latency reduction is `100 × (A−B)/A`, positive when V1 is faster.
Dividing the displayed bars can give a different result from the median paired speedup.
S3 also reports `stalled_requests_pct`, the percentage of requests with at least one gap
**over 500 ms**. Each such request counts once. Its reduction is A−B in percentage points.

## Verify and regenerate charts

The experiment directory contains the manifest, shared workloads, process logs,
per-request records and checksums. The `report/` subdirectory holds individual trials,
paired statistics, summaries and SVG charts. These outputs stay local. Each README uses
nine PNGs in [assets/engine-comparison](../../assets/engine-comparison/). The English
files have the same names as their Chinese counterparts with an added `-en` suffix.
Set `run_dir` to the suite directory containing `manifest.json` and `SHA256SUMS` to verify it on CPU.
The `report` command reads the suite from the manifest. Use a new `--output-dir`
each time you generate a report.

```bash
(cd "$run_dir" && sha256sum -c SHA256SUMS) &&
python -B -m benchmarks.engine_compare report --input-dir "$run_dir" --chart-language en \
    --output-dir "${run_dir}-review-$(date +%Y%m%d-%H%M%S)"
```

## Export the README charts

After running the [README commands](../../README.md#reproduce-the-comparison), use their
`$out` directory containing both `standard/` and `s3/`. The Bash commands below regenerate
English charts on CPU from the same measurements and export the nine selected PNGs.
They require `gdk-pixbuf-thumbnailer` with SVG support and a font such as Arial.
The original reports and their checksums remain unchanged.

```bash
(
    set -eu
    charts=$(mktemp -d "$out/english-XXXXXXXX")
    for suite in standard s3; do
        (cd "$out/$suite" && sha256sum -c SHA256SUMS)
        python -B -m benchmarks.engine_compare report --chart-language en \
            --input-dir "$out/$suite" --output-dir "$charts/$suite"
    done
    mkdir "$charts/png"
    for svg in "$charts"/standard/{offline-throughput,s2-e2e,s2-tpot,s2-ttft,s2-max-itl}-en.svg \
               "$charts"/s3/s3-{e2e,tpot,ttft,itl}-en.svg; do
        name=$(basename "$svg" .svg)
        gdk-pixbuf-thumbnailer -s 1200 "$svg" "$charts/png/$name.png"
    done
    echo "$charts/png"
)
```
