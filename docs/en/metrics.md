# Inference metrics

**English** · [简体中文](../zh-CN/metrics.md) · [Project home](../../README.md)

Start with `requests` in a [benchmark report](benchmark.md) to inspect individual
requests. Use `summary` for the whole trial, `profiles` for each length group and
`system` for scheduler and cache counters. The engine records events on rank 0.

## Read a request on CPU

Run this example from the repository root with NumPy and xxhash installed.
It exercises the scheduler with a virtual clock and synthetic tokens.

```python
from benchmarks.runner import SimulationClock
from nanovllm import LLM, SamplingParams

clock = SimulationClock()
llm = LLM.simulated(
    clock=clock, advance=clock.advance, enable_metrics=True,
    chunked_prefill=True, max_num_batched_tokens=128, max_num_seqs=1,
)
try:
    request_id = llm.add_request([7] * 300, SamplingParams(max_tokens=3))
    while not llm.is_finished():
        llm.step()
    row, = llm.drain_request_metrics()
    assert row["request_id"] == request_id
    assert row["finish_reason"] == "max_tokens"
    print(round(row["ttft_ms"], 2), round(row["tpot_ms"], 2))
    print(llm.get_metrics()["completed_requests"])
finally:
    llm.exit()
```

The first line prints `6.0 1.01`. The simulator charges 1 ms per step plus
0.01 ms per scheduled token. Prefill takes three steps of 128, 128 and 44 tokens.
The third step produces the first output. Two decode steps follow, each taking
1.01 ms. The second line prints `1` because draining records preserves counters.
These numbers verify the accounting. Hardware performance requires real inference.

## Request timing

Let `A` be arrival, `S` the start of the first step that schedules the request,
`t₁ … tₙ` its output timestamps, and `N` the number of output tokens. Times below
use milliseconds. Each output receives its timestamp after step postprocessing.

| Field | Formula | Meaning |
|---|---|---|
| `queue_ms` | S − A | Wait until first scheduled |
| `prefill_ms` | t₁ − S | Time through all initial chunks, up to the first output |
| `ttft_ms` | t₁ − A | Time to first token, including queueing |
| `itl_ms` | [t₂ − t₁, …, tₙ − tₙ₋₁] | Inter-token latency for each consecutive pair |
| `decode_ms` | tₙ − t₁ | Time between the first and last output |
| `tpot_ms` | decode_ms / (N − 1) | Mean time per output token after the first |
| `latency_ms` | tₙ − A | End-to-end request latency, equal to TTFT plus decode time |

For a single output, `itl_ms` is empty, `decode_ms` is zero and `tpot_ms` is
`null`. Preemption preserves the first scheduling and token timestamps. These
durations include pauses between steps. Use a device profiler for kernel timings.

The serving benchmark uses the planned arrival, so `queue_ms` includes delays
while an earlier step finishes. Its window includes arrival gaps and the time
to drain the queue. The offline benchmark times the whole `generate()` call,
including final text decoding, while request latency ends at the last token.
Both run in process and exclude model initialization and request warmup.

The [single-GPU comparison](engine-comparison.md) records online token times
for both engines through a shared [recorder](../../benchmarks/engine_compare/worker.py).
It measures `submission_lag_ms` from the scheduled arrival until `add_request()`
returns. A queued request can still wait for its first scheduled step. TTFT
and end-to-end latency include both waits.

## System counters and cache reuse

`llm.get_metrics()` returns a snapshot. The denominator for throughput is
`elapsed_s` since initialization or reset, including idle time.

| Fields | How to read them |
|---|---|
| `accepted_requests`, `completed_requests`, `cancelled_requests` | Requests enqueued, completed, or still pending at shutdown. Failed batch validation leaves all three counts unchanged. |
| `kv_capacity_requests`, `kv_capacity_rate` | Completed requests with `finish_reason="kv_capacity"` and their share of `completed_requests`. The rate is zero before the first completion. |
| `requests_per_s`, `output_tokens_per_s`, `total_tokens_per_s` | Divide completed requests, generated tokens, or original input plus generated tokens by elapsed seconds. Inputs count on completion, outputs as generated. |
| `scheduled_prefill_tokens`, `scheduled_decode_tokens` | Actual work scheduled. Cache reuse saves work and recomputation adds work. |
| `waiting`, `running`, `peak_waiting`, `peak_running` | Current and peak queue sizes. `preemptions` counts interruptions, including repeats. |
| `steps`, `mean_batch_size`, `max_batch_size` | Scheduling steps and the number of sequences selected per step |
| `kv_usage`, `peak_kv_usage` | Fraction of physical KV blocks in use. The peak is sampled before completed requests release blocks. |
| `cache.intra_batch_tokens` | Prompt tokens whose blocks another request will finish writing in the same step. |
| `cache.inter_batch_tokens` | Prompt tokens reused from blocks filled in earlier steps, including blocks still in use. |
| `cache.token_hit_rate`, `cache.request_hit_rate` | Reused prompt tokens / original prompt tokens, and requests with any hit / admitted requests. Only first admission counts. |

At first admission, a hit on a block in `pending_block_ids` counts as same-step
reuse. Other hits count as earlier-step reuse. Cancellation leaves those counts
intact. Replaying a preempted request does not count the hits again.
`cache.cached_tokens` includes both sources of reuse. In each request record,
`cached_tokens = intra_batch_tokens + inter_batch_tokens`. To distinguish
same-step sharing from previously computed KV, compare the two counts in the
[three-request experiment](kv-cache.md). Neither count includes output tokens.

The engine records `steps`, `scheduled_prefill_tokens` and `scheduled_decode_tokens`
after the runner returns and before postprocessing. A batch preparation failure
leaves these counters unchanged. A later [step failure](architecture.md#recovering-from-a-failed-step)
preserves counters already updated and records unfinished requests as cancelled.

Set `enable_metrics=True` to retain per-request details. Each record includes
[`finish_reason`](scheduler.md#kv-capacity-per-request).
Call `drain_request_metrics()` regularly to release completed records and their
token intervals. System counters are available with either setting. When idle,
`reset_metrics()` resets counters and policy state while retaining prefixes.
`reset_scheduler()` also clears logical [KV cache](kv-cache.md) mappings.
Both discard undrained records.

## Percentiles and service targets

The [report code](../../benchmarks/metrics.py) computes the mean and P50/P90/P95/P99.
TPOT gives each eligible request one observation. ITL pools every token gap,
so long outputs contribute more observations. Undefined values are excluded.
Each profile's throughput uses the full trial duration.

For example, suppose one request has a single 12 ms gap and a second has three
2 ms gaps. Mean TPOT is `(12 + 2) / 2 = 7 ms`. Mean ITL is
`(12 + 2 + 2 + 2) / 4 = 4.5 ms`. For a distribution of the longest pauses,
take the largest gap per request before computing percentiles.

Combine `--slo-ttft-ms`, `--slo-tpot-ms` and `--slo-e2e-ms` as needed.
A request passes when it meets **all** supplied limits, including equality.
For the comparison, measured times and limits are both rounded to the nearest
nanosecond (six decimal places in milliseconds). Single-token outputs skip the TPOT check. Divide `slo_passed` by completed
requests for `slo_attainment` or by seconds for `goodput_rps`. Without limits,
all three fields are `null`. See [experiments](experiments.md) for paired comparisons.

## Traces and device samples

- `serving_bench.py --record-steps` records each [scheduler](scheduler.md) decision in `step_trace`. Compare `batch_limit` and `prefill_budget` with actual `batch_size`, `prefill_tokens` and `decode_tokens`. Queue sizes and KV usage reflect the state after the step. Keep tracing settings identical across trials because recording adds overhead.
- On real runs, `--gpu-monitor-interval 2` polls [device utilization and memory](../../benchmarks/gpu_monitor.py) about every two seconds. Samples cover the devices reported by `nvidia-smi` and can include other workloads. Short peaks can fall between polls. Sampling defaults to off and is unavailable in simulation.
