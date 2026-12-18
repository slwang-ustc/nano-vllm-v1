"""Request metrics and report I/O shared by the online and offline benchmarks."""
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

LATENCIES = ("queue_ms", "prefill_ms", "decode_ms", "ttft_ms", "tpot_ms", "latency_ms", "itl_ms")
PERCENTILES = (50, 90, 95, 99)


def summarize(records, elapsed, limits):
    """Aggregate request latencies, pooling individual token gaps only for ITL."""
    count = len(records)
    if not count or not isfinite(elapsed) or elapsed <= 0:
        raise ValueError("A benchmark must complete requests over a positive time window.")
    inputs = sum(r["prompt_tokens"] for r in records)
    outputs = sum(r["output_tokens"] for r in records)
    passed = None
    if limits:
        # Compare both millisecond values at nanosecond resolution so clock
        # subtraction noise at an inclusive SLO boundary cannot flip the verdict.
        passed = sum(all((key == "tpot_ms" and r["output_tokens"] == 1) or round(r[key], 6) <= round(bound, 6)
                         for key, bound in limits.items()) for r in records)
    summary = dict(
        elapsed_s=elapsed, completed_requests=count, prompt_tokens=inputs, output_tokens=outputs,
        requests_per_s=count / elapsed, output_tokens_per_s=outputs / elapsed,
        total_tokens_per_s=(inputs + outputs) / elapsed, slo_passed=passed,
        slo_attainment=passed / count if limits else None, goodput_rps=passed / elapsed if limits else None,
    )
    for metric in LATENCIES:
        if metric == "itl_ms":
            values = [gap for r in records for gap in r[metric]]
        else:
            values = [r[metric] for r in records if r[metric] is not None]
        percentiles = np.percentile(values, PERCENTILES).tolist() if values else [None] * len(PERCENTILES)
        summary[metric] = {"mean": float(np.mean(values)) if values else None,
                           **{f"p{p}": value for p, value in zip(PERCENTILES, percentiles)}}
    return summary


def summarize_profiles(records, elapsed, limits):
    """Compute each profile's contribution over the same measurement window."""
    groups = defaultdict(list)
    for request in records:
        groups[request["profile"]].append(request)
    return {name: summarize(rows, elapsed, limits) for name, rows in sorted(groups.items())}


def print_report(result):
    summary, system = result["summary"], result["system"]
    if result["mode"] == "simulation":
        print("CPU SIMULATION — virtual time only, no model inference or hardware performance data")
    if warmup := result.get("warmup"):
        print(f"Request warmup {warmup['requests']} requests in {warmup['elapsed_s']:.4f}s (excluded)")
    print(f"{summary['completed_requests']} requests in {summary['elapsed_s']:.4f}s   "
          f"{summary['requests_per_s']:.2f} req/s   {summary['output_tokens_per_s']:.2f} output tok/s   "
          f"{summary['total_tokens_per_s']:.2f} total tok/s")
    if summary["goodput_rps"] is not None:
        print(f"SLO goodput {summary['goodput_rps']:.2f} req/s   {summary['slo_attainment']:.2%} met all limits")
    print(f"{'Metric (ms)':<12} {'mean':>11} {'P50':>11} {'P90':>11} {'P95':>11} {'P99':>11}")
    for metric in LATENCIES:
        values = [f"{value:.3f}" if value is not None else "-" for value in summary[metric].values()]
        print(f"{metric[:-3]:<12}", " ".join(f"{v:>11}" for v in values))
    profiles = result.get("profiles", {})
    if len(profiles) > 1:
        print(f"{'Profile':<12} {'Requests':>10} {'TTFT P95 ms':>14} {'TPOT P95 ms':>14} {'E2E P95 ms':>14}")
        for name, stats in profiles.items():
            tpot = stats["tpot_ms"]["p95"]
            value = "-" if tpot is None else f"{tpot:.3f}"
            print(f"{name:<12} {stats['completed_requests']:>10} {stats['ttft_ms']['p95']:>14.3f}"
                  f" {value:>14} {stats['latency_ms']['p95']:>14.3f}")
    cache = system["cache"]
    print(f"Prefix hit rate {cache['token_hit_rate']:.2%} of tokens, {cache['request_hit_rate']:.2%} of requests")
    print(f"Reused prompt tokens   {cache['intra_batch_tokens']} intra-batch   "
          f"{cache['inter_batch_tokens']} inter-batch")
    print(f"Peak KV {system['peak_kv_usage']:.2%}   peak running {system['peak_running']}   "
          f"peak waiting {system['peak_waiting']}   preemptions {system['preemptions']}   steps {system['steps']}")
    for index in sorted({row["index"] for row in result["gpu_samples"]}):
        samples = [row for row in result["gpu_samples"] if row["index"] == index]
        print(f"GPU {index}   mean utilization {np.mean([row['utilization_pct'] for row in samples]):.1f}%   "
              f"peak memory {max(row['memory_used_mib'] for row in samples):.0f} MiB")


def protect_input_config(path: Path, config):
    """Reject apparent aliases even when mkdir will make a missing path traversable."""
    if config is None:
        return
    # For missing/../settings.json, stat fails until missing is created.
    # Resolve first, then compare file identities to cover hard links too.
    target = path.resolve()
    if target == Path(config).resolve() or (target.exists() and target.samefile(config)):
        raise ValueError("The output must not replace the input configuration")


def write_report(filename, result, *, overwrite=True, config=None):
    """Publish JSON atomically. Python callers retain the original replacement
    default. For --json-output the CLI passes overwrite=False unless --overwrite is set.
    """
    path = Path(filename)
    protect_input_config(path, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            json.dump(result, output, allow_nan=False, indent=2)
            output.write("\n")
        # A link to the input may have appeared since the CLI preflight.
        protect_input_config(path, config)
        if overwrite:
            temporary.replace(path)
        else:
            # Atomic create-if-absent even if another run finished since the CLI check.
            path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
