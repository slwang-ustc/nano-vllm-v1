"""Compact per-trial rows and paired scheduling comparisons."""
from collections import defaultdict
from math import isfinite
from statistics import median, stdev

from benchmarks.metrics import LATENCIES


POLICIES = ("single", "static", "adaptive", "dynamic", "both")
THROUGHPUT = ("requests_per_s", "output_tokens_per_s", "total_tokens_per_s", "goodput_rps")
SYSTEM = ("peak_kv_usage", "peak_waiting", "peak_running", "preemptions", "steps", "mean_batch_size")
RESOURCES = ("kv_blocks_total", "effective_max_model_len", "environment_id")
CACHE = ("token_hit_rate", "request_hit_rate", "cached_tokens", "intra_batch_tokens", "inter_batch_tokens")
COMPARE = (*THROUGHPUT, "ttft_p95_ms", "tpot_p95_ms", "latency_p95_ms", "preemptions")
METRICS = (*COMPARE, "slo_attainment", "queue_p95_ms", "itl_p95_ms", *CACHE,
           "peak_kv_usage", "peak_waiting", "peak_running", "mean_batch_size", "steps")


def _resources(row):
    blocks, length, environment = (row.get(key) for key in RESOURCES)
    if (not isinstance(blocks, int) or blocks < 1 or not isinstance(length, int) or length < 2
            or not isinstance(environment, str) or not environment):
        raise ValueError("Missing or invalid effective runtime limits")
    return blocks, length, environment


def compact(report: dict) -> dict:
    """Keep only scalar fields needed for the results table. Leave raw traces on disk."""
    summary, system = report["summary"], report["system"]
    fields = ("elapsed_s", "completed_requests", "prompt_tokens", "output_tokens", "slo_attainment", *THROUGHPUT)
    return {
        "mode": report["mode"],
        **{name: summary[name] for name in fields},
        **{f"{name[:-3]}_p95_ms": summary[name]["p95"] for name in LATENCIES},
        **{name: system[name] for name in SYSTEM},
        **dict(zip(RESOURCES, _resources(system))),
        **{name: system["cache"][name] for name in CACHE},
    }


def _stats(result, name, values):
    values = [v for v in values if v is not None]
    if not all(isfinite(v) for v in values):
        raise ValueError(f"Nonfinite measurement for {name}")
    result[f"{name}_count"] = len(values)
    result[f"{name}_median"] = median(values) if values else None
    result[f"{name}_stdev"] = stdev(values) if len(values) >= 2 else None


def _trial_key(row):
    return row["point"], row["repeat"], row["seed"]


def summarize_runs(rows: list[dict]) -> list[dict]:
    """Pair matching trials before computing median changes and sample standard deviations."""
    groups = defaultdict(list)
    baselines = {}
    seen = set()
    modes = set()
    for row in rows:
        policy = row["policy"]
        if policy not in POLICIES or row["status"] not in ("ok", "failed"):
            raise ValueError("Unexpected policy or trial status")
        key = _trial_key(row)
        if (key, policy) in seen:
            raise ValueError(f"Duplicate trial for {key} and {policy}")
        seen.add((key, policy))
        groups[row["point"], policy].append(row)
        if row["status"] == "ok":
            modes.add(row.get("mode"))
            if policy == "static":
                baselines[key] = row
    if len(modes) > 1:
        raise ValueError("Cannot combine simulated and real inference measurements")

    results = []
    for point, policy in sorted(groups, key=lambda k: (k[0], POLICIES.index(k[1]))):
        trials = groups[point, policy]
        valid = [row for row in trials if row["status"] == "ok"]
        resources = {_resources(row) for row in valid}
        mixed = len(resources) > 1
        pairs = []
        missing = mismatched = resource_mismatches = 0
        if policy not in ("single", "static"):
            for row in valid:
                base = baselines.get(_trial_key(row))
                if base is None:
                    missing += 1
                elif not row.get("workload_fingerprint") or row["workload_fingerprint"] != base.get("workload_fingerprint"):
                    mismatched += 1
                elif _resources(row) != _resources(base):
                    resource_mismatches += 1
                elif not mixed:
                    pairs.append((row, base))

        result = dict(point=point, policy=policy, valid_runs=len(valid), failed_runs=len(trials) - len(valid),
                      paired_runs=len(pairs), missing_baselines=missing, fingerprint_mismatches=mismatched,
                      resource_mismatches=resource_mismatches, mixed_resources=mixed)
        # Keep raw measurements, but never pool repeats from different environments.
        if valid and not mixed:
            result.update(zip(RESOURCES, _resources(valid[0])))
        else:
            result.update(dict.fromkeys(RESOURCES))
        for metric in METRICS:
            _stats(result, metric, (row.get(metric) for row in valid if not mixed))
        for metric in COMPARE:
            changes = ((row[metric] - base[metric]) / base[metric] * 100
                       for row, base in pairs if row.get(metric) is not None and base.get(metric) not in (None, 0))
            _stats(result, f"{metric}_delta_pct", changes)
        results.append(result)
    return results
