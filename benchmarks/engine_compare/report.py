"""Pair complete single-GPU runs before aggregating or plotting their measurements."""
from collections import Counter
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.metrics import write_report
from .charts import THROUGHPUT, grouped_charts, latency_fields, latency_key
from .workloads import D1_FINGERPRINT, SEEDS, TOTALS


METRICS = {
    "D1": (THROUGHPUT,),
    "D2": (THROUGHPUT,),
    "S1": latency_fields("S1"),
    "S2": (*latency_fields("S2"), "wave1_max_itl_median_ms", "wave2_ttft_median_ms"),
}
STALL_MS = 500
STALL_PCT = "stalled_requests_pct"
S3_METRICS = {"S3": (*latency_fields("S3"), STALL_PCT)}
REPEATS = range(1, len(SEEDS) + 1)
FIELDS = ("case", "repeat", "seed", "fingerprint", "environment_id", "request_rate", "kv_blocks")
TRIAL_FIELDS = ("engine", "elapsed_s", "completed_requests", "prompt_tokens", "output_tokens",
                "compile_count", "kv_blocks_used")


def _requests(row, inputs):
    case = row["case"]
    requests = sorted(row["requests"], key=lambda r: r["workload_index"])
    sizes = [(r["prompt_tokens"], r["output_tokens"], r.get("arrival_s", 0)) for r in requests]
    actual = len(sizes), sum(p for p, _, _ in sizes), sum(o for _, o, _ in sizes)
    reported = row["completed_requests"], row["prompt_tokens"], row["output_tokens"]
    if (actual != TOTALS[case] or reported != actual
            or any(r["workload_index"] != i for i, r in enumerate(requests))
            or any(p <= 0 or o <= 0 for p, o, _ in sizes)
            or sizes != inputs.setdefault((case, row["repeat"]), sizes)):
        raise ValueError(f"Incomplete or mismatched requests in {case} repeat {row['repeat']}")
    if case in ("S1", "S3"):
        times = [r.get("arrival_s") for r in requests]
        if (any(t is None or not 0 <= t < row["elapsed_s"] for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError("Invalid Poisson arrival times")
        if case == "S3" and Counter((p, o) for p, o, _ in sizes) != {
            (128, 64): 512, (512, 128): 320, (3072, 32): 192,
        }:
            raise ValueError("Invalid S3 request length mix")
    elif case == "S2":
        if sizes != [(128, 128, 0)] * 16 + [(3072, 32, 0.5)] * 8:
            raise ValueError("Invalid wave membership or timing")
    elif any(t != 0 for _, _, t in sizes):
        raise ValueError("Unexpected arrival times in offline run")
    return requests


def _trials(rows, metrics):
    trials, inputs, resources, rates = {}, {}, set(), set()
    for row in rows:
        case, repeat, engine = key = row["case"], row["repeat"], row["engine"]
        if (case not in metrics or type(repeat) is not int or repeat not in REPEATS
                or engine not in ("A", "B") or key in trials):
            raise ValueError(f"Unexpected or duplicate trial {key}")
        gpu = row.get("gpu_name")
        if not isinstance(gpu, str) or not gpu.strip():
            raise ValueError(f"Missing GPU model in {key}")
        resources.add((row["environment_id"], row["kv_blocks"], gpu))
        if (not row["environment_id"] or type(row["kv_blocks"]) is not int
                or row["kv_blocks"] <= 0 or row["kv_blocks_used"] != 0
                or type(row["compile_count"]) is not int or row["compile_count"] < 0
                or not isfinite(row["elapsed_s"]) or row["elapsed_s"] <= 0):
            raise ValueError(f"Invalid resources or measurements in {key}")
        if (row["seed"] != (0 if case == "D1" else SEEDS[repeat - 1])
                or not row["fingerprint"] or (case == "D1" and row["fingerprint"] != D1_FINGERPRINT)):
            raise ValueError(f"Invalid seed or fingerprint in {key}")
        rate = row["request_rate"]
        if case in ("S1", "S3"):
            if not isfinite(rate) or rate <= 0:
                raise ValueError(f"Invalid Poisson arrival rate in {key}")
            rates.add(rate)
        elif rate != 0:
            raise ValueError(f"Unexpected arrival rate in {key}")

        requests = _requests(row, inputs)
        trial = {k: row[k] for k in (*FIELDS, *TRIAL_FIELDS)}
        if case == "S2":
            lags = [r["submission_lag_ms"] for r in requests[16:]]
            if any(not isfinite(t) or t < 0 for t in lags):
                raise ValueError(f"Invalid second-wave submission lag in {key}")
            trial.update(overlap_count=row["overlap_count"], wave2_max_submission_lag_ms=max(lags))
        trial.update(_measure(row, requests))
        trials[key] = trial
    if len(trials) != 2 * len(REPEATS) * len(metrics):
        raise ValueError("Expected 4 complete pairs per scenario")
    if len(resources) != 1 or len(rates) != 1:
        raise ValueError("Mixed environments, GPUs, KV capacities or Poisson rates")
    _, _, gpu_name = resources.pop()
    return trials, rates.pop(), gpu_name


def _measure(row, requests):
    case = row["case"]
    if case.startswith("D"):
        return {THROUGHPUT: row["output_tokens"] / row["elapsed_s"]}

    for request in requests:
        gaps = request["itl_ms"]
        ttft, end = request["ttft_ms"], request["latency_ms"]
        if (len(gaps) != request["output_tokens"] - 1 or not gaps
                or not all(isfinite(n) and n > 0 for n in (ttft, end, *gaps))
                or not isclose(ttft + sum(gaps), end, abs_tol=1e-5)):
            raise ValueError(f"Inconsistent token timings at {case} index {request['workload_index']}")

    result = {}
    if case == "S2":
        if not 1 <= row["overlap_count"] <= 16:
            raise ValueError("The second wave must overlap first-wave decode")
        # The second wave supplies load only. Retain its TTFT for previous reports.
        result["wave2_ttft_median_ms"] = median(r["ttft_ms"] for r in requests[16:])
        requests = requests[:16]

    # Pool individual token intervals for ITL only. TPOT weights each request once.
    samples = {
        "e2e": [r["latency_ms"] for r in requests],
        "tpot": [(r["latency_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1) for r in requests],
        "ttft": [r["ttft_ms"] for r in requests],
        "itl": [gap for r in requests for gap in r["itl_ms"]],
    }
    if case == "S2":
        samples["max_itl"] = [max(r["itl_ms"]) for r in requests]
    for metric, values in samples.items():
        p50, p95, p99 = np.percentile(values, [50, 95, 99]).tolist()
        for stat, value in (("mean", float(np.mean(values))), ("p50", p50), ("p95", p95), ("p99", p99)):
            result[latency_key(case, metric, stat)] = value
    if case == "S2":
        result["wave1_max_itl_median_ms"] = result["wave1_max_itl_p50_ms"]
    if case == "S3":
        stalled = sum(max(r["itl_ms"]) > STALL_MS for r in requests)
        result.update(stalled_requests=stalled, stalled_requests_pct=100 * stalled / len(requests))
    return result


def _stats(values):
    if not all(isfinite(n) for n in values):
        raise ValueError("Non-finite paired measurements")
    low, center, high = np.percentile(values, [25, 50, 75]).tolist()
    return dict(p25=low, median=center, p75=high)


def _aggregate(by_key, scenarios):
    pairs, cases = [], {}
    for case, metrics in scenarios.items():
        results = cases[case] = {}
        group = []
        for repeat in REPEATS:
            original, v1 = (by_key[case, repeat, engine] for engine in "AB")
            pair = {key: original[key] for key in FIELDS}
            if any(v1[key] != pair[key] for key in FIELDS):
                raise ValueError(f"Unmatched conditions in {case} repeat {repeat}")
            for metric in metrics:
                a, b = original[metric], v1[metric]
                pair[f"{metric}_A"], pair[f"{metric}_B"] = a, b
                if metric == THROUGHPUT:
                    pair[f"{metric}_speedup"] = b / a
                elif metric == STALL_PCT:
                    # Percentage points remain defined when neither engine stalls.
                    pair[f"{metric}_reduction_pp"] = a - b
                else:
                    pair[f"{metric}_reduction_pct"] = 100 * (a - b) / a
            group.append(pair)
        pairs.extend(group)
        for metric in metrics:
            change = {THROUGHPUT: "speedup", STALL_PCT: "reduction_pp"}.get(metric, "reduction_pct")
            results[metric] = {name: _stats([p[f"{metric}_{name}"] for p in group])
                               for name in ("A", "B", change)}
    return pairs, cases


def _write_csv(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_report(rows, output: Path, *, chart_language="zh-CN"):
    """Validate the full four-case suite or a separate set of S3 pairs before writing."""
    rows = list(rows)
    scenarios = S3_METRICS if rows and rows[0]["case"] == "S3" else METRICS
    by_key, rate, gpu_name = _trials(rows, scenarios)
    pairs, cases = _aggregate(by_key, scenarios)
    trials = [by_key[k] for k in sorted(by_key)]
    compilations = [{k: t[k] for k in ("case", "repeat", "engine", "compile_count")}
                    for t in trials if t["compile_count"]]
    report = dict(paired_runs=len(REPEATS), request_rate=rate, gpu_name=gpu_name,
                  compilations=compilations, cases=cases)
    if "S3" in cases:
        count, _, tokens = TOTALS["S3"]
        report.update(stall_threshold_ms=STALL_MS, itl_count_per_run=tokens - count)
    charts = grouped_charts(report, chart_language=chart_language)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "trials.csv", "pairs.csv", *charts):
        if (output / name).exists() or (output / name).is_symlink():
            raise FileExistsError(output / name)
    _write_csv(output / "trials.csv", trials)
    _write_csv(output / "pairs.csv", pairs)
    for name, content in charts.items():
        with (output / name).open("x", encoding="utf-8") as stream:
            stream.write(content)
    write_report(output / "summary.json", report, overwrite=False)
    return report
