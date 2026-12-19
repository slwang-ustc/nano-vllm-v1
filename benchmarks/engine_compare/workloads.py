"""Reproducible baseline and S3 workloads, independent of engine and device."""
from dataclasses import asdict
from math import isfinite

from benchmarks.cli import parse_args
from benchmarks.workload import build_workload, workload_fingerprint


SEEDS = (100, 101, 102, 103)
ORDER = ("AB", "BA", "AB", "BA")
MIX = ("--length-mix", "128:64:8", "512:128:5", "3072:32:3")
D1_FINGERPRINT = "f2e84f21b092550596ae7d630a662f0937c77d3b0c6b178f4837961d98319116"
TOTALS = {
    "D1": (256, 142827, 133966),
    "D2": (64, 51200, 4992),
    "S1": (128, 102400, 9984),
    "S2": (24, 26624, 2304),
    "S3": (1024, 819200, 79872),
}
# (burst size, fraction of the lower burst throughput, engine sequence limit)
SUITES = {"standard": (128, 0.80, 256), "s3": (1024, 0.90, 1024)}


def _requests(n, seed, *lengths, offline=False, rate=0):
    options = ["--simulate", "--chunked-prefill", "--max-model-len", "4096",
               "--max-num-batched-tokens", "2048", "--max-num-seqs", str(n),
               "--num-requests", str(n), "--warmup-requests", "0", "--seed", str(seed), *lengths]
    if not offline:
        options.extend(("--request-rate", str(rate)))
    return build_workload(parse_args(options, offline=offline))


def _case(name, seed, requests, *, rate=0):
    totals = len(requests), sum(len(r.prompt) for r in requests), sum(r.output_len for r in requests)
    fingerprint = workload_fingerprint(requests)
    if name == "D1" and fingerprint != D1_FINGERPRINT:
        raise ValueError("Unexpected upstream workload")
    if name in TOTALS and totals != TOTALS[name]:
        raise ValueError(f"Unexpected {name} counts {totals}")
    return dict(case=name, seed=seed, offline=name in ("D1", "D2", "smoke"),
                request_rate=rate, max_num_seqs=len(requests), fingerprint=fingerprint,
                requests=[asdict(r) for r in requests])


def _waves(seed):
    first = _requests(16, seed, "--length-mix", "128:128:1")
    second = _requests(8, seed + 10000, "--length-mix", "3072:32:1")
    for req in second:
        req.arrival_s = 0.5
    return _case("S2", seed, first + second)


def pilot(suite="standard"):
    seed = 90
    burst = _case("calibration", seed, _requests(SUITES[suite][0], seed, *MIX))
    if suite == "s3":
        return [burst]
    return [
        _case("smoke", seed, _requests(3, seed, "--length-mix", "128:2:2", "3072:3:1", offline=True)),
        _waves(seed),
        burst,
    ]


def round_cases(seed, rate, suite="standard"):
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Expected a finite positive arrival rate")
    if suite == "s3":
        return [_case("S3", seed, _requests(TOTALS["S3"][0], seed, *MIX, rate=rate), rate=rate)]
    return [
        _case("D2", seed, _requests(64, seed, *MIX, offline=True)),
        _waves(seed),
        _case("S1", seed, _requests(128, seed, *MIX, rate=rate), rate=rate),
        _case("D1", 0, _requests(256, 0, "--legacy-workload", offline=True)),
    ]
