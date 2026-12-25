"""Reproducible token workloads independent of engine state and scheduling order."""
from argparse import BooleanOptionalAction
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import repeat
import math
from random import Random
from struct import pack

import numpy as np


@dataclass(slots=True)
class Request:
    prompt: list[int]
    output_len: int
    arrival_s: float
    profile: str


def add_length_args(parser):
    parser.add_argument("--legacy-workload", action=BooleanOptionalAction, default=False,
                        help="Replay 357860a measured inputs and arrivals (offline uniform or online fixed).")
    for side in ("input", "output"):
        parser.add_argument(f"--random-{side}-len", type=int, default=None,
                            help=f"Fixed {side} token count (default 128).")
        parser.add_argument(f"--{side}-len-distribution", choices=("fixed", "uniform"), default=None)
        parser.add_argument(f"--min-{side}-len", type=int, default=None)
        parser.add_argument(f"--max-{side}-len", type=int, default=None)
    parser.add_argument("--length-mix", nargs="+", metavar="INPUT:OUTPUT:WEIGHT", default=None,
                        help="Weighted length pairs, e.g. 128:32:60 513:128:30 2048:64:10.")
    parser.add_argument("--shared-prefix-len", type=int, default=0,
                        help="Number of input tokens shared by measured requests.")


def _parse_mix(entries):
    if not isinstance(entries, list) or not entries:
        raise ValueError("--length-mix requires at least one INPUT:OUTPUT:WEIGHT entry.")
    weights = {}
    for entry in entries:
        try:
            left, right, weight = entry.split(":")
            pair = (int(left), int(right))
            if min(pair) < 1 or not math.isfinite(float(weight)) or float(weight) <= 0:
                raise ValueError
            value = Fraction(weight)
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid --length-mix entry {entry!r}. Expected positive INPUT:OUTPUT:WEIGHT.") from exc
        if pair in weights:
            raise ValueError(f"Duplicate length pair {left}:{right} in --length-mix.")
        weights[pair] = value
    return weights


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _bounds(args, side):
    distribution = getattr(args, f"{side}_len_distribution")
    length = getattr(args, f"random_{side}_len")
    low, high = getattr(args, f"min_{side}_len"), getattr(args, f"max_{side}_len")
    if args.length_mix is not None:
        if any(x is not None for x in (distribution, length, low, high)):
            raise ValueError("--length-mix cannot be combined with independent length options.")
        return None
    if distribution in (None, "fixed"):
        if low is not None or high is not None:
            raise ValueError(f"Length bounds require --{side}-len-distribution uniform.")
        low = high = 128 if length is None else length
        setattr(args, f"random_{side}_len", low)
        setattr(args, f"{side}_len_distribution", "fixed")
    elif distribution != "uniform" or length is not None:
        raise ValueError(f"Choose either a fixed {side} length or a uniform range.")
    if not _is_integer(low) or not _is_integer(high) or not 1 <= low <= high:
        raise ValueError(f"Specify positive {side} lengths with min <= max.")
    return low, high


def validate_fixed_length(input_len: int, output_len: int, max_model_len: int, kv_capacity: int | None):
    """Benchmarks need the full output even when the engine allows early termination."""
    total = input_len + output_len
    if total > max_model_len:
        raise ValueError(f"Input {input_len} plus output {output_len} exceeds max_model_len={max_model_len}.")
    # The last sampled token never needs a KV slot.
    if kv_capacity is not None and total - 1 > kv_capacity:
        raise ValueError(f"Request {input_len}:{output_len} needs {total - 1} KV slots "
                         f"but the KV cache holds {kv_capacity}.")


def validate_lengths(args):
    """Validate one scalar experiment after sweep expansion. Normalize only length defaults."""
    inputs, outputs = _bounds(args, "input"), _bounds(args, "output")
    if getattr(args, "legacy_workload", False):
        expected = "uniform" if args.offline else "fixed"
        if (args.length_mix is not None or args.shared_prefix_len
                or (args.input_len_distribution, args.output_len_distribution) != (expected, expected)):
            raise ValueError(f"--legacy-workload needs {expected} lengths and no mix or shared prefix")
        if not args.offline and args.seed + getattr(args, "repeat", 1) > 2**32:
            raise ValueError("Legacy online workload seeds must fit in 32 bits")
    if args.length_mix is not None:
        pairs = _parse_mix(args.length_mix)
        shortest = min(n for n, _ in pairs)
    else:
        shortest = inputs[0]
        pairs = [(inputs[1], outputs[1])]
    if not _is_integer(args.shared_prefix_len) or not 0 <= args.shared_prefix_len <= shortest:
        raise ValueError("--shared-prefix-len must be nonnegative and fit the shortest input.")
    kv_capacity = args.num_kvcache_blocks * 256 if args.simulate else None
    for n, m in pairs:
        validate_fixed_length(n, m, args.max_model_len, kv_capacity)
        if n > args.max_num_batched_tokens and not args.chunked_prefill:
            raise ValueError("Input exceeds --max-num-batched-tokens. Enable chunked prefill or raise the budget.")


def _lengths(args, count, seed):
    if args.length_mix is not None:
        # Exact largest remainders. Stable sorting breaks ties in declaration order.
        weights = _parse_mix(args.length_mix)
        total = sum(weights.values())
        quotas = {pair: count * weight / total for pair, weight in weights.items()}
        counts = {pair: int(quota) for pair, quota in quotas.items()}
        order = sorted(quotas, key=lambda p: quotas[p] - counts[p], reverse=True)
        for pair in order[:count - sum(counts.values())]:
            counts[pair] += 1
        lengths = [pair for pair, size in counts.items() for _ in range(size)]
        Random(f"mix/{seed}").shuffle(lengths)
        return lengths

    def draw(side):
        fixed = getattr(args, f"random_{side}_len")
        if fixed is not None:
            return repeat(fixed, count)
        rng = Random(f"{side}/{seed}")
        low, high = getattr(args, f"min_{side}_len"), getattr(args, f"max_{side}_len")
        return (rng.randint(low, high) for _ in range(count))

    return list(zip(draw("input"), draw("output"), strict=True))


def _prompts(lengths, shared, seed):
    rng = Random(seed)
    prefix = [rng.randint(0, 10000) for _ in range(shared)]
    for length in lengths:
        yield prefix + [rng.randint(0, 10000) for _ in range(length - shared)]


def make_prompts(count, length, shared, seed):
    """Generate the fixed-length token stream without consuming warmup draws."""
    return list(_prompts(repeat(length, count), shared, seed))


def _legacy_workload(args):
    """Reproduce the measured random streams of 357860a without mutating global RNGs."""
    rng = Random(args.seed)
    count = args.num_requests
    if args.offline:
        # Original bench.py drew length immediately before each prompt, then all output lengths.
        prompts = [[rng.randint(0, 10000) for _ in range(rng.randint(args.min_input_len, args.max_input_len))]
                   for _ in range(count)]
        return [Request(tokens, rng.randint(args.min_output_len, args.max_output_len), 0.0, "uniform")
                for tokens in prompts]

    # Original serving_bench.py generated exactly 50 prompts before measurement.
    # Reproduce that RNG offset independently of the new optional request warmup.
    for _ in range(50 * args.random_input_len):
        rng.randint(0, 10000)
    prompts = ([rng.randint(0, 10000) for _ in range(args.random_input_len)] for _ in range(count))
    arrivals = _arrivals(count, args.request_rate, np.random.RandomState(args.seed))
    return [Request(tokens, args.random_output_len, t, f"{args.random_input_len}:{args.random_output_len}")
            for tokens, t in zip(prompts, arrivals, strict=True)]


def _arrivals(count, rate, rng):
    if rate in (0, math.inf):
        return [0.0] * count
    arrivals = np.cumsum(rng.exponential(1 / rate, count)).tolist()
    if arrivals and not math.isfinite(arrivals[-1]):
        raise ValueError("Arrival times must be finite. Increase --request-rate.")
    return arrivals


def build_workload(args, *, warmup=False) -> list[Request]:
    """Use validated scalar args and the effective repetition seed. List order is the request index."""
    if getattr(args, "legacy_workload", False) and not warmup:
        return _legacy_workload(args)
    count = args.warmup_requests if warmup else args.num_requests
    seed = f"warmup/{args.seed}" if warmup else args.seed
    lengths = _lengths(args, count, seed)
    prompts = _prompts((n for n, _ in lengths), 0 if warmup else args.shared_prefix_len, seed)
    uniform = "uniform" in (args.input_len_distribution, args.output_len_distribution)
    arrivals = [0.0] * count if warmup else _arrivals(count, args.request_rate, np.random.default_rng(seed))
    return [Request(tokens, m, t, "uniform" if uniform else f"{n}:{m}")
            for tokens, (n, m), t in zip(prompts, lengths, arrivals, strict=True)]


def workload_fingerprint(requests) -> str:
    """Hash ordered request contents and arrival times with unambiguous field boundaries."""
    digest = sha256()
    for req in requests:
        digest.update(pack("<QQd", len(req.prompt), req.output_len, req.arrival_s))
        digest.update(np.asarray(req.prompt, dtype="<i8").tobytes())
    return digest.hexdigest()
