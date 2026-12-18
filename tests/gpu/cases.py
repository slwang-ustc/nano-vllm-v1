"""Deterministic requests, forced token histories and P0 trace checks."""
from collections import Counter
from dataclasses import dataclass, field
from random import Random


@dataclass
class Case:
    name: str
    prompts: list[list[int]]
    outputs: list[list[int]]
    budget: int = 2048
    max_seqs: int = 8
    chunked: bool = False
    logical_blocks: int | None = None
    arrivals: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.arrivals:
            self.arrivals = [0] * len(self.prompts)


def _tokens(length, seed):
    rng = Random(seed)
    return [rng.randint(1, 10_000) for _ in range(length)]


def cases_for(group: str) -> list[Case]:
    """Each case starts with a fresh logical cache. Arrivals are zero-based steps."""
    if group == "baseline":
        return [Case(f"baseline-{n}", [_tokens(n, n)], [_tokens(8, n + 100)])
                for n in (32, 1, 128, 255, 256, 257, 511, 512, 513, 1025)]
    if group == "prefix":
        # Match the serving benchmark's seed 100 exactly. Keep a separate
        # single-request control for each of the three distinct continuations.
        rng = Random(100)
        p = [rng.randint(0, 10_000) for _ in range(512)]
        prompts = [p + [rng.randint(0, 10_000)] for _ in range(3)]
        outputs = [_tokens(8, 500 + i) for i in range(3)]
        return [
            *[Case(f"cold-{i}", [prompts[i]], [outputs[i]]) for i in range(3)],
            *[Case(f"shared-{n}", prompts, outputs, max_seqs=n) for n in (1, 2, 3)],
            Case("prefix-boundaries", [p[:n] for n in (255, 256, 257, 512)] + [p + [1]],
                 [[i] for i in range(1, 6)]),
            Case("different-prefix", [p + [7], [1] + p[1:] + [7]], [[8], [9]]),
            Case("chain", [p[:256] + [1], p + [2], p + [3]], [[4], [5], [6]], budget=515),
        ]
    if group == "chunk":
        return [
            *[Case(f"chunk-{n}", [_tokens(n, n)], [_tokens(1, n + 100)], budget, chunked=True)
              for n, budget in ((255, 256), (256, 256), (257, 256), (300, 128),
                                (512, 256), (513, 256), (1025, 1024))],
            Case("mixed", [[5], _tokens(300, 300)], [[1, 2], [3]], 256, chunked=True),
            Case("chunk-prefix", [[4] * 512 + [5], [4] * 512 + [6]],
                 [[7], [8, 9]], 300, chunked=True, arrivals=[0, 1]),
        ]
    if group == "pressure":
        return [
            Case("hot-257", [[5] * 256, [5] * 256 + [6]], [[7], [8]], 256,
                 logical_blocks=2, arrivals=[0, 1]),
            Case("decode-prefix", [[1] * 255, [1] * 256 + [2]], [[1, 3], [4]], 256,
                 logical_blocks=2, arrivals=[0, 1]),
            Case("pressure-3", [[2] * 256, [3] * 513], [[1, 2], [3]], 1024,
                 chunked=True, logical_blocks=3),
            Case("replay-256", [[1] * 254, [2], [3] * 254], [[42] * n for n in (5, 4, 3)],
                 256, 3, logical_blocks=3),
            Case("replay-delay", [[2] * 252, [1] * 250, [1] * 254], [[1] * n for n in (6, 7, 4)],
                 256, 3, logical_blocks=3),
            Case("seed-7944", [[1] * 511, [1] * 768, [1] * 768, [1] * 383, [3] * 3],
                 [[42] * n for n in (3, 3, 2, 8, 3)], 1024, 4, chunked=True, logical_blocks=5),
        ]
    if group == "graph":
        # Alternate block table widths and replay each pure decode shape twice.
        return [
            *[Case(f"graph-{n}", [_tokens(257 if i == 0 and n % 2 else 16 + i, 1000 + i)
                                  for i in range(n)],
                   [_tokens(3, 2000 + i) for i in range(n)], max_seqs=32)
              for n in (1, 2, 3, 4, 7, 8, 15, 16, 17)],
            Case("graph-mixed", [_tokens(9, 9), _tokens(300, 300)], [[1, 2, 3, 4], [5, 6]],
                 256, 32, chunked=True, arrivals=[0, 1]),
        ]
    if group == "large":
        return [Case("pressure-62", [[i] * 256 for i in range(1, 32)] + [[99] * 7937],
                     [[42, 42] for _ in range(31)] + [[42]], 16384, 64, chunked=True, logical_blocks=62)]
    raise ValueError(f"Unknown correctness group {group!r}")


# Each tuple is (zero-based request, cached tokens, new tokens). In particular,
# a preempted request may resume with a different cached length.
_SPECIAL = {
    "prefix-boundaries": [[(0, 0, 255), (1, 0, 256), (2, 256, 1), (3, 256, 256), (4, 512, 1)]],
    "different-prefix": [[(0, 0, 513), (1, 0, 513)]],
    "chain": [[(0, 0, 257), (1, 256, 257), (2, 512, 1)]],
    "mixed": [[(0, 0, 1), (1, 0, 255)], [(0, 1, 1), (1, 255, 45)]],
    "chunk-prefix": [[(0, 0, 300)], [(0, 300, 213), (1, 512, 1)], [(1, 513, 1)]],
    "hot-257": [[(0, 0, 256)], [(1, 256, 1)]],
    "decode-prefix": [[(0, 0, 255)], [(0, 255, 1), (1, 256, 1)]],
    "graph-mixed": [[(0, 0, 9)], [(0, 9, 1), (1, 0, 255)], [(0, 10, 1), (1, 255, 45)],
                    [(0, 11, 1), (1, 300, 1)]],
    "replay-256": [
        [(0, 0, 254), (1, 0, 1)], [(0, 254, 1), (1, 1, 1), (2, 0, 254)],
        [(0, 255, 1), (1, 2, 1), (2, 254, 1)], [(0, 256, 1), (1, 3, 1)],
        [(0, 257, 1)], [(2, 0, 256)],
    ],
    "replay-delay": [
        [(0, 0, 252)], [(0, 252, 1), (1, 0, 250)],
        [(0, 253, 1), (1, 250, 1), (2, 0, 254)], [(0, 254, 1), (1, 251, 1), (2, 254, 1)],
        [(0, 255, 1), (1, 252, 1), (2, 255, 1)],
        [(0, 256, 1), (1, 253, 1)], [(1, 254, 1)], [(1, 255, 1), (2, 256, 1)],
    ],
    "seed-7944": [
        [(0, 0, 511), (1, 256, 512), (2, 512, 1)], [(0, 511, 1), (1, 768, 1)],
        [(0, 512, 1)], [(1, 768, 2), (2, 512, 256)], [(2, 768, 1), (3, 256, 127)],
        [(3, 383, 1), (4, 0, 3)], [(3, 384, 1), (4, 3, 1)], [(3, 385, 1), (4, 4, 1)],
        *[[(3, i, 1)] for i in range(386, 390)],
    ],
}


def _expected_steps(case):
    if case.name in _SPECIAL:
        return _SPECIAL[case.name]
    if case.name.startswith("pressure-"):
        # All short requests finish before the queued large prompt starts.
        n = len(case.prompts) - 1
        return [[(i, 0, 256) for i in range(n)], [(i, 256, 1) for i in range(n)],
                [(n, 0, len(case.prompts[n]))]]
    if case.name.startswith("shared-"):
        steps = []
        for start in range(0, 3, case.max_seqs):
            wave = range(start, min(start + case.max_seqs, 3))
            steps.append([(i, 512, 1) if i else (0, 0, 513) for i in wave])
            steps.extend([[(i, pos, 1) for i in wave] for pos in range(513, 520)])
        return steps
    if case.name.startswith("chunk-"):
        n = len(case.prompts[0])
        return [[(0, pos, min(case.budget, n - pos))] for pos in range(0, n, case.budget)]
    # Cold single requests and pure decode graph batches.
    rows = [[(i, 0, len(p)) for i, p in enumerate(case.prompts)]]
    for j in range(len(case.outputs[0]) - 1):
        rows.append([(i, len(p) + j, 1) for i, p in enumerate(case.prompts)])
    return rows


def _equal(label, actual, expected):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def check_case(case: Case, steps: list[dict], system: dict) -> None:
    """Validate a cold run independently of sampled logits and simulation timings."""
    expected = _expected_steps(case)
    _equal(f"{case.name} step count", len(steps), len(expected))
    if case.logical_blocks is not None:
        _equal("test cache capacity", system["kv_blocks_total"], case.logical_blocks)
    samples = [0] * len(case.prompts)
    histories = {}
    first = {}
    previous = set()
    work = decode = intra = peak_blocks = 0
    for t, (step, planned) in enumerate(zip(steps, expected)):
        label = f"{case.name} step {t + 1}"
        rows = step["rows"]
        _equal(f"{label} rows", [(r["request"], r["cached"], r["new"]) for r in rows], planned)
        # All active requests in the planned workloads are either selected
        # or preempted. No unscheduled owners remain to inflate a reference.
        refs = Counter(b for row in rows for b in row["table"])
        peak_blocks = max(peak_blocks, len(refs))
        writes = set()
        pure_decode = True
        for row in rows:
            i, cached, new = row["request"], row["cached"], row["new"]
            end = cached + new
            history = case.prompts[i] + case.outputs[i][:samples[i]]
            if end > len(history) or t < case.arrivals[i]:
                raise AssertionError(f"{label} invalid request history for row {i}")
            _equal(f"{label} sample {i}", row["sample"], end == len(history))
            is_decode = samples[i] > 0 and new == 1 and end == len(history)
            pure_decode &= is_decode
            decode += int(is_decode and i in previous)
            samples[i] += int(row["sample"])
            work += new

            table = row["table"]
            _equal(f"{label} block count", len(table), (end + 255) // 256)
            _equal(f"{label} references", row["refs"], [refs[b] for b in table])
            if len(set(table)) != len(table) or not all(0 <= b < system["kv_blocks_total"] for b in table):
                raise AssertionError(f"{label} invalid block table {table}")
            for j, block in enumerate(table):
                lo, hi = j * 256, min((j + 1) * 256, end)
                if lo < cached:
                    stop = min(hi, cached)
                    if histories.get(block, [])[:stop] != history[:stop]:
                        raise AssertionError(f"{label} stale KV in block {block} for request {i}")
                    if i not in first and block in writes:
                        intra += 256
                if hi > cached:
                    if block in writes:
                        raise AssertionError(f"{label} duplicate writer for block {block}")
                    writes.add(block)
                    histories[block] = history[:hi]
            first.setdefault(i, cached)

        previous = {r["request"] for r in rows}
        bucket = None
        if step.get("graph_enabled", case.name.startswith("graph-")) and pure_decode:
            bucket = next(size for size in (1, 2, 4, 8, 16, 32) if size >= len(rows))
        _equal(f"{label} actual graph bucket", step["graph_bucket"], bucket)

    if case.name.startswith("shared-"):
        _equal("shared prefix tables", [r["table"] for r in steps[0]["rows"]],
               [[0, 1, 2 + i] for i in range(case.max_seqs)])
    if case.name == "seed-7944":
        _equal("preserved third block", steps[3]["rows"][0]["table"][2], steps[0]["rows"][1]["table"][2])

    _equal("sample counts", samples, list(map(len, case.outputs)))
    count, tokens = len(case.prompts), sum(map(len, case.prompts))
    cached = sum(first.values())
    hits = sum(n > 0 for n in first.values())
    preemptions = {"seed-7944": 2, "replay-256": 1, "replay-delay": 1}.get(case.name, 0)
    for key, value in dict(accepted_requests=count, completed_requests=count, cancelled_requests=0,
                           running=0, waiting=0, steps=len(steps), kv_blocks_used=0, preemptions=preemptions,
                           peak_kv_usage=peak_blocks / system["kv_blocks_total"],
                           output_tokens=sum(samples), prompt_tokens=tokens, scheduled_prefill_tokens=work - decode,
                           scheduled_decode_tokens=decode).items():
        _equal(f"{case.name} {key}", system[key], value)
    for key, value in dict(requests=count, hit_requests=hits, request_hit_rate=hits / count,
                           cached_tokens=cached, intra_batch_tokens=intra, inter_batch_tokens=cached - intra,
                           prompt_tokens=tokens, token_hit_rate=cached / tokens).items():
        _equal(f"{case.name} cache.{key}", system["cache"][key], value)
