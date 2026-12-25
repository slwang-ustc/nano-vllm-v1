"""Small, separately restartable hardware experiments. No CUDA imports here."""
from dataclasses import asdict
from itertools import chain

from .cases import cases_for
from .numerics import controls, text_cases

GROUPS = ("baseline", "prefix", "chunk", "pressure", "graph", "large")
# Each phase gets a fresh process. The first phase of a pair produces the oracle.
STAGES = {
    "probe": ("probe",),
    "smoke": ("smoke",),
    "baseline": ("hf", "eager"),
    "text": ("hf", "eager"),
    "prefix": ("hf", "eager"),
    "chunk": ("hf", "eager"),
    "pressure": ("hf", "eager"),
    "large": ("hf", "eager"),
    "tp": ("single", "eager"),
    "graph": ("eager", "graph"),
    "memory": ("memory",),
    "bench": ("offline", "online"),
}


def phases(manifest):
    if manifest["numerics"]["reference"] == "engine":
        return ("isolated", "eager")
    return STAGES[manifest["stage"]]


def scenarios(stage):
    if stage == "tp":
        # Run the most informative cases again at TP1 for a local control.
        subset = {"baseline-32", "shared-3", "chunk-300", "mixed"}
        return [c for group in GROUPS[:3] for c in cases_for(group)
                if c.name in subset or c.name.startswith("cold-")]
    return cases_for(stage) if stage in GROUPS else []


def describe(stage):
    cases = scenarios(stage)
    summary = dict(stage=stage, phases=STAGES[stage])
    if cases:
        summary.update(cases=len(cases), positions=sum(len(row) for c in cases for row in c.outputs),
                       names=[c.name for c in cases])
    else:
        summary["workload"] = {
            "probe": "BF16, Triton, FlashAttention, NCCL on selected devices",
            "smoke": "1 request, 32 input tokens, 8 real samples",
            "text": "One cold request per input line, scoring its held-out suffix",
            "memory": "1 x 2048, then 1, 8 and 32 single-token prompts with 8 outputs",
            "bench": "offline and burst, 32 requests each, 128 input and 32 output tokens",
        }[stage]
    return summary


def settings(stage, model, indices, fraction):
    tp = len(indices)
    if (tp not in (1, 2, 4) or len(set(indices)) != tp or
            any(type(i) is not int or i not in range(4) for i in indices)):
        raise ValueError("Select 1, 2 or 4 distinct physical GPUs in 0–3")
    if stage == "tp" and tp == 1:
        raise ValueError("The TP comparison needs 2 or 4 GPUs")
    if "hf" in STAGES[stage] and tp != 1:
        raise ValueError("Use one GPU for the Transformers comparison, or run the tp stage")
    if stage == "probe":
        return {}
    for field in ("num_attention_heads", "num_key_value_heads", "vocab_size", "intermediate_size"):
        if model[field] % tp:
            raise ValueError(f"{field} must be divisible by TP={tp}")
    if model["vocab_size"] < 10001:
        raise ValueError("Checkpoint vocabulary is too small for the P0 token fixtures")
    if fraction is None:
        fraction = 0.4 if model["weight_bytes"] < 8 * 2**30 else 0.8
    if not 0 < fraction <= 1:
        raise ValueError("Expected a memory fraction in (0, 1]")
    limit = 8192 if stage == "large" else 4096
    if model["max_position_embeddings"] < limit:
        raise ValueError(f"This stage requires a context limit of at least {limit}")
    seqs = {"graph": 32, "large": 64, "memory": 32, "bench": 32}.get(stage, 8)
    return dict(max_num_seqs=seqs, max_model_len=limit, gpu_memory_utilization=fraction,
                max_num_batched_tokens=16384 if stage == "large" else 2048,
                chunked_prefill=stage != "large", kvcache_block_size=256, enable_metrics=True)


def offline_check(stage=None, *, model=None, text_file=None, target_tokens=None, isolated=False):
    from .replay import check_cpu

    groups = [stage] if stage else GROUPS
    if stage == "text":
        cases = text_cases(model, text_file, target_tokens)
    elif text_file is not None or target_tokens is not None:
        raise ValueError("Use --group text for a corpus")
    else:
        cases = list(chain.from_iterable(cases_for(group) for group in groups))
    if isolated:
        cases = [single for case in cases for single in controls(case)]
    results = check_cpu(cases)
    return dict(mode="cpu-scheduler-only", count=len(cases), steps=sum(r["steps"] for r in results.values()),
                positions=sum(r["samples"] for r in results.values()), cases=results)


def inputs(stage, *, model=None, text_file=None, target_tokens=None):
    if stage == "text":
        return [asdict(c) for c in text_cases(model, text_file, target_tokens)]
    if text_file is not None or target_tokens is not None:
        raise ValueError("--text-file and --target-tokens only apply to the text stage")
    return [asdict(c) for c in scenarios(stage)]
