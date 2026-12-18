"""Independent Qwen3 reference, CPU FP32 artifacts and per-position comparisons."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


MIN_COSINE = 0.999
MAX_RELATIVE_L2 = 0.03


REFERENCE_MODES = ("bulk", "incremental", "prefix")
REFERENCE_DTYPES = ("bfloat16", "float32")


def _reference_logits(model, prompt: list[int], output: list[int], *, mode="bulk") -> torch.Tensor:
    """Row j predicts after prompt + output[:j]. Never feed the final output token."""
    import torch

    if mode not in REFERENCE_MODES:
        raise ValueError(f"Unknown reference mode {mode!r}")
    if not prompt or not output:
        raise ValueError("The prompt and forced output must both be nonempty")
    if any(not 0 <= token < model.config.vocab_size for token in (*prompt, *output)):
        raise ValueError("Reference token ID outside model vocabulary")
    ids = torch.tensor([prompt + output[:-1]], dtype=torch.long, device=model.device)
    cached = mode == "incremental"
    rows = []
    past = {}
    with torch.inference_mode():
        for j in range(len(output)):
            if mode == "bulk":
                # One causal pass over the whole teacher-forced history.
                tokens, keep = ids, len(output)
            else:
                # Prefill the prompt once, then append one known token per step,
                # or recompute the entire current prefix without using a cache.
                end = len(prompt) + j
                tokens = ids[:, end - 1:end] if cached and j else ids[:, :end]
                keep = 1
            result = model(input_ids=tokens, use_cache=cached, logits_to_keep=keep, **past)
            if tuple(result.logits.shape) != (1, keep, model.config.vocab_size):
                raise ValueError(f"Unexpected Transformers logits shape {tuple(result.logits.shape)}")
            # Offload each retained row immediately to keep GPU memory bounded.
            row = result.logits[0].to(device="cpu", dtype=torch.float32)
            if mode == "bulk":
                return row
            rows.append(row)
            if cached:
                cache = getattr(result, "past_key_values", None)
                if cache is None:
                    raise ValueError("Transformers returned no cache in incremental mode")
                if hasattr(cache, "get_seq_length") and cache.get_seq_length() != len(prompt) + j:
                    raise ValueError("Unexpected Transformers cache length")
                past["past_key_values"] = cache
    return torch.cat(rows, dim=0)


def build_reference(model: str, cases: list, path: Path, *, mode="bulk", dtype="bfloat16") -> dict:
    """Run this in a dedicated process with the reference GPU mapped to device 0."""
    if mode not in REFERENCE_MODES or dtype not in REFERENCE_DTYPES:
        raise ValueError(f"Invalid reference settings {mode=}, {dtype=}")
    import torch
    from transformers import Qwen3ForCausalLM

    reference, loading = Qwen3ForCausalLM.from_pretrained(
        model, local_files_only=True, use_safetensors=True, output_loading_info=True,
        torch_dtype=getattr(torch, dtype), attn_implementation="sdpa",
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise ValueError(f"Transformers checkpoint {key}: {loading[key][:5]}")
    reference.eval().to("cuda:0")
    samples = 0
    precision = torch.get_float32_matmul_precision()
    try:
        if dtype == "float32":
            torch.set_float32_matmul_precision("highest")  # Disable TF32 matmul.
        for case in cases:
            tensors = [_reference_logits(reference, prompt, output, mode=mode)
                       for prompt, output in zip(case.prompts, case.outputs, strict=True)]
            save_logits(path, case, tensors)
            samples += sum(len(t) for t in tensors)
    finally:
        if dtype == "float32":
            torch.set_float32_matmul_precision(precision)
    return dict(cases=len(cases), samples=samples, vocab_size=reference.config.vocab_size,
                mode=mode, dtype=dtype, attention="sdpa", use_cache=mode == "incremental")


def _validate(case, arrays):
    import numpy as np

    if not arrays or len(arrays) != len(case.outputs):
        raise ValueError(f"{case.name}: expected one matrix per request")
    vocab = arrays[0].shape[-1] if arrays[0].ndim == 2 else 0
    for i, (array, output) in enumerate(zip(arrays, case.outputs)):
        if not output or vocab < 2 or array.shape != (len(output), vocab) or array.dtype != np.float32:
            raise ValueError(f"{case.name} request {i}: invalid logits {array.shape} {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"{case.name} request {i}: non-finite logits")


def save_logits(path: Path, case, tensors: list[torch.Tensor]) -> None:
    """Publish all requests for one case atomically, in original request order."""
    import numpy as np

    arrays = [t.detach().cpu().float().numpy() for t in tensors]
    _validate(case, arrays)
    path.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, *arrays)
            stream.flush()
            temp.replace(path / f"{case.name}.npz")
        finally:
            temp.unlink(missing_ok=True)


def load_logits(path: Path, case) -> list[torch.Tensor]:
    import numpy as np
    import torch

    with np.load(path / f"{case.name}.npz", allow_pickle=False) as data:
        keys = [f"arr_{i}" for i in range(len(case.outputs))]
        if data.files != keys:
            raise ValueError(f"{case.name}: missing or unexpected requests")
        arrays = [data[k] for k in keys]
    _validate(case, arrays)
    return [torch.from_numpy(a) for a in arrays]


def _distribution(ref, got, target_id):
    """Temperature 1, natural logarithms. Work in log space even for unlikely tokens."""
    import torch

    log_p, log_q = ref.log_softmax(0), got.log_softmax(0)
    if not (torch.isfinite(log_p).all() and torch.isfinite(log_q).all()):
        raise ValueError("Non-finite log probabilities")
    p, q = log_p.exp(), log_q.exp()
    kl = torch.dot(p, log_p - log_q).item()
    tv = (0.5 * (p - q).abs().sum()).item()
    if not (isfinite(kl) and isfinite(tv)):
        raise ValueError("Non-finite distribution metric")
    ref_lp = log_p[target_id].item() if target_id is not None else None
    got_lp = log_q[target_id].item() if target_id is not None else None
    # Bound negligible roundoff near identical or disjoint distributions.
    return dict(kl_ref_actual=max(0., kl), total_variation=min(1., tv),
                reference_top1_probability=p.max().item(), actual_top1_probability=q.max().item(),
                target_id=target_id, reference_logprob=ref_lp, actual_logprob=got_lp,
                logprob_delta=got_lp - ref_lp if target_id is not None else None)


def verdict(cosine, relative_l2, reference_top1, actual_top1, tied_winner):
    """Apply the same acceptance rules when scoring and when reading a worker result."""
    if not (isfinite(cosine) and -1 <= cosine <= 1 and isfinite(relative_l2) and relative_l2 >= 0):
        raise ValueError("Invalid numerical metrics")
    match = reference_top1 == actual_top1
    if type(tied_winner) is not bool or (match and tied_winner):
        raise ValueError("Inconsistent tied winner")
    reasons = []
    if cosine < MIN_COSINE:
        reasons.append("cosine")
    if relative_l2 > MAX_RELATIVE_L2:
        reasons.append("relative_l2")
    numeric = not reasons
    if not match:
        reasons.append("top1_tie" if tied_winner else "top1_mismatch")
    return dict(passed=not reasons, numeric_passed=numeric, review_reasons=reasons, top1_match=match)


def compare_logits(reference: torch.Tensor, actual: torch.Tensor, *, target_id: int | None = None) -> dict:
    """Compare CPU FP64 rows. Distribution diagnostics do not change the strict verdict."""
    from numbers import Integral
    import torch

    if reference.ndim != 1 or reference.shape != actual.shape or reference.numel() < 2:
        raise ValueError("Expected equal one-dimensional vocabulary vectors")
    if target_id is not None:
        if (isinstance(target_id, bool) or not isinstance(target_id, Integral)
                or not 0 <= target_id < reference.numel()):
            raise ValueError(f"Invalid target token ID {target_id!r} for vocabulary of size {reference.numel()}")
        target_id = int(target_id)
    ref, got = (x.detach().to(device="cpu", dtype=torch.float64) for x in (reference, actual))
    ref_max, got_max = ref.abs().max().item(), got.abs().max().item()
    if not (isfinite(ref_max) and isfinite(got_max)):
        raise ValueError("Non-finite logits")
    if not ref_max or not got_max:
        raise ValueError(f"Zero-norm {'reference' if not ref_max else 'actual'} logits")
    # Normalize before squaring so tiny/large vectors retain a meaningful cosine.
    x, y = ref / ref_max, got / got_max
    cosine = torch.nn.functional.cosine_similarity(x, y, dim=0).clamp(-1, 1).item()
    error = (ref - got).abs()
    max_abs = error.max().item()
    scaled = error / max_abs if max_abs else error
    relative_l2 = max_abs / ref_max * (scaled.norm() / x.norm()).item()
    if not all(map(isfinite, (relative_l2, cosine, max_abs))):
        raise ValueError("Non-finite logits metric")
    top1, other = ref.argmax().item(), got.argmax().item()
    tied = top1 != other and (ref[other].item() == ref[top1].item() or got[top1].item() == got[other].item())
    k = min(5, ref.numel())
    a, b = ref.topk(k), got.topk(k)
    return dict(**verdict(cosine, relative_l2, top1, other, tied),
                cosine=cosine, relative_l2=relative_l2, max_abs=max_abs,
                mean_abs=scaled.mean().item() * max_abs, tied_winner=tied,
                reference_top1=top1, actual_top1=other,
                top5_overlap=len(set(a.indices.tolist()).intersection(b.indices.tolist())) / k,
                reference_margin=(a.values[0] - a.values[1]).item(),
                actual_margin=(b.values[0] - b.values[1]).item(), **_distribution(ref, got, target_id))
