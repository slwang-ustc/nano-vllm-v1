"""Optional CPU integration test with a tiny local checkpoint. Run as a separate process.

Exercises the two weight loaders, HF teacher forcing, NPZ roundtrip and the Nano
runner using the CPU attention implementation. No GPU, network or real weights.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


def _run(folder, cases, options, vocab_size, out):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from nanovllm.engine.sequence import Sequence
    from nanovllm.utils.loader import load_model
    from tests.test_qwen3_cpu import _attention, _dense_logits, _store_kv

    from .alignment import arithmetic_mode
    from .backend import _record_case, isolated_reference
    from .logits import _reference_logits, compare_logits, load_logits, save_logits
    from .report import annotate_shapes, write_comparison

    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(157)
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, max_position_embeddings=4096, vocab_size=vocab_size,
                         attention_bias=False, tie_word_embeddings=False, rope_theta=1_000_000, use_cache=False)
    config._attn_implementation = "sdpa"
    Qwen3ForCausalLM(config).bfloat16().save_pretrained(folder)
    reference = options["reference"]
    control = folder / "control"
    control.mkdir()
    if reference != "engine":
        hf = Qwen3ForCausalLM.from_pretrained(folder, torch_dtype=getattr(torch, options["reference_dtype"]),
                                             attn_implementation="sdpa", local_files_only=True).eval()
        for case in cases:
            save_logits(control, case, [_reference_logits(hf, prompt, forced, mode=reference)
                        for prompt, forced in zip(case.prompts, case.outputs, strict=True)])

    # Import-time JIT and distributed callbacks are isolated in this process.
    torch.compile = lambda fn: fn
    torch.distributed.get_rank = lambda: 0
    torch.distributed.get_world_size = lambda: 1
    sys.modules["triton.language"] = SimpleNamespace(constexpr=int)
    sys.modules["triton"] = SimpleNamespace(jit=lambda f: f, language=sys.modules["triton.language"])
    sys.modules["flash_attn"] = SimpleNamespace(flash_attn_varlen_func=_attention, flash_attn_with_kvcache=None)
    from nanovllm.layers import attention
    from nanovllm.models.qwen3 import Qwen3ForCausalLM as NanoQwen3

    attention.store_kvcache = _store_kv
    model_runner._to_cuda = lambda values, dtype=torch.int32: torch.tensor(values, dtype=dtype, device="cpu")
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    runner.rank, runner.block_size, runner.connection = 0, 256, []
    runner.enforce_eager, runner.last_bucket, runner.sampler = True, None, None
    torch.set_default_dtype(torch.bfloat16)
    runner.model = NanoQwen3(config).eval()
    load_model(runner.model, str(folder))
    torch.set_default_dtype(torch.float32)
    engine = LLM.simulated(clock=lambda: 0., advance=lambda _: None, max_num_seqs=32,
                           num_kvcache_blocks=64, max_num_batched_tokens=2048, max_model_len=4096,
                           chunked_prefill=True)
    engine.model_runner = runner
    (folder / "nano").mkdir()

    def reset_cache():
        for layer in runner.model.modules():
            if isinstance(layer, attention.Attention):
                layer.k_cache = torch.full((64, 256, 2, 8), float("nan"), dtype=torch.bfloat16)
                layer.v_cache = torch.full_like(layer.k_cache, float("nan"))

    if reference == "engine":
        reset_cache()
        isolated_reference(engine, cases, control)
    reports, cold, flags = [], {}, []
    for case in cases:
        reset_cache()
        with arithmetic_mode(options["arithmetic"]):
            report = _record_case(engine, case, False, folder / "nano", control, cold)
        reports.append(report)
        annotate_shapes([case], [report], reference)
        failures = [r for r in report["comparisons"] if not r["passed"]]
        if not failures:
            continue
        matrices = load_logits(folder / "nano", case)
        for row in failures:
            # Localize a disagreement to the model or to cache reuse.
            i, j = row["request"], row["position"]
            seq = Sequence(case.prompts[i] + case.outputs[i][:j])
            with torch.inference_mode(), arithmetic_mode(options["arithmetic"]):
                for layer in runner.model.modules():
                    if isinstance(layer, attention.Attention):
                        layer.k_cache = layer.v_cache = torch.tensor([])
                dense = _dense_logits(runner.model, seq)
            diagnostic = compare_logits(dense, matrices[i][j], target_id=case.outputs[i][j])
            flags.append(dict(case=case.name, **row, paged_vs_dense=diagnostic))

    all_rows = [row for result in reports for row in result["comparisons"]]
    meta = dict(mode="cpu-tiny-bf16", random_weights=True, seed=157, vocab_size=vocab_size,
                numerics=options, text=options["targets"] == "text")
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    report = write_comparison(out, reports, meta)
    summary = dict(**meta, cases=len(cases), by_source=report["by_source"],
                   hf_positions=sum(r["source"] == "reference" and reference != "engine" for r in all_rows),
                   cold_positions=sum(r["source"] == "cold" for r in all_rows),
                   min_cosine=min(r["cosine"] for r in all_rows),
                   max_relative_l2=max(r["relative_l2"] for r in all_rows),
                   max_abs=max(r["max_abs"] for r in all_rows), review=len(flags), flags=flags)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if flags:
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none", HF_HUB_OFFLINE="1")
    from .numerics import protocol, text_cases
    from .plan import scenarios
    from .logits import REFERENCE_DTYPES, REFERENCE_MODES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("baseline", "prefix", "chunk", "pressure", "graph", "text"))
    parser.add_argument("--model", type=Path, help="Text only: tokenizer and vocab size. Never loads model weights")
    parser.add_argument("--text-file", type=Path, help="UTF-8 corpus, one example per line")
    parser.add_argument("--target-tokens", type=int)
    parser.add_argument("--out", type=Path, help="New directory for summary.json and positions.csv")
    parser.add_argument("--reference", choices=(*REFERENCE_MODES, "engine"), default="bulk")
    parser.add_argument("--reference-dtype", choices=REFERENCE_DTYPES)
    parser.add_argument("--arithmetic", choices=("native", "aligned"), default="native")
    args = parser.parse_args()
    groups = ("prefix", "chunk", "pressure")
    if args.group:
        groups = (args.group,)
    elif args.reference != "engine":
        groups = ("baseline", *groups, "graph")
    try:
        # The tiny worker always executes eagerly, even on the graph workload.
        opts = protocol(groups[0] if groups[0] != "graph" else "baseline", reference=args.reference,
                        reference_dtype=args.reference_dtype, arithmetic=args.arithmetic)
        if args.out is not None and args.out.exists():
            parser.error("--out must be a fresh directory")
        if args.group == "text":
            cases = text_cases(args.model, args.text_file, args.target_tokens)
            vocab_size = json.loads((args.model / "config.json").read_text())["vocab_size"]
        else:
            if any(v is not None for v in (args.model, args.text_file, args.target_tokens)):
                parser.error("Corpus and tokenizer options require --group text")
            cases = [case for group in groups for case in scenarios(group)]
            vocab_size = 10001
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    import torch

    with ExitStack() as stack:
        for attr, value in (("is_available", False), ("device_count", 0)):
            stack.enter_context(patch.object(torch.cuda, attr, return_value=value))
        stack.enter_context(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CPU only")))
        _run(Path(stack.enter_context(TemporaryDirectory())), cases, opts, vocab_size, args.out)
