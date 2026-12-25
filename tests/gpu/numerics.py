"""Comparison protocols shared by the CLI, workers and CPU test fixtures."""
from pathlib import Path

from .cases import Case
from .logits import MAX_RELATIVE_L2, MIN_COSINE, REFERENCE_DTYPES, REFERENCE_MODES


def protocol(stage, *, reference=None, reference_dtype=None, arithmetic=None):
    """Reject incompatible options before doing any device discovery."""
    if stage not in ("baseline", "prefix", "chunk", "pressure", "large", "text"):
        if any(v is not None for v in (reference, reference_dtype, arithmetic)):
            raise ValueError(f"{stage} uses a fixed protocol and does not accept numerical overrides")
        reference = {"tp": "single", "graph": "eager"}.get(stage)
    else:
        reference = reference or "bulk"
        if reference not in (*REFERENCE_MODES, "engine"):
            raise ValueError(f"Unknown reference {reference!r}")
        if reference == "engine" and stage not in ("prefix", "chunk", "pressure", "large"):
            raise ValueError("Independent engine controls require prefix, chunk, pressure or large")

    if reference in REFERENCE_MODES:
        reference_dtype = reference_dtype or "bfloat16"
        if reference_dtype not in REFERENCE_DTYPES or arithmetic not in (None, "native", "aligned"):
            raise ValueError("Invalid reference dtype or arithmetic")
    elif reference_dtype is not None or arithmetic not in (None, "native"):
        raise ValueError("Reference dtype and aligned arithmetic require a Transformers reference")
    return dict(reference=reference, reference_dtype=reference_dtype, arithmetic=arithmetic or "native",
                targets="text" if stage == "text" else "synthetic", temperature=1.0,
                min_cosine=MIN_COSINE, max_relative_l2=MAX_RELATIVE_L2)


def text_cases(model, filename, target_tokens=None):
    """Treat each non-blank UTF-8 line as an independent prompt and held-out suffix."""
    if not model or not filename:
        raise ValueError("The text stage requires --model and --text-file")
    target_tokens = 8 if target_tokens is None else target_tokens
    if not 1 <= target_tokens <= 255:
        raise ValueError("Expected --target-tokens in [1, 255] for the 256-step replay limit")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    cases = []
    with Path(filename).open(encoding="utf-8") as lines:
        for line_no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            ids = tokenizer.encode(line.rstrip("\r\n"), add_special_tokens=False).ids
            split = max(1, len(ids) - target_tokens)
            if len(ids) < 2 or split > 2048:
                raise ValueError(f"Line {line_no}: need at least 2 tokens and a prompt of at most 2048 tokens")
            cases.append(Case(f"text-{line_no:04d}", [ids[:split]], [ids[split:]], max_seqs=1, chunked=True))
    if not cases:
        raise ValueError("The text file contains no usable lines")
    return cases


def controls(case):
    """One fresh, unchunked request per original row, with identical targets."""
    for i, (prompt, tokens) in enumerate(zip(case.prompts, case.outputs, strict=True)):
        yield Case(f"isolated-{case.name}-{i}", [prompt], [tokens],
                   budget=len(prompt) + len(tokens), max_seqs=1)
