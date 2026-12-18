"""Stage-by-stage P0 checks for physical GPUs 0–3. Defaults to a CPU-only plan."""
import argparse
import json
from pathlib import Path
import signal
import subprocess

from .logits import REFERENCE_DTYPES, REFERENCE_MODES
from .plan import GROUPS, STAGES, describe, offline_check


def _stop(signum, frame):
    # Unwind the launcher so it can stop its isolated child process group.
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("plan", help="List stages and cases without querying devices")
    check = commands.add_parser("check", help="Validate test fixtures with the real CPU scheduler")
    check.add_argument("--group", choices=(*GROUPS, "text"))
    check.add_argument("--isolated", action="store_true", help="Replay each request alone with a full budget")
    check.add_argument("--model", help="Optionally inspect this checkpoint on CPU")
    status = commands.add_parser("status", help="Read an experiment's progress without CUDA")
    status.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare", help="Re-score two saved phase directories on CPU")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--out", type=Path, help="New directory for summary.json and positions.csv")
    run = commands.add_parser("run", help="Use GPUs for exactly one stage")
    run.add_argument("stage", choices=STAGES)
    run.add_argument("--model", help="Local BF16 Qwen3 directory (except for probe)")
    run.add_argument("--gpus", required=True, help="Physical indices, e.g. 0 or 0,1 or 0,1,2,3")
    run.add_argument("--out", required=True, type=Path, help="New result directory, one per stage")
    run.add_argument("--memory-fraction", type=float)
    run.add_argument("--timeout", type=int, default=1200, help="Seconds per child process")
    run.add_argument("--resume", action="store_true", help="Verify and reuse successful phases")
    run.add_argument("--reference", choices=(*REFERENCE_MODES, "engine"),
                     help="HF bulk (default), incremental, uncached prefix, or isolated engine requests")
    run.add_argument("--reference-dtype", choices=REFERENCE_DTYPES, help="HF precision (default: bfloat16)")
    run.add_argument("--arithmetic", choices=("native", "aligned"), help="Test worker arithmetic (default: native)")
    for command in (check, run):
        command.add_argument("--text-file", type=Path, help="UTF-8 corpus, one example per line for text")
        command.add_argument("--target-tokens", type=int, help="Maximum held-out tokens per line (default: 8)")
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        result = [describe(stage) for stage in STAGES]
    elif args.command == "check":
        try:
            result = offline_check(args.group, model=args.model, text_file=args.text_file,
                                   target_tokens=args.target_tokens, isolated=args.isolated)
            if args.model:
                from .preflight import inspect_model
                result["model"] = inspect_model(args.model)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.command == "compare":
        from .offline import compare_saved
        from .report import write_comparison
        try:
            meta, rows = compare_saved(args.reference, args.candidate)
            if args.out:
                if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.reference, args.candidate)):
                    raise ValueError("Keep the report outside both input phase directories")
                args.out.mkdir(parents=True, exist_ok=False)
            result = write_comparison(args.out, rows, meta)
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
    elif args.command == "status":
        result = json.loads((args.out / "status.json").read_text())
    else:
        from .execute import execute
        if not args.model and args.stage != "probe":
            parser.error("--model is required for model stages")
        try:
            indices = [int(i) for i in args.gpus.split(",")]
            result = execute(args.stage, args.model, indices, args.memory_fraction,
                             args.out, args.resume, args.timeout, reference=args.reference,
                             reference_dtype=args.reference_dtype, arithmetic=args.arithmetic,
                             text_file=args.text_file, target_tokens=args.target_tokens)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    if ((args.command == "run" and result["status"] != "passed")
            or (args.command == "compare" and result["review"])):
        raise SystemExit(1)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    main()
