"""Online benchmark configuration. Expand and validate every point before loading a model."""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys

from .metrics import protect_input_config
from .workload import add_length_args, validate_lengths

# Scalar defaults are installed after resolving CLI vs file vs list options.
AXES = {
    "request_rate": (float, 8.0),
    "max_num_batched_tokens": (int, None),
    "max_num_seqs": (int, 2048),
    "random_input_len": (int, None),
    "random_output_len": (int, None),
    "tensor_parallel_size": (int, 1),
    "num_kvcache_blocks": (int, None),
    "gpu_memory_utilization": (float, None),
}


def _parser(offline):
    title = "Offline LLM.generate benchmark" if offline else "In-process serving benchmark"
    parser = argparse.ArgumentParser(description=title, allow_abbrev=False)
    parser.set_defaults(offline=offline)
    boolean = argparse.BooleanOptionalAction
    parser.add_argument("--config", help="JSON or YAML object of CLI options. CLI overrides file values.")
    parser.add_argument("--simulate", action=boolean, default=False, help="Use the CPU scheduler with virtual time.")
    parser.add_argument("--model", help="Local model directory for real inference.")
    parser.add_argument("--num-requests", type=int, default=256)
    if not offline:
        parser.add_argument("--request-rate", type=float, help="Poisson requests/s. 0 and inf mean burst. Default 8.")
    parser.add_argument("--warmup-requests", type=int, default=50, help="0 skips request warmup, not model profiling.")
    parser.add_argument("--seed", type=int, default=100)
    add_length_args(parser)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-num-batched-tokens", type=int,
                        help="Must cover max-num-seqs and, without chunking, max-model-len. "
                             "An omitted budget grows to meet these limits.")
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--num-kvcache-blocks", type=int, help="Simulated KV capacity in blocks (default 4096).")
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, help="Real inference only. Default 0.9.")
    for name in ("enforce-eager", "chunked-prefill", "dynamic-chunked-prefill", "adaptive-batching"):
        parser.add_argument("--" + name, action=boolean)
    if not offline:
        parser.add_argument("--record-steps", action=boolean, default=False)
    parser.add_argument("--slo-ttft-ms", type=float)
    parser.add_argument("--slo-tpot-ms", type=float)
    parser.add_argument("--slo-e2e-ms", "--slo-latency-ms", type=float)
    parser.add_argument("--gpu-monitor-interval", type=float, default=0, help="Seconds between GPU probes (0 disables).")
    parser.add_argument("--json-output", help="New single report path. For a dry run, pass explicitly to save a plan.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing the selected JSON output (CLI only).")
    matrix = parser.add_argument_group("parameter sweeps and scheduling comparisons")
    matrix.add_argument("--ablation", choices=["scheduling"], help="Static, adaptive, dynamic and both, all with chunking.")
    for key, (kind, _) in AXES.items():
        if offline and key == "request_rate":
            continue
        flag = "--" + key.replace("_", "-") + "-list"
        aliases = [flag.replace("random-", "")] if key.startswith("random_") else []
        matrix.add_argument(flag, *aliases, nargs="+", type=kind, metavar="N")
    matrix.add_argument("--repeat", type=int, default=1)
    matrix.add_argument("--output-dir", help="Matrix output directory. A new timestamped directory is the default.")
    matrix.add_argument("--dry-run", action="store_true", help="Print the expanded plan without creating an engine.")
    matrix.add_argument("--resume", action="store_true", help="Reuse matching completed trials in --output-dir.")
    matrix.add_argument("--continue-on-error", action=boolean, default=False)
    if offline:
        parser.set_defaults(request_rate=0.0, record_steps=False, seed=0, max_model_len=4096,
                            model=str(Path.home() / "huggingface/Qwen3-0.6B"), warmup_requests=1)
    return parser


def _from_file(parser, path, argv):
    """Use argparse for both sources so flags, aliases and numeric types stay consistent."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("YAML configuration needs PyYAML. JSON requires no extra packages.") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(str(exc)) from exc
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected an object of command-line options")
    actions = parser._option_string_actions
    cli_only = {"config", "help", "resume", "dry_run", "overwrite"}
    explicit = {actions[k].dest for x in argv if (k := x.split("=", 1)[0]) in actions}
    tokens, seen = [], set()
    for key, value in data.items():
        flag = "--" + str(key).replace("_", "-")
        action = actions.get(flag)
        if action is None or action.dest in cli_only or flag.startswith("--no-"):
            raise ValueError(f"Unknown or CLI-only configuration key: {key}")
        dest = action.dest
        if dest in seen:
            raise ValueError(f"Duplicate configuration option: {key}")
        seen.add(dest)
        # A scalar override replaces a list for the same axis and vice versa.
        base = dest.removesuffix("_list")
        if dest in explicit or (base in AXES and explicit.intersection((base, base + "_list"))):
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
            tokens.append(flag if value else "--no-" + flag[2:])
        elif action.nargs == "+":
            if not isinstance(value, list) or not value or any(str(x).startswith("--") for x in value):
                raise ValueError(f"{key} must be a nonempty list of values")
            tokens.extend([flag, *map(str, value)])
        else:
            if value is None or isinstance(value, (dict, list, bool)):
                raise ValueError(f"{key} must be a scalar")
            tokens.append(f"{flag}={value}")
    return tokens


def _validate(a):
    if a.simulate:
        if a.tensor_parallel_size != 1 or a.gpu_monitor_interval or a.gpu_memory_utilization is not None:
            raise ValueError("TP, GPU memory settings and GPU monitoring require real inference")
        if a.num_kvcache_blocks is None:
            a.num_kvcache_blocks = 4096
        if a.num_kvcache_blocks <= 0:
            raise ValueError("--num-kvcache-blocks must be positive")
    else:
        if not a.dry_run and not a.model:
            raise ValueError("Real inference requires --model. Use --simulate for CPU scheduling.")
        if a.num_kvcache_blocks is not None:
            raise ValueError("--num-kvcache-blocks is for simulation only")
        if a.gpu_memory_utilization is None:
            a.gpu_memory_utilization = 0.9
        if not 0 < a.gpu_memory_utilization <= 1:
            raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    # Resolve each matrix point independently. Dry runs have no engine or model metadata.
    a.chunked_prefill = a.chunked_prefill or a.dynamic_chunked_prefill or bool(a.ablation)
    if a.max_num_batched_tokens is None:
        a.max_num_batched_tokens = max(16384 if a.offline else 2048, a.max_num_seqs,
                                       0 if a.chunked_prefill else a.max_model_len)
    if min(a.num_requests, a.max_num_seqs, a.max_num_batched_tokens) < 1 or a.max_model_len < 2:
        raise ValueError("Request counts and budgets must be positive and --max-model-len >= 2")
    if a.max_num_batched_tokens < a.max_num_seqs:
        raise ValueError(f"--max-num-batched-tokens ({a.max_num_batched_tokens}) must be >= "
                         f"--max-num-seqs ({a.max_num_seqs})")
    if not a.chunked_prefill and a.max_num_batched_tokens < a.max_model_len:
        raise ValueError(f"--max-num-batched-tokens ({a.max_num_batched_tokens}) must be >= "
                         f"--max-model-len ({a.max_model_len}) without --chunked-prefill")
    if not 1 <= a.tensor_parallel_size <= 8:
        raise ValueError("--tensor-parallel-size must be in [1,8]")
    if a.request_rate < 0 or not math.isfinite(a.request_rate):
        raise ValueError("--request-rate must be nonnegative or inf")
    if a.warmup_requests < 0 or a.seed < 0 or a.seed + a.repeat > 2**63:
        raise ValueError("Use a nonnegative warmup count and seeds in [0, 2^63)")
    for value in (a.slo_ttft_ms, a.slo_tpot_ms, a.slo_e2e_ms, a.gpu_monitor_interval):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("SLO limits and GPU sampling interval must be finite and nonnegative")
    if a.offline and not a.length_mix:
        for side in ("input", "output"):
            keys = (f"{side}_len_distribution", f"random_{side}_len", f"min_{side}_len", f"max_{side}_len")
            if all(getattr(a, name) is None for name in keys):
                setattr(a, keys[0], "uniform")
                setattr(a, keys[2], 100)
                setattr(a, keys[3], 1024)
    validate_lengths(a)


def points(args):
    for combination in product(*args.sweep.values()):
        case = argparse.Namespace(**vars(args))
        vars(case).update(zip(args.sweep, combination))
        _validate(case)
        yield case


def _validate_output(args):
    if not args.json_output:
        if args.overwrite:
            raise ValueError("--overwrite requires --json-output")
        return
    target = Path(args.json_output)
    protect_input_config(target, args.config)
    if target.is_dir():
        raise ValueError(f"Expected an output file, got a directory: {target}")
    if (target.exists() or target.is_symlink()) and not args.overwrite:
        raise ValueError(f"Output already exists: {target}. Choose a new path or use --overwrite.")


def parse_args(argv=None, *, offline=False):
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = _parser(offline)
    preliminary = parser.parse_args(raw)
    try:
        args = parser.parse_args(_from_file(parser, preliminary.config, raw) + raw) if preliminary.config else preliminary
        if args.dry_run:
            # A config's json_output belongs to measurements. Only an explicit
            # command-line path opts in to writing a preview.
            args.json_output = preliminary.json_output
        _validate_output(args)
        args.sweep = {}
        for name, (_, default) in AXES.items():
            values = vars(args).pop(name + "_list", None)
            scalar = getattr(args, name)
            if values is not None and scalar is not None:
                raise ValueError(f"Choose either {name} or {name}_list")
            if scalar is None:
                scalar = 512 if offline and name == "max_num_seqs" else default
            if name == "request_rate":
                scalar = 0.0 if scalar == math.inf else scalar
                if values is not None:
                    values = [0.0 if v == math.inf else v for v in values]
            setattr(args, name, scalar)
            if values is not None:
                args.sweep[name] = list(dict.fromkeys(values))
        if args.ablation and (args.adaptive_batching is not None or args.dynamic_chunked_prefill is not None
                              or args.chunked_prefill is False):
            raise ValueError("--ablation scheduling controls both policy flags and requires chunking")
        for name in ("chunked_prefill", "enforce_eager", "adaptive_batching", "dynamic_chunked_prefill"):
            setattr(args, name, bool(getattr(args, name)))
        if args.repeat < 1:
            raise ValueError("--repeat must be positive")
        if args.resume and (not args.output_dir or args.dry_run):
            raise ValueError("--resume needs an existing --output-dir and cannot be used with --dry-run")
        args.matrix = bool(args.sweep or args.ablation or args.repeat > 1 or args.output_dir)
        if args.matrix and args.json_output and not args.dry_run:
            raise ValueError("Use --output-dir instead of --json-output for a matrix")
        if args.matrix:
            for _ in points(args):
                pass  # Reject an invalid matrix before running even the first trial.
        else:
            _validate(args)
        return args
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def main(argv=None, *, offline=False):
    from .metrics import print_report, write_report
    from .runner import benchmark
    from .sweep import make_plan, run_matrix, show_plan

    args = parse_args(argv, offline=offline)
    if args.dry_run:
        plan = make_plan(args)
        show_plan(plan)
        if args.json_output:
            write_report(args.json_output, plan, overwrite=args.overwrite, config=args.config)
    elif args.matrix:
        result = run_matrix(args, make_plan(args))
        if result["failed_runs"] or any(g["fingerprint_mismatches"] or g["resource_mismatches"]
                                        or g["mixed_resources"] for g in result["groups"]):
            raise SystemExit(1)
    else:
        result = benchmark(args)
        print_report(result)
        if args.json_output:
            write_report(args.json_output, result, overwrite=args.overwrite, config=args.config)
