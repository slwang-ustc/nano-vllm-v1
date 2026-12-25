"""Run CPU comparisons against the pinned pre-refactor scheduler."""
import argparse
import json

from .reference import BASE
from .scheduler import REPLAY_CASES, run_comparisons
from .state_checks import run_state_checks


# Fast push/PR coverage and the original audit sizes. Always exercise the
# partial-block exception even when running just the short static sweep.
SIZES = {
    "static": (128, 10_000),
    "staggered": (64, 20_000),
    "replay": (64, len(REPLAY_CASES)),
    "state": (64, 12_000),
    "runner": (12, 800),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SIZES, help="Select one suite (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run all workloads in the selected suites")
    mode.add_argument("--seed", type=int, help="Run a single case (default suite: static)")
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Assertions are required. Disable -O and PYTHONOPTIMIZE.")
    if args.seed is not None:
        args.suite = args.suite or "static"
        if args.suite == "runner":
            parser.error("The runner uses a continuous stream. Use --suite runner --full.")
        if not 0 <= args.seed < SIZES[args.suite][1]:
            parser.error(f"Expected a seed in [0, {SIZES[args.suite][1]}) for {args.suite}")

    print(f"CPU differential tests against {BASE}", flush=True)
    for name in ([args.suite] if args.suite else SIZES):
        count = SIZES[name][int(args.full)]
        if name == "runner":
            from .runner import run_runner_checks
            result = run_runner_checks(count)
        else:
            seeds = range(count)
            if args.seed is not None:
                seeds = range(args.seed, args.seed + 1)
            elif name == "static" and not args.full:
                seeds = [*seeds, 7944]
            count = len(seeds)
            result = run_state_checks(seeds) if name == "state" else run_comparisons(name, seeds)
        # Config rejections are additional checks. Every case still produces a trace.
        rejected = result.pop("rejected_config", 0)
        print(json.dumps(dict(suite=name, cases=count, rejected_config=rejected, results=result),
                         sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
