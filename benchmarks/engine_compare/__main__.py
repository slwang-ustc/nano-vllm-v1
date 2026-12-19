"""Compare a local upstream checkout with this checkout using one interpreter."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .charts import CHART_LANGUAGES
from .run import collect, preflight, run
from .workloads import SEEDS, SUITES, pilot, round_cases


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Generate and validate requests on CPU")
    trial = commands.add_parser("run", help="Calibrate and run four pairs on one GPU")
    for cmd in (plan, trial):
        cmd.add_argument("--suite", choices=SUITES, default="standard",
                         help="Run D1/D2/S1/S2 or independently calibrate and measure S3")
        cmd.add_argument("--baseline-repo", required=True, type=Path, help="Original Nano-vLLM Git checkout")
        cmd.add_argument("--model", required=cmd is trial, type=Path, help="Dense BF16 Qwen3 directory")
    plan.add_argument("--preview-rate", type=float, default=8, help="Illustrative Poisson rate for CPU validation")
    trial.add_argument("--gpu", required=True, type=int, choices=range(4), help="Idle physical GPU index")
    trial.add_argument("--output-dir", required=True, type=Path, help="New directory for measurements")
    trial.add_argument("--pilot-only", action="store_true", help="Stop after the two calibration runs")
    trial.add_argument("--resume", action="store_true", help="Reuse intact completed pairs with the same manifest")
    report = commands.add_parser("report", help="Verify and re-aggregate completed pairs on CPU")
    report.add_argument("--input-dir", required=True, type=Path)
    report.add_argument("--output-dir", required=True, type=Path)
    for cmd in (trial, report):
        cmd.add_argument("--chart-language", choices=CHART_LANGUAGES, default="zh-CN",
                         help="SVG labels (default: zh-CN). English filenames end in -en.svg.")
    args = parser.parse_args(argv)
    if args.command == "plan":
        manifest = preflight(args.baseline_repo, args.model, args.suite)
        phases = [pilot(args.suite), *(round_cases(seed, args.preview_rate, args.suite) for seed in SEEDS)]
        manifest["preview"] = [
            [dict({k: v for k, v in c.items() if k != "requests"},
                  prompt_tokens=sum(len(r["prompt"]) for r in c["requests"]),
                  output_tokens=sum(r["output_len"] for r in c["requests"])) for c in phase]
            for phase in phases]
        print(json.dumps(manifest, indent=2))
    elif args.command == "run":
        run(args)
    else:
        from .report import build_report
        build_report(collect(args.input_dir.resolve()), args.output_dir, chart_language=args.chart_language)


if __name__ == "__main__":
    main()
