"""Expand, execute and resume comparable trials, with one live engine at a time."""
from argparse import Namespace
from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cli import AXES, points
from .comparison import compact, summarize_runs
from .metrics import write_report
from .runner import engine_session, run_workload
from .workload import build_workload, workload_fingerprint


POLICIES = ("static", "adaptive", "dynamic", "both")
# Changing any of these needs fresh memory profiling or different graph buckets.
HARD_LIMITS = ("model", "tensor_parallel_size", "gpu_memory_utilization", "enforce_eager",
               "max_model_len", "max_num_seqs", "max_num_batched_tokens", "num_kvcache_blocks")
CONTROLS = {"matrix", "sweep", "config", "repeat", "ablation", "output_dir", "json_output",
            "continue_on_error", "resume", "dry_run", "overwrite"}


def make_plan(args):
    """Build only scalar configurations. No engine, token generation or GPU calls."""
    runs = []
    for point, case in enumerate(points(args), 1):
        base = {k: v for k, v in vars(case).items() if k not in CONTROLS}
        policies = POLICIES if args.ablation else ("single",)
        for i in range(args.repeat):
            offset = i % len(policies)
            for policy in policies[offset:] + policies[:offset]:
                config = dict(base, seed=case.seed + i)
                if args.ablation:
                    config.update(chunked_prefill=True, adaptive_batching=policy in ("adaptive", "both"),
                                  dynamic_chunked_prefill=policy in ("dynamic", "both"))
                runs.append(dict(run_id=f"p{point:04d}-r{i+1:03d}-{policy}", point=point, repeat=i+1,
                                 policy=policy, seed=config["seed"], config=config))
    # Previous plans lack same-step sharing (v1) or runtime compatibility checks (v2).
    return dict(version=3, mode="simulation" if args.simulate else "inference", ablation=args.ablation,
                total_runs=len(runs), runs=runs)


def show_plan(plan):
    print(f"DRY RUN | {plan['mode']} | {plan['total_runs']} trials | no engine will be started")
    for run in plan["runs"]:
        print(run["run_id"], json.dumps(run["config"], ensure_ascii=False, allow_nan=False, sort_keys=True))


def _file(folder, trial):
    return folder / "runs" / (trial["run_id"] + ".json")


def _identity(trial):
    return {k: v for k, v in trial.items() if k != "config"}


def _digest(report):
    # Protect all fields (including traces and metrics) against stale or partial edits.
    payload = json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return sha256(payload.encode()).hexdigest()


def _read_success(folder, trial, mode):
    """Do not resume from partial, mismatched or failed results."""
    path = _file(folder, trial)
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["trial"] != _identity(trial) or report["status"] != "ok"
                or report["config"] != trial["config"] or report["mode"] != mode):
            return None
        if report.pop("report_sha256") != _digest(report):
            return None
        requests = build_workload(Namespace(**trial["config"]))
        if report["workload_fingerprint"] != workload_fingerprint(requests):
            return None
        compact(report)
    except (KeyError, ValueError, TypeError):
        return None
    return report


def _failed(folder, trial, error, report=None):
    if report is None:
        report = dict(trial=_identity(trial), config=trial["config"])
    # Keep a completed measurement for diagnosis, but never resume or pair it.
    report.pop("report_sha256", None)
    report.update(status="failed", error=error)
    write_report(_file(folder, trial), report)


def _execute_group(folder, trials):
    """An error ends this engine's lifetime. The parent can restart with the next trial."""
    trial = trials[0]
    published = None
    try:
        with engine_session(Namespace(**trial["config"])) as (engine, clock, wait):
            for trial in trials:
                published = None
                print(f"Running {trial['run_id']} seed={trial['seed']}", flush=True)
                report = run_workload(engine, Namespace(**trial["config"]), clock, wait)
                report.update(trial=_identity(trial), status="ok")
                report["report_sha256"] = _digest(report)
                write_report(_file(folder, trial), report)
                published = report
                del report
    except Exception as exc:
        _failed(folder, trial, f"{type(exc).__name__}: {exc}", published)


def _execute_real(folder, trials):
    worker = get_context("spawn").Process(target=_execute_group, args=(folder, trials))
    worker.start()
    try:
        worker.join()
        if worker.exitcode:
            # A crash can interrupt a trial or occur after the last report was
            # published. Only the latter has a validated measurement to retain.
            for trial in trials:
                report = _read_success(folder, trial, "inference")
                if report is None:
                    break
            _failed(folder, trial, f"Inference process exited with code {worker.exitcode}", report)
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=10)
            if worker.is_alive():
                worker.kill()
                worker.join()
        worker.close()


def _csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _axes(trial):
    return {k: trial["config"][k] for k in AXES}


def _row(trial, report, mode):
    row = {**_identity(trial), "mode": mode, **_axes(trial), "status": report["status"],
           "error": report.get("error"), "workload_fingerprint": report.get("workload_fingerprint")}
    if row["status"] == "ok":
        row.update(compact(report))
        row["profiles"] = [
            {**_identity(trial), "mode": mode, "profile": profile, "requests": stats["completed_requests"],
             "output_tokens_per_s": stats["output_tokens_per_s"], "ttft_p95_ms": stats["ttft_ms"]["p95"],
             "tpot_p95_ms": stats["tpot_ms"]["p95"], "latency_p95_ms": stats["latency_ms"]["p95"],
             "slo_attainment": stats["slo_attainment"]}
            for profile, stats in report["profiles"].items()
        ]
    return row


def _summarize(folder, plan, completed):
    rows = [completed[t["run_id"]] for t in plan["runs"] if t["run_id"] in completed]
    profiles = [profile for row in rows for profile in row.pop("profiles", [])]
    axes = {t["point"]: _axes(t) for t in plan["runs"]}
    groups = [{"mode": plan["mode"], **axes[r["point"]], **r} for r in summarize_runs(rows)]
    result = dict(mode=plan["mode"], total_runs=plan["total_runs"], completed_runs=len(rows),
                  failed_runs=sum(r["status"] == "failed" for r in rows), groups=groups)
    write_report(folder / "summary.json", result)
    _csv(folder / "runs.csv", rows)
    _csv(folder / "profiles.csv", profiles)
    _csv(folder / "summary.csv", groups)
    return result


def _print_comparison(result):
    def render(value):
        return "-" if value is None else f"{value:.2f}"

    if result["mode"] == "simulation":
        print("CPU SIMULATION | virtual time only, no hardware measurements")
    print("point  policy    valid  pairs   out tok/s    delta %  TTFT p95 ms   TPOT p95 ms")
    for row in result["groups"]:
        print(f"{row['point']:>5}  {row['policy']:<8}  {row['valid_runs']:>4}  {row['paired_runs']:>5}"
              f"  {render(row['output_tokens_per_s_median']):>10}"
              f"  {render(row['output_tokens_per_s_delta_pct_median']):>9}"
              f"  {render(row['ttft_p95_ms_median']):>11}  {render(row['tpot_p95_ms_median']):>12}")
    if any(row["mixed_resources"] or row["resource_mismatches"] for row in result["groups"]):
        print("Runtime limits or environment changed. Check runs.csv and rerun in a fresh output directory.")


def run_matrix(args, plan):
    if args.dry_run:
        raise ValueError("A dry run cannot execute trials")
    folder = Path(args.output_dir or datetime.now().strftime("benchmarks/results/%Y%m%d-%H%M%S-%f"))
    manifest = folder / "plan.json"
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("Resume requires the same plan.json and effective settings")
        if args.config:
            # A resume rewrites summary tables and regenerates invalid trial files.
            outputs = [folder / name for name in ("summary.json", "summary.csv", "runs.csv", "profiles.csv")]
            outputs.extend(_file(folder, trial) for trial in plan["runs"])
            if any(path.exists() and path.samefile(args.config) for path in outputs):
                raise ValueError("The matrix would replace its input configuration")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f"Output directory is not empty: {folder}. Use --resume or a new directory.")
        write_report(manifest, plan, overwrite=False)

    groups = defaultdict(list)
    completed = {}
    for trial in plan["runs"]:
        previous = _read_success(folder, trial, plan["mode"]) if args.resume else None
        if previous:
            completed[trial["run_id"]] = _row(trial, previous, plan["mode"])
        else:
            key = tuple(trial["config"][k] for k in HARD_LIMITS)
            groups[key].append(trial)
    print(f"{plan['mode']} | {len(completed)} reused / {plan['total_runs']} trials | {folder}", flush=True)
    execute = _execute_group if args.simulate else _execute_real
    stop = False
    for trials in groups.values():
        pending = trials
        while pending:
            execute(folder, pending)
            for i, trial in enumerate(pending):
                report = json.loads(_file(folder, trial).read_text(encoding="utf-8"))
                completed[trial["run_id"]] = _row(trial, report, plan["mode"])
                if report["status"] == "failed":
                    print(f"Failed {trial['run_id']}  {report['error']}", flush=True)
                    stop = not args.continue_on_error
                    pending = [] if stop else pending[i + 1:]
                    break
                del report
            else:
                pending = []
        if stop:
            break
    result = _summarize(folder, plan, completed)
    _print_comparison(result)
    print(f"{len(completed)} finished, {result['failed_runs']} failed. Results in {folder / 'summary.csv'}")
    return result
