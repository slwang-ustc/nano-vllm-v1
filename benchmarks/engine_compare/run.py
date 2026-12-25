"""Run a frozen set of workloads in isolated processes on one explicitly selected GPU."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile, TemporaryDirectory

from tests.gpu.execute import _check_port, _terminate
from tests.gpu.preflight import inspect_model, select_devices
from .workloads import ORDER, SEEDS, SUITES, pilot, round_cases


ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("worker.py").resolve()
RESULTS = ROOT / "benchmarks" / "results"
ENV = dict(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="2")


def read(path):
    return json.loads(path.read_bytes())


def _publish(path, text):
    # No partially written markers, even if a run stops between the two engines.
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp.flush()
        os.link(tmp.name, path)


def write(path, data):
    _publish(path, json.dumps(data, allow_nan=False, sort_keys=True) + "\n")


def _digest(root, paths):
    digest = sha256()
    for p in sorted(paths):
        digest.update(p.relative_to(root).as_posix().encode())
        digest.update(sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def _source(repo):
    if not (repo / "nanovllm" / "__init__.py").is_file():
        raise ValueError(f"Expected a Nano-vLLM checkout at {repo}")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return dict(repo=str(repo), commit=commit, sha256=_digest(repo, (repo / "nanovllm").rglob("*.py")))


def _tools_digest():
    tools = [*WORKER.parent.glob("*.py"), ROOT / "benchmarks/workload.py", ROOT / "benchmarks/cli.py",
             ROOT / "tests/gpu/preflight.py", ROOT / "tests/gpu/execute.py"]
    return _digest(ROOT, tools)


def _check_inputs(manifest, engine):
    source = manifest["engines"][engine]
    if (_source(Path(source["repo"])) != source or _tools_digest() != manifest["tool_sha256"]
            or inspect_model(manifest["model"]["model"]) != manifest["model"]):
        raise ValueError("Engine, tool or checkpoint changed during the run")


def preflight(baseline, model, suite="standard"):
    baseline = baseline.resolve(strict=True)
    if baseline == ROOT or (baseline / "nanovllm").resolve() == (ROOT / "nanovllm").resolve():
        raise ValueError("Choose a separate original Nano-vLLM checkout")
    engines = {"A": _source(baseline), "B": _source(ROOT)}
    count, fraction, limit = SUITES[suite]
    manifest = dict(engines=engines, tool_sha256=_tools_digest(), order=list(ORDER), seeds=list(SEEDS),
                    suite=suite, burst_requests=count, rate_fraction=fraction, max_num_seqs=limit)
    if model is not None:
        model = model.resolve(strict=True)
        info = inspect_model(str(model))
        if info["max_position_embeddings"] < 4096 or info["tie_word_embeddings"] or info["vocab_size"] <= 10000:
            raise ValueError("Expected a dense Qwen3 checkpoint with separate lm_head and 4096 context")
        env = dict(os.environ, **ENV, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none")
        checks = [json.loads(subprocess.check_output(
            [sys.executable, "-I", "-B", str(WORKER), "--check", name, e["repo"], str(model), str(limit)],
            env=env, text=True, timeout=120)) for name, e in engines.items()]
        if checks[0] != checks[1]:
            raise RuntimeError("Different model configuration or runtime in isolated CPU checks")
        manifest.update(model=info, runtime=checks[0], executable=sys.executable, env=ENV,
                        overrides={k: os.getenv(k) for k in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE",
                                                            "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")})
    return manifest


def _idle(index):
    device, = select_devices([index])
    fields = ("gpu_recovery_action", "ecc.errors.uncorrected.volatile.total",
              "ecc.errors.uncorrected.aggregate.total", "remapped_rows.pending", "remapped_rows.failure")
    line = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=" + ",".join(fields),
                                    "--format=csv,noheader,nounits"], text=True, timeout=10)
    health = [v.strip() for v in line.split(",")]
    if health != ["None", "0", "0", "No", "No"]:
        raise RuntimeError(f"Expected a healthy GPU with ECC reporting, received {health}")
    _check_port()
    return dict(**device, health=dict(zip(fields, health)))


def _identity(device):
    return {key: device[key] for key in ("uuid", "index", "name", "driver_version", "memory_total_mib")}


def _launch(directory, gpu):
    env = dict(os.environ, **ENV, CUDA_VISIBLE_DEVICES=gpu["uuid"])
    with (directory / "process.log").open("x") as log:
        proc = subprocess.Popen([sys.executable, "-I", "-B", str(WORKER), "job.json"], cwd=directory,
                                env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            status = proc.wait(timeout=1200)
        except BaseException:
            _terminate(proc)
            raise
    if status:
        raise RuntimeError(f"Worker exited with {status}, see {directory / 'process.log'}")


def _pair(folder, manifest, cases, order, limit):
    gpu = manifest["gpu"]
    workload = folder / "workload.json"
    write(workload, cases)
    for engine in order:
        directory = folder / engine
        directory.mkdir()
        _check_inputs(manifest, engine)
        before = _idle(gpu["index"])
        write(directory / "before.json", before)
        if _identity(before) != gpu:
            raise RuntimeError("Device changed before launch")
        write(directory / "job.json", dict(engine=engine, repo=manifest["engines"][engine]["repo"],
                                           model=manifest["model"]["model"], uuid=gpu["uuid"],
                                           max_num_seqs=manifest["max_num_seqs"],
                                           kv_blocks=limit, workload_path=str(workload)))
        print(time.strftime("%F %T"), directory, flush=True)
        _launch(directory, gpu)
        time.sleep(3)  # Allow the last utilization sample to expire.
        after = _idle(gpu["index"])
        write(directory / "after.json", after)
        _check_inputs(manifest, engine)
        if _identity(after) != gpu:
            raise RuntimeError("Device changed during measurement")
        for case in cases:
            row = read(directory / (case["case"] + ".json"))
            print(engine, row["case"], f'{row["elapsed_s"]:.4f}s', "compilations", row["compile_count"],
                  flush=True)
            if row["case"] == "S2" and row["overlap_count"] < 1:
                raise RuntimeError("Wave 2 missed active decode, revisit the common offset")


def _validated(folder, manifest, cases, limit, runtimes):
    if read(folder / "workload.json") != cases:
        raise ValueError("Unexpected workload or arrival schedule")
    rows = []
    for engine in "AB":
        directory = folder / engine
        runtime = read(directory / "runtime.json")
        shared = {k: runtime[k] for k in ("device", "uuid", "python", "executable", "cuda", "nccl",
                                          "torch", "dtype", "dependencies")}
        if (runtime["engine"] != engine or runtime["uuid"] != manifest["gpu"]["uuid"]
                or runtime["settings"]["max_num_seqs"] != manifest.get("max_num_seqs", 256)
                or not 0 < runtime["kv_blocks"] <= runtime["physical_kv_blocks"]
                or runtime["kv_blocks"] != (limit or runtime["physical_kv_blocks"])
                or any(v != manifest["runtime"][k] for k, v in shared.items() if k not in ("device", "uuid"))
                or (runtimes and shared != runtimes[0])):
            raise ValueError(f"Unexpected device, capacity or runtime in {directory}")
        runtimes.append(shared)
        for case in cases:
            row = read(directory / (case["case"] + ".json"))
            expected = [(i, len(r["prompt"]), r["output_len"], r["arrival_s"])
                        for i, r in enumerate(case["requests"])]
            actual = [(r["workload_index"], r["prompt_tokens"], r["output_tokens"], r.get("arrival_s", 0))
                      for r in row["requests"]]
            if (actual != expected or row["completed_requests"] != len(expected)
                    or any(row[k] != v for k, v in case.items() if k != "requests")
                    or row["engine"] != engine or row["kv_blocks_used"] != 0
                    or row["kv_blocks"] != runtime["kv_blocks"]
                    or row["physical_kv_blocks"] != runtime["physical_kv_blocks"]):
                raise ValueError(f"Incomplete trial in {directory}")
            # Report the benchmark device even when redrawing on another host.
            rows.append(dict(row, gpu_name=runtime["device"]))
    return rows


def calibrate(rows, suite="standard"):
    count, fraction, _ = SUITES[suite]
    burst = [r for r in rows if r["case"] == "calibration"]
    if (sorted(r["engine"] for r in burst) != ["A", "B"]
            or any(r["completed_requests"] != count for r in burst)):
        raise ValueError("Need both calibration runs")
    rates = {r["engine"]: r["completed_requests"] / r["elapsed_s"] for r in burst}
    return dict(burst_rps=rates, request_rate=fraction * min(rates.values()),
                kv_blocks=min(r["physical_kv_blocks"] for r in burst))


def _phase(output, manifest, name, cases, order, limit, *, execute, runtimes):
    # Seal complete pairs only. Keep partial attempts for diagnosis and repeat both sides.
    done = output / (name + ".json")
    seal = None
    if done.exists():
        seal = read(done)
        folder = output / seal["attempt"]
    elif execute:
        folder = output / f"{name}-{time.time_ns()}"
        folder.mkdir()
        _pair(folder, manifest, cases, order, limit)
    else:
        raise ValueError(f"Missing pair {name}")
    digest = _digest(folder, (f for f in folder.rglob("*") if f.is_file()))
    if seal is not None and seal["sha256"] != digest:
        raise ValueError(f"Modified attempt for {name}")
    rows = _validated(folder, manifest, cases, limit, runtimes)
    if seal is None:
        write(done, dict(attempt=folder.name, sha256=digest))
    return rows


def collect(output, *, execute=False, pilot_only=False):
    manifest = read(output / "manifest.json")
    suite = manifest.get("suite", "standard")  # Older four-case runs predate --suite.
    if "suite" in manifest and SUITES[suite] != (
            manifest["burst_requests"], manifest["rate_fraction"], manifest["max_num_seqs"]):
        raise ValueError("Unexpected calibration protocol")
    env_id = sha256((output / "manifest.json").read_bytes()).hexdigest()
    runtimes = []
    initial = _phase(output, manifest, "pilot", pilot(suite), "AB", None, execute=execute, runtimes=runtimes)
    calibration = calibrate(initial, suite)
    frozen = output / "calibration.json"
    if execute and not frozen.exists():
        write(frozen, calibration)
    if read(frozen) != calibration:
        raise ValueError("Changed calibration")
    print("Calibration", calibration, flush=True)
    if pilot_only:
        return
    rows = []
    for i, (seed, order) in enumerate(zip(SEEDS, ORDER, strict=True), start=1):
        cases = round_cases(seed, calibration["request_rate"], suite)
        pair = _phase(output, manifest, f"round-{i}", cases, order, calibration["kv_blocks"],
                      execute=execute, runtimes=runtimes)
        rows.extend(dict(row, repeat=i, environment_id=env_id) for row in pair)
    return rows


def publish_report(rows, output, *, chart_language="zh-CN"):
    from .report import build_report

    target = output / "report"
    with TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp) / "report"
        build_report(rows, staged, chart_language=chart_language)
        if target.exists():
            # Recovery after a complete report was published but before checksums.
            files = {p.name: p.read_bytes() for p in staged.iterdir()}
            if files != {p.name: p.read_bytes() for p in target.iterdir()}:
                raise ValueError("Existing report differs from verified trials")
        else:
            staged.rename(target)
    sums = "".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output)}\n"
                   for path in sorted(output.rglob("*")) if path.is_file() and path.name != "SHA256SUMS")
    checksum = output / "SHA256SUMS"
    if checksum.exists():
        if checksum.read_text() != sums:
            raise ValueError("Existing checksums differ from files on disk")
    else:
        _publish(checksum, sums)
    print("Report", target)


def run(args):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    manifest = preflight(args.baseline_repo, args.model, args.suite)
    output = args.output_dir.resolve()
    locks = RESULTS / "gpu-p0"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f".gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest["gpu"] = _identity(_idle(args.gpu))
        if args.resume:
            if read(output / "manifest.json") != manifest:
                raise ValueError("Different engines, tools, model, environment or GPU. Start in a new directory.")
        else:
            output.mkdir(parents=True)
            write(output / "manifest.json", manifest)
        rows = collect(output, execute=True, pilot_only=args.pilot_only)
        if rows:
            publish_report(rows, output, chart_language=args.chart_language)
