"""One isolated process per phase, with verified, append-only attempts."""
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time

from .logits import verdict
from .numerics import protocol
from .plan import inputs, phases, settings
from .preflight import inspect_model, select_devices

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_SUFFIXES = (".json", ".jsonl", ".npz", ".csv")
NUMERICAL_ENV = ("TORCH_COMPILE_DISABLE", "TORCHINDUCTOR_EMULATE_PRECISION_CASTS",
                 "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")


def write_json(path, obj):
    text = json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp.write(text + "\n")
    Path(tmp.name).replace(path)


def _signature():
    digest = hashlib.sha256()
    for directory in ("nanovllm", "tests/gpu", "benchmarks"):
        for p in sorted((ROOT / directory).rglob("*.py")):
            if directory == "benchmarks" and p.parent != ROOT / "benchmarks":
                continue
            digest.update(str(p.relative_to(ROOT)).encode())
            digest.update(p.read_bytes())
    packages = {}
    for name in ("torch", "transformers", "flash-attn", "triton", "safetensors", "numpy", "xxhash",
                 "tokenizers", "nvidia-nccl-cu12"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return dict(source_sha256=digest.hexdigest(), git=git.stdout.strip(), packages=packages,
                numerical_env={key: os.environ.get(key) for key in NUMERICAL_ENV},
                host=platform.node(), python=sys.version, executable=sys.executable)


def _identity(devices):
    return [{k: row[k] for k in ("index", "name", "uuid", "memory_total_mib", "driver_version")}
            for row in devices]


def _artifacts(directory):
    # The log remains readable for failed attempts. Only verified outputs are reusable.
    digests = {}
    for p in sorted(directory.iterdir()):
        if p.suffix not in ARTIFACT_SUFFIXES:
            continue
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Unsafe phase artifact: {p}")
        digest = hashlib.sha256()
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[p.name] = digest.hexdigest()
    return digests


def _terminate(proc):
    # Only signal the new session created by _child, including this run's TP workers.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _child(directory, devices, timeout):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(d["uuid"] for d in devices),
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               TORCHINDUCTOR_COMPILE_THREADS="2")
    with (directory / "process.log").open("x") as log:
        proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", "tests.gpu.worker", str(directory)],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException:
            _terminate(proc)
            raise
        if code:
            _terminate(proc)
            raise RuntimeError(f"Worker exited with code {code}. See {directory / 'process.log'}")


def _check_port():
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 2333))
        sock.listen()


def _validate_result(manifest, job, directory, result):
    """A successful process exit alone is insufficient evidence of coverage."""
    phase, cases = job["phase"], manifest["inputs"]
    tp = len(job["devices"])
    if phase == "probe":
        if len(result["devices"]) != tp or result["nccl_all_reduce"] != (tp > 1):
            raise ValueError("Incomplete device probe")
        return
    if manifest["version"] == 2 and result.get("numerics") != manifest["numerics"]:
        raise ValueError("Numerical protocol differs from the experiment manifest")
    if phase in ("offline", "online"):
        system = result["system"]
        if (system["completed_requests"], system["output_tokens"], system["kv_blocks_used"]) != (32, 1024, 0):
            raise ValueError("Incomplete benchmark")
        return
    counts = [sum(map(len, c["outputs"])) for c in cases]
    for case in cases:
        if not (directory / (case["name"] + ".npz")).stat().st_size:
            raise ValueError(f"Empty logit artifact for {case['name']}")
    if phase in ("hf", "isolated"):
        if (result["cases"], result["samples"]) != (len(cases), sum(counts)):
            raise ValueError("Incomplete reference")
        if phase == "hf" and manifest["version"] == 2:
            options = manifest["numerics"]
            if result["vocab_size"] != manifest["model"]["vocab_size"]:
                raise ValueError("Incorrect reference vocabulary size")
            if (result["mode"], result["dtype"], result["use_cache"]) != (
                    options["reference"], options["reference_dtype"], options["reference"] == "incremental"):
                raise ValueError("Reference protocol differs from the experiment manifest")
        elif phase == "isolated" and (len(result["ranks"]) != tp
                                      or result["requests"] != sum(len(c["prompts"]) for c in cases)):
            raise ValueError("Incomplete independent engine controls")
        return
    if len(result["ranks"]) != tp:
        raise ValueError("Incomplete rank results")
    rows = result["results"]
    if not cases:
        counts = [8] if phase == "smoke" else [8, 8, 64, 256]
    if [r["system"]["output_tokens"] for r in rows] != counts:
        raise ValueError("Incomplete sample coverage")
    review = 0
    for case, row in zip(cases, rows):
        sources = ["reference"] if job["reference"] else []
        if case["name"].startswith("shared-"):
            sources.append("cold")
        expected = [(source, i, j) for source in sources for i, tokens in enumerate(case["outputs"])
                    for j in range(len(tokens))]
        actual = [(c["source"], c["request"], c["position"]) for c in row["comparisons"]]
        if row["case"] != case["name"] or actual != expected:
            raise ValueError(f"Incomplete comparison coverage for {case['name']}")
        if manifest["version"] == 2:
            for c in row["comparisons"]:
                if c["target_id"] != case["outputs"][c["request"]][c["position"]]:
                    raise ValueError(f"Wrong target token for {case['name']}")
                expected_verdict = verdict(c["cosine"], c["relative_l2"], c["reference_top1"],
                                           c["actual_top1"], c["tied_winner"])
                if any(c[k] != v for k, v in expected_verdict.items()):
                    raise ValueError(f"Inconsistent numerical verdict for {case['name']}")
        review += sum(not c["passed"] for c in row["comparisons"])
    if result["review"] != review:
        raise ValueError("Inconsistent comparison verdict")


def _resume(folder, manifest):
    if json.loads((folder / "manifest.json").read_text()) != manifest:
        raise ValueError("Model, inputs, code, runtime, GPUs or settings changed. Use a fresh --out.")
    state = json.loads((folder / "status.json").read_text())
    sequence = phases(manifest)
    if (state["stage"] != manifest["stage"] or len(state["passed"]) > len(sequence)
            or (state["status"] == "passed") != (len(state["passed"]) == len(sequence))):
        raise ValueError("Inconsistent experiment progress")
    for i, record in enumerate(state["passed"]):
        phase = record["phase"]
        path = folder / record["attempt"]
        if (phase != sequence[i] or path.parent != folder or path.is_symlink()
                or not record["sha256"].get("result.json") or record["sha256"] != _artifacts(path)):
            raise ValueError(f"Cannot reuse changed {phase} artifacts. Use a fresh --out.")
    return state


def _run(folder, manifest, resume, timeout):
    stage = manifest["stage"]
    status = folder / "status.json"
    if resume:
        state = _resume(folder, manifest)
    else:
        write_json(folder / "manifest.json", manifest)
        state = dict(stage=stage, status="pending", passed=[], numerics=manifest["numerics"])
        write_json(status, state)
    sequence = phases(manifest)
    remaining = sequence[len(state["passed"]):]
    for index, phase in enumerate(remaining):
        reference = state["passed"][-1]["attempt"] if state["passed"] else None
        # Offline and online smoke runs are separate checks, not a logits pair.
        if stage == "bench":
            reference = None
        attempt = Path(tempfile.mkdtemp(prefix=phase + "-", dir=folder))
        state.update(status="running", phase=phase, attempt=attempt.name, error=None)
        state.pop("first_difference", None)
        write_json(status, state)
        print(f"{stage}/{phase} -> {attempt}", flush=True)
        started = time.monotonic()
        try:
            if index:
                # Allow the previous process's utilization sample to expire.
                time.sleep(1.5)
            chosen = manifest["devices"][:1] if phase in ("hf", "single") else manifest["devices"]
            devices = select_devices([d["index"] for d in chosen])
            if _identity(devices) != chosen:
                raise RuntimeError("Device identity changed before launch")
            if phase == "hf" and manifest["numerics"]["reference_dtype"] == "float32":
                model = manifest["model"]
                minimum = 2 * model.get("unique_weight_bytes", model["weight_bytes"])
                if minimum >= devices[0]["memory_free_mib"] * 2**20:
                    raise RuntimeError("FP32 reference weights alone exceed available GPU memory")
            if phase not in ("hf", "probe"):
                _check_port()
            job = dict(phase=phase, devices=devices, reference=reference)
            write_json(attempt / "phase.json", job)
            _child(attempt, devices, timeout)
            result = json.loads((attempt / "result.json").read_text())
            try:
                _validate_result(manifest, job, attempt, result)
            except (KeyError, TypeError, FileNotFoundError) as error:
                raise ValueError(f"Missing {phase} result field or artifact: {error}") from error
            if result.get("review"):
                state.update(status="review", error=f"{result['review']} logits comparisons need review",
                             first_difference=result["first_difference"])
                write_json(status, state)
                return state
            state["passed"].append(dict(phase=phase, attempt=attempt.name,
                                        seconds=time.monotonic() - started, sha256=_artifacts(attempt)))
            state["status"] = "passed" if phase == sequence[-1] else "pending"
            write_json(status, state)
        except BaseException as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(status, state)
            raise
    return state


def execute(stage, model, indices, fraction, folder, resume=False, timeout=1200, *,
            reference=None, reference_dtype=None, arithmetic=None, text_file=None, target_tokens=None):
    if not __debug__:
        raise ValueError("GPU checks require Python assertions enabled")
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    folder = Path(folder).resolve()
    if folder.exists() and not resume:
        raise FileExistsError(f"{folder} exists. Use --resume or a new result directory.")
    if resume and not (folder / "manifest.json").is_file():
        raise ValueError("No previous manifest in --out")
    options = protocol(stage, reference=reference, reference_dtype=reference_dtype, arithmetic=arithmetic)
    info = inspect_model(model) if stage != "probe" else {}
    config = settings(stage, info, indices, fraction)
    cases = inputs(stage, model=model, text_file=text_file, target_tokens=target_tokens)
    devices = select_devices(indices)
    manifest = dict(version=2, stage=stage, settings=config, inputs=cases, model=info, numerics=options,
                    devices=_identity(devices), runtime=_signature())
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    with _directory_lock(folder):
        return _run(folder, manifest, resume, timeout)


def _directory_lock(folder):
    lock = (folder / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise RuntimeError(f"Experiment already running in {folder}")
    return lock
