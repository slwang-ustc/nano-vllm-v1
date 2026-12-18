"""Internal phase worker. The public launcher supplies a preflighted device mask."""
import json
import os
from pathlib import Path
import sys

from .cases import Case
from .execute import write_json
from .alignment import arithmetic_mode
from .preflight import run_probes
from .report import annotate_shapes, write_comparison


def main(directory):
    manifest = json.loads((directory.parent / "manifest.json").read_text())
    job = json.loads((directory / "phase.json").read_text())
    devices = job["devices"]
    phase = job["phase"]
    mask = ",".join(d["uuid"] for d in devices)
    if not mask or mask != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Launch with python -m tests.gpu run and explicit GPU indices")
    if phase == "probe":
        result = run_probes()
    else:
        import torch
        if torch.cuda.device_count() != len(devices):
            raise RuntimeError("Incorrect number of visible GPUs")
        cases = [Case(**data) for data in manifest["inputs"]]
        model = manifest["model"]["model"]
        options = manifest["numerics"]
        if phase == "hf":
            from .logits import build_reference
            result = build_reference(model, cases, directory, mode=options["reference"],
                                     dtype=options["reference_dtype"])
        else:
            from .backend import run_engine
            config = dict(manifest["settings"], model=model, tensor_parallel_size=len(devices))
            reference = directory.parent / job["reference"] if job["reference"] else None
            if options["arithmetic"] == "aligned" and (len(devices) != 1 or phase != "eager"):
                raise ValueError("Aligned arithmetic requires one eager rank")
            with arithmetic_mode(options["arithmetic"]):
                result = run_engine(phase, config, cases, directory, reference)
            if cases and phase != "isolated" and any(r["comparisons"] for r in result["results"]):
                annotate_shapes(cases, result["results"], options["reference"])
                meta = dict(numerics=options, phase=phase, text=options["targets"] == "text",
                            model_fingerprint=manifest["model"]["fingerprint"])
                report = write_comparison(directory, result["results"], meta)
                result["first_difference"] = report["first_difference"]
        result["runtime"] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 nccl=torch.cuda.nccl.version())
        result["numerics"] = options
    write_json(directory / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
