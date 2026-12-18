"""Load just the reviewed CPU sources from the original local Git commit."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch


BASE = "357860a688f1a9ed4b36881b5fc86144be703468"
ROOT = Path(__file__).resolve().parents[2]


def source(module: str) -> str:
    path = module.replace(".", "/") + ".py"
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{BASE}:{path}"],
            cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot read {path} from {BASE}. Run in a Git checkout with full history. "
            "For a shallow clone, run git fetch --unshallow."
        ) from error


def load_reference():
    # Loading the old package normally imports GPU libraries. Resolve the four
    # modules in dependency order without executing the old package __init__.
    # The real modules are restored even if a historical import fails.
    names = ("nanovllm.sampling_params", "nanovllm.engine.sequence",
             "nanovllm.engine.block_manager", "nanovllm.engine.scheduler")
    with patch.dict(sys.modules):
        for name in names:
            module = sys.modules[name] = ModuleType(name)
            exec(compile(source(name), f"{BASE[:7]}:{name}", "exec"), module.__dict__)
        return (sys.modules[names[3]].Scheduler, sys.modules[names[1]].Sequence,
                sys.modules[names[0]].SamplingParams)
