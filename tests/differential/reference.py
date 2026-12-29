"""Load just the reviewed CPU sources from the original local Git commit."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch


BASE = "357860a688f1a9ed4b36881b5fc86144be703468"
ROOT = Path(__file__).resolve().parents[2]


class RestoringIndex(dict):
    """Replay the original single-ID index with one change at eviction.

    Look for surviving copies by scanning physical blocks in write order.
    This oracle never consults the production multi-copy index.
    """

    def __init__(self, manager):
        super().__init__()
        self.blocks = manager.blocks
        self.block_size = manager.block_size
        self.writes = {}

    def __setitem__(self, key, block_id):
        super().__setitem__(key, block_id)
        self.writes.pop(block_id, None)
        self.writes[block_id] = None

    def pop(self, key, default=None):
        block_id = super().pop(key, default)
        # 357860a calls pop only when recycling the indexed copy, before reset.
        for i in reversed(self.writes):
            block = self.blocks[i]
            if i != block_id and block.hash == key and len(block.token_ids) == self.block_size:
                super().__setitem__(key, i)
                break
        return block_id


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
