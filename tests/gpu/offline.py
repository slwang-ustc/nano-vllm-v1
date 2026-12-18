"""Recompute diagnostics from two existing phase directories on the CPU."""
import json
from pathlib import Path
import re
from zipfile import BadZipFile

from .cases import Case
from .execute import ARTIFACT_SUFFIXES, _artifacts, _validate_result
from .logits import load_logits
from .numerics import protocol
from .plan import phases
from .replay import compare_rows


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _verification(folder, stage, phase, result):
    status_path = folder.parent / "status.json"
    if status_path.exists() or status_path.is_symlink():
        status = _read(status_path)
        records = [r for r in status["passed"] if r["attempt"] == folder.name]
        if status["stage"] != stage or len(records) > 1:
            raise ValueError(f"Inconsistent status for {folder}")
        if records:
            record = records[0]
            if record["phase"] != phase or result.get("review") or record["sha256"] != _artifacts(folder):
                raise ValueError(f"Checksum or phase mismatch for {folder}")
            return "verified"
        if status.get("attempt") == folder.name and (
                status["status"] != "review" or status["phase"] != phase or not result.get("review")):
            raise ValueError(f"Unfinished or inconsistent phase in {folder}")
    # Review attempts do not have a passed-phase digest. Never promote them.
    return "review" if result.get("review") else "unverified"


def _phase(folder):
    manifest = _read(folder.parent / "manifest.json")
    job, result = _read(folder / "phase.json"), _read(folder / "result.json")
    stage, version, phase = manifest["stage"], manifest["version"], job["phase"]
    if type(version) is not int or version not in (1, 2) or not manifest["inputs"]:
        raise ValueError(f"Missing inputs or unsupported manifest version in {folder}")
    options = protocol(stage)
    if version == 2:
        saved = manifest["numerics"]
        if options["reference_dtype"] is not None:
            options = protocol(stage, reference=saved["reference"], reference_dtype=saved["reference_dtype"],
                               arithmetic=saved["arithmetic"])
        if saved != options:
            raise ValueError(f"Inconsistent numerical settings in {folder}")
    elif stage == "text" or "numerics" in manifest:
        raise ValueError("Unexpected numerical settings in a v1 manifest")
    sequence = phases(dict(manifest, numerics=options))
    if len(sequence) != 2 or phase not in sequence or bool(job["reference"]) != (phase == sequence[-1]):
        raise ValueError(f"Unexpected phase in {folder}")
    if job["reference"] is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", job["reference"]):
        raise ValueError("Unsafe reference attempt name")
    fingerprint, vocab = manifest["model"]["fingerprint"], manifest["model"]["vocab_size"]
    if not isinstance(fingerprint, str) or not fingerprint.strip() or type(vocab) is not int or vocab < 2:
        raise ValueError("Missing model fingerprint or vocabulary size")
    if phase == "hf" and result["vocab_size"] != vocab:
        raise ValueError("Incorrect reference vocabulary size")

    cases = [Case(**entry) for entry in manifest["inputs"]]
    names = set()
    for case in cases:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case.name) or case.name in names:
            raise ValueError(f"Unsafe or duplicate case name: {case.name!r}")
        names.add(case.name)
        if not case.prompts or len(case.prompts) != len(case.outputs):
            raise ValueError(f"Incomplete request list for {case.name}")
        for token_ids in case.prompts + case.outputs:
            if not isinstance(token_ids, list) or not token_ids or any(
                    type(t) is not int or not 0 <= t < vocab for t in token_ids):
                raise ValueError(f"Invalid token history for {case.name}")
    if any(p.is_symlink() or not p.is_file() for p in folder.iterdir() if p.suffix in ARTIFACT_SUFFIXES):
        raise ValueError(f"Unsafe phase artifacts in {folder}")
    if {p.stem for p in folder.glob("*.npz")} != names:
        raise ValueError(f"Missing or unexpected logit files in {folder}")
    _validate_result(manifest, job, folder, result)
    meta = dict(path=str(folder), stage=stage, version=version, phase=phase, numerics=options,
                verification=_verification(folder, stage, phase, result))
    return meta, fingerprint, vocab, cases


def compare_saved(reference: Path, candidate: Path) -> tuple[dict, list[dict]]:
    """Read saved logits only. Historical phase verdicts stay untouched."""
    # Resolve aliases before matching attempt names to the published digests.
    reference, candidate = reference.resolve(strict=True), candidate.resolve(strict=True)
    if reference.samefile(candidate):
        raise ValueError("Choose two distinct phase directories")
    try:
        left, fingerprint, vocab, cases = _phase(reference)
        right, other, width, inputs = _phase(candidate)
        if (fingerprint, vocab) != (other, width):
            raise ValueError("Checkpoint fingerprint or vocabulary mismatch")
        if [(c.name, c.prompts, c.outputs) for c in cases] != [(c.name, c.prompts, c.outputs) for c in inputs]:
            raise ValueError("Case order, prompts or forced token histories differ")
        rows = []
        for case in cases:
            filename = f"{case.name}.npz"
            if (reference / filename).samefile(candidate / filename):
                raise ValueError(f"Result and reference share one logit file for {case.name}")
            baseline = load_logits(reference, case)
            actual = load_logits(candidate, case)
            if baseline[0].shape[1] != vocab or actual[0].shape[1] != vocab:
                raise ValueError(f"Wrong vocabulary width for {case.name}")
            rows.append(dict(case=case.name, comparisons=compare_rows(case, actual, baseline)))
    except (KeyError, TypeError, AttributeError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Malformed saved phase: {exc}") from exc
    return dict(model_fingerprint=fingerprint, text=left["stage"] == right["stage"] == "text",
                reference=left, candidate=right), rows
