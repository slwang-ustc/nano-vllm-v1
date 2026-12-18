"""CPU-only replay of small, synthetic v1/v2 phase folders."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tests.gpu.__main__ import main
from tests.gpu.cases import Case
from tests.gpu.execute import _artifacts, write_json
from tests.gpu.logits import verdict
from tests.gpu.numerics import protocol
from tests.gpu.offline import compare_saved


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU PyTorch required for distribution comparisons")

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.reference = self.folder("old", 1)
        self.candidate = self.folder("new", 2)

    def folder(self, name, version, stage="baseline"):
        phase = self.root / name / "hf-run"
        phase.mkdir(parents=True)
        inputs = [asdict(Case("demo", [[1, 2]], [[0, 3]]))]
        manifest = dict(version=version, stage=stage, model=dict(fingerprint="abc", vocab_size=4), inputs=inputs)
        result = dict(cases=1, samples=2, vocab_size=4, dtype="bfloat16", use_cache=False)
        if version == 2:
            manifest["numerics"] = protocol(stage, reference="incremental")
            result.update(mode="incremental", use_cache=True, numerics=manifest["numerics"])
        write_json(phase.parent / "manifest.json", manifest)
        write_json(phase / "phase.json", dict(phase="hf", devices=[{}], reference=None))
        write_json(phase / "result.json", result)
        np.savez(phase / "demo.npz", np.arange(8, dtype=np.float32).reshape(2, 4))
        return phase

    def test_compare_versions_and_check_published_sha256(self):
        folder = self.reference
        passed = [dict(phase="hf", attempt=folder.name, sha256=_artifacts(folder))]
        write_json(folder.parent / "status.json", dict(stage="baseline", status="passed", passed=passed))
        meta, rows = compare_saved(self.reference, self.candidate)
        self.assertFalse(meta["text"])
        self.assertEqual(meta["reference"]["verification"], "verified")
        self.assertEqual(meta["reference"]["numerics"]["reference"], "bulk")
        self.assertEqual(meta["candidate"]["numerics"]["reference"], "incremental")
        self.assertEqual(meta["candidate"]["verification"], "unverified")
        self.assertEqual([r["target_id"] for r in rows[0]["comparisons"]], [0, 3])
        self.assertTrue(all(r["passed"] for r in rows[0]["comparisons"]))
        np.savez(folder / "demo.npz", np.ones((2, 4), dtype=np.float32))
        alias = self.root / "alias"
        alias.symlink_to(folder)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            compare_saved(alias, self.candidate)

    def test_cli_read_only_and_fresh_result_folder(self):
        args = ["compare", "--reference", str(self.reference), "--candidate", str(self.candidate)]
        before = (_artifacts(self.reference), _artifacts(self.candidate))
        with patch("tests.gpu.execute.select_devices", side_effect=AssertionError), \
                patch("torch.cuda._lazy_init", side_effect=AssertionError), \
                patch.dict("sys.modules", dict(transformers=None, triton=None, flash_attn=None)):
            with redirect_stdout(StringIO()) as log:
                main(args)
            report = json.loads(log.getvalue())
            self.assertEqual(report["by_source"]["reference"]["positions"], 2)
            self.assertEqual(report["review"], 0)
            self.assertEqual(report["metadata"]["model_fingerprint"], "abc")
            out = self.root / "scored"
            with redirect_stdout(StringIO()):
                main([*args, "--out", str(out)])
            self.assertEqual(report, json.loads((out / "summary.json").read_text()))
            with (out / "positions.csv").open() as stream:
                self.assertEqual([row["target_id"] for row in csv.DictReader(stream)], ["0", "3"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main([*args, "--out", str(out)])
            self.assertEqual(exc.exception.code, 2)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main([*args, "--out", str(self.reference / "new")])
            self.assertFalse((self.reference / "new").exists())
            self.assertEqual(before, (_artifacts(self.reference), _artifacts(self.candidate)))

    def test_review_is_readable_and_keeps_original_status(self):
        path = self.candidate.with_name("eager-test")
        path.mkdir()
        write_json(path / "phase.json", dict(phase="eager", devices=[{}], reference=self.candidate.name))
        checks = [dict(source="reference", request=0, position=i, target_id=t, reference_top1=1,
                       actual_top1=i, cosine=1., relative_l2=0., tied_winner=False, **verdict(1., 0., 1, i, False))
                  for i, t in enumerate([0, 3])]
        row = dict(case="demo", system=dict(output_tokens=2), comparisons=checks)
        write_json(path / "result.json", dict(results=[row], review=1, ranks=[{}],
                                              numerics=protocol("baseline", reference="incremental")))
        status = path.parent / "status.json"
        write_json(status, dict(stage="baseline", phase="eager", status="review", attempt=path.name, passed=[]))
        np.savez(path / "demo.npz", np.arange(8, dtype=np.float32).reshape(2, 4)[::-1])
        before = status.read_bytes()
        meta, rows = compare_saved(self.reference, path)
        self.assertEqual(meta["candidate"]["verification"], "review")
        self.assertFalse(rows[0]["comparisons"][0]["passed"])
        with redirect_stdout(StringIO()) as log, self.assertRaises(SystemExit) as exc:
            main(["compare", "--reference", str(self.reference), "--candidate", str(path)])
        self.assertEqual(exc.exception.code, 1)
        report = json.loads(log.getvalue())
        self.assertGreater(report["review"], 0)
        self.assertEqual(report["first_difference"]["case"], "demo")
        self.assertEqual(report["first_difference"]["position"], 0)
        self.assertEqual(status.read_bytes(), before)

    def test_unsafe_or_incompatible_inputs(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            compare_saved(self.candidate, self.candidate / ".." / self.candidate.name)
        path = self.candidate.parent / "manifest.json"
        old = json.loads(path.read_text())
        for change in ({"prompts": [[1]]}, {"outputs": [[0, 1]]}, {"outputs": [[0, 6]]},
                       {"name": "../escape"}, {"name": "/absolute"}, {"prompts": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write_json(path, dict(old, inputs=[dict(old["inputs"][0], **change)]))
                compare_saved(self.reference, self.candidate)
        for change in ({"inputs": []}, {"inputs": old["inputs"]*2}, {"version": 99},
                       {"model": dict(old["model"], fingerprint="other")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write_json(path, dict(old, **change))
                compare_saved(self.reference, self.candidate)

    def test_text_requires_both_text_manifests(self):
        a, b = self.folder("a", 2, "text"), self.folder("b", 2, "text")
        self.assertTrue(compare_saved(a, b)[0]["text"])
        self.assertFalse(compare_saved(a, self.reference)[0]["text"])

    def test_refuse_missing_or_weakened_protocol(self):
        result = self.candidate / "result.json"
        manifest = self.candidate.parent / "manifest.json"
        data = json.loads(result.read_text())
        options = data.pop("numerics")
        write_json(result, data)
        with self.assertRaisesRegex(ValueError, "protocol"):
            compare_saved(self.reference, self.candidate)
        options["min_cosine"] = 0.
        write_json(result, dict(data, numerics=options))
        write_json(manifest, dict(json.loads(manifest.read_text()), numerics=options))
        with self.assertRaisesRegex(ValueError, "numerical settings"):
            compare_saved(self.reference, self.candidate)

    def test_reject_incomplete_malformed_or_symlinked_artifacts(self):
        file = self.candidate / "demo.npz"
        for array in (np.zeros((2, 3), np.float32), np.ones((1, 4), np.float32),
                      np.full((2, 4), np.nan, np.float32)):
            np.savez(file, array)
            with self.assertRaises(ValueError):
                compare_saved(self.reference, self.candidate)
        file.unlink()
        with self.assertRaises(ValueError):
            compare_saved(self.reference, self.candidate)
        file.symlink_to(self.reference / "demo.npz")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            compare_saved(self.reference, self.candidate)
        file.unlink()
        file.hardlink_to(self.reference / "demo.npz")
        with self.assertRaisesRegex(ValueError, "share"):
            compare_saved(self.reference, self.candidate)
