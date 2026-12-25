"""The public CPU path and the GPU launcher contract, with no hardware access."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tests.gpu import execute as ex
from tests.gpu.__main__ import main
from tests.gpu.logits import verdict
from tests.gpu.plan import STAGES, settings


def devices(indices):
    return [dict(index=i, name="test", uuid=f"GPU-{i}", memory_total_mib=49140,
                 memory_free_mib=48536, driver_version="test") for i in indices]


class CommandTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.dest = Path(stack.enter_context(TemporaryDirectory())) / "p0"
        self.output = stack.enter_context(redirect_stdout(StringIO()))
        self.model = dict(model="local", fingerprint="v1", vocab_size=151936, weight_bytes=30000000000,
                          num_attention_heads=40, num_key_value_heads=8,
                          intermediate_size=17408, max_position_embeddings=40960)
        stack.enter_context(patch.object(ex, "inspect_model", return_value=self.model))
        stack.enter_context(patch.object(ex, "_signature", return_value={"git": "demo"}))
        self.port = stack.enter_context(patch.object(ex, "_check_port"))
        stack.enter_context(patch.object(ex.time, "sleep"))
        self.select = stack.enter_context(patch.object(ex, "select_devices", side_effect=devices))
        self.real_child = ex._child
        self.child = stack.enter_context(patch.object(ex, "_child", side_effect=self.publish))
        self.phases = []

    def publish(self, path, selected, timeout):
        task = json.loads((path / "phase.json").read_text())
        self.phases.append((task["phase"], len(selected), task["reference"]))
        manifest = json.loads((path.parent / "manifest.json").read_text())
        rows = []
        for case in manifest["inputs"]:
            (path / (case["name"] + ".npz")).write_bytes(b"test")
            sources = ["reference"] if task["reference"] else []
            if case["name"].startswith("shared-"):
                sources.append("cold")
            pairs = [dict(source=s, request=i, position=j, target_id=out[j], cosine=1., relative_l2=0.,
                          reference_top1=1, actual_top1=1, tied_winner=False, **verdict(1., 0., 1, 1, False))
                     for s in sources for i, out in enumerate(case["outputs"]) for j in range(len(out))]
            rows.append(dict(case=case["name"], comparisons=pairs,
                             system=dict(output_tokens=sum(map(len, case["outputs"])))))
        options = manifest["numerics"]
        result = dict(review=0, results=rows, ranks=list(range(len(selected))), numerics=options)
        if task["phase"] in ("hf", "isolated"):
            result.update(cases=len(rows), samples=sum(r["system"]["output_tokens"] for r in rows),
                          requests=sum(len(c["prompts"]) for c in manifest["inputs"]),
                          mode=options["reference"], dtype=options["reference_dtype"], vocab_size=self.model["vocab_size"],
                          use_cache=options["reference"] == "incremental")
        ex.write_json(path / "result.json", result)
        return task

    def test_plan_and_check_never_probe_devices_or_load_torch(self):
        with patch.dict("sys.modules", dict(torch=None, transformers=None, flash_attn=None, triton=None)), \
                patch.object(subprocess, "check_output", side_effect=AssertionError):
            main([])
            self.assertEqual([r["stage"] for r in json.loads(self.output.getvalue())], list(STAGES))
            with redirect_stdout(StringIO()) as log:
                main(["check", "--group", "prefix"])
            data = json.loads(log.getvalue())
            self.assertEqual(data["cases"]["shared-3"]["prefill"], 515)
            self.assertEqual(data["mode"], "cpu-scheduler-only")
        self.select.assert_not_called()
        self.child.assert_not_called()

    def test_device_scope_and_profile_bounds(self):
        for indices in ([0, 4], [1, 1], [-1], [], [0, 1, 2]):
            with self.assertRaises(ValueError):
                ex.execute("probe", None, indices, None, self.dest)
        with self.assertRaises(ValueError):
            ex.execute("baseline", "local", [0, 1], None, self.dest)
        self.select.assert_not_called()
        self.assertFalse(self.dest.exists())
        self.assertEqual(settings("large", self.model, [0], None)["max_model_len"], 8192)
        self.assertEqual(settings("graph", self.model, [0], None)["max_num_seqs"], 32)

    def test_all_model_stages_start_with_valid_scheduling_limits(self):
        from nanovllm.config import Config

        for stage in STAGES:
            if stage == "probe":
                continue
            with self.subTest(stage=stage):
                options = settings(stage, self.model, [0, 1] if stage == "tp" else [0], None)
                cfg = Config(None, num_kvcache_blocks=64, **options)
                self.assertEqual(cfg.max_num_batched_tokens, 16384 if stage == "large" else 2048)
                self.assertEqual(cfg.chunked_prefill, stage != "large")

    def test_failed_candidate_reuses_only_verified_reference(self):
        def fail_candidate(path, selected, timeout):
            task = self.publish(path, selected, timeout)
            if task["phase"] == "eager":
                raise RuntimeError("injected forward failure")

        self.child.side_effect = fail_candidate
        args = ("tp", "local", [0, 1], None, self.dest)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            ex.execute(*args)
        failed = json.loads((self.dest / "status.json").read_text())
        self.assertEqual(failed["status"], "failed")
        ref = failed["passed"][0]["attempt"]
        self.assertEqual(self.phases, [("single", 1, None), ("eager", 2, ref)])
        self.child.side_effect = self.publish
        state = ex.execute(*args, resume=True)
        self.assertEqual(state["status"], "passed")
        self.assertNotEqual(state["attempt"], failed["attempt"])
        self.assertTrue((self.dest / failed["attempt"]).exists())
        self.assertEqual(self.phases[2:], [("eager", 2, ref)])
        self.assertEqual(ex.execute(*args, resume=True), state)
        with self.assertRaises(FileExistsError):
            ex.execute(*args)
        self.model["fingerprint"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            ex.execute(*args, resume=True)
        self.model["fingerprint"] = "v1"
        (self.dest / ref / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "reuse"):
            ex.execute(*args, resume=True)
        self.assertEqual(len(self.phases), 3)

    def test_invalid_numerical_modes_stop_before_device_query(self):
        for stage, options in (("graph", dict(arithmetic="aligned")), ("tp", dict(reference="bulk")),
                               ("baseline", dict(reference="engine")), ("chunk", dict(reference="other")),
                               ("probe", dict(reference_dtype="float32")),
                               ("pressure", dict(arithmetic="aligned", reference="engine")),
                               ("text", {}), ("prefix", dict(target_tokens=3))):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                ex.execute(stage, "local", [0], None, self.dest, **options)
        self.select.assert_not_called()
        self.child.assert_not_called()

    def test_incremental_and_engine_controls_have_separate_resume_identity(self):
        args = ("chunk", "local", [2], None, self.dest)
        main(["run", "chunk", "--reference", "incremental", "--arithmetic", "aligned",
              "--model", "local", "--gpus", "2", "--out", str(self.dest)])
        manifest = json.loads((self.dest / "manifest.json").read_text())
        self.assertEqual(manifest["numerics"]["arithmetic"], "aligned")
        self.assertEqual(manifest["numerics"]["reference"], "incremental")
        for options in (dict(reference="incremental"), dict(reference="engine"), dict(arithmetic="aligned")):
            with self.assertRaisesRegex(ValueError, "changed"):
                ex.execute(*args, resume=True, **options)
        state = ex.execute("chunk", "local", [2], None, self.dest.parent / "cold", reference="engine")
        self.assertEqual([p["phase"] for p in state["passed"]], ["isolated", "eager"])
        self.assertEqual([p[0] for p in self.phases], ["hf", "eager", "isolated", "eager"])

    def test_oversized_fp32_weights_block_launch(self):
        with self.assertRaisesRegex(RuntimeError, "FP32"):
            ex.execute("chunk", "local", [0], None, self.dest, reference_dtype="float32")
        self.child.assert_not_called()
        self.model["unique_weight_bytes"] = 4_000_000_000
        state = ex.execute("chunk", "local", [0], None, self.dest.parent / "fits", reference_dtype="float32")
        self.assertEqual(state["status"], "passed")

    def test_review_does_not_pass_or_cache_a_failed_candidate(self):
        def flagged(path, selected, timeout):
            task = self.publish(path, selected, timeout)
            if task["phase"] == "graph":
                report = json.loads((path / "result.json").read_text())
                row = report["results"][0]["comparisons"][0]
                row.update(actual_top1=2, **verdict(1., 0., 1, 2, False))
                report.update(review=1, first_difference=row)
                ex.write_json(path / "result.json", report)
        self.child.side_effect = flagged
        with self.assertRaises(SystemExit) as exc:
            main(["run", "graph", "--model", "unused", "--gpus", "0,1,2,3", "--out", str(self.dest)])
        self.assertEqual(exc.exception.code, 1)
        self.select.reset_mock()
        with redirect_stdout(StringIO()) as log:
            main(["status", "--out", str(self.dest)])
        self.select.assert_not_called()
        state = json.loads(log.getvalue())
        self.assertEqual(state["status"], "review")
        self.assertEqual([row["phase"] for row in state["passed"]], ["eager"])
        self.assertEqual([len_ for _, len_, _ in self.phases], [4, 4])

    def test_report_cannot_override_a_failed_metric_or_change_protocol(self):
        for label in ("cosine", "top1", "protocol", "target"):
            def corrupt(path, selected, timeout):
                job = self.publish(path, selected, timeout)
                if job["reference"]:
                    report = json.loads((path / "result.json").read_text())
                    row = report["results"][0]["comparisons"][0]
                    if label == "cosine":
                        row.update(cosine=0., relative_l2=10.)
                    elif label == "top1":
                        row.update(actual_top1=0)
                    elif label == "target":
                        row.update(target_id=-1)
                    else:
                        report["numerics"]["arithmetic"] = "aligned"
                    ex.write_json(path / "result.json", report)
            self.child.side_effect = corrupt
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "verdict|protocol|target"):
                ex.execute("chunk", "local", [0], None, self.dest.parent / label)

    def test_resume_rejects_modified_csv(self):
        def with_table(path, selected, timeout):
            if self.publish(path, selected, timeout)["reference"]:
                (path / "positions.csv").write_text("case,request,position\n")
        self.child.side_effect = with_table
        args = ("chunk", "local", [0], None, self.dest)
        state = ex.execute(*args)
        (self.dest / state["attempt"] / "positions.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "reuse"):
            ex.execute(*args, resume=True)

    def test_empty_or_incomplete_worker_result_is_a_failure(self):
        def omit_pair(path, selected, timeout):
            job = self.publish(path, selected, timeout)
            if job["reference"]:
                report = json.loads((path / "result.json").read_text())
                report["results"][0]["comparisons"].pop()
                ex.write_json(path / "result.json", report)
        self.child.side_effect = omit_pair
        with self.assertRaisesRegex(ValueError, "Incomplete comparison"):
            ex.execute("graph", "local", [0], None, self.dest)
        self.child.side_effect = lambda path, *_: ex.write_json(path / "result.json", {})
        with self.assertRaisesRegex(ValueError, "Missing"):
            ex.execute("probe", None, [0], None, self.dest.parent / "other")

    def test_occupied_port_prevents_startup_and_records_failure(self):
        self.port.side_effect = OSError("busy")
        with self.assertRaises(OSError):
            ex.execute("smoke", "local", [0], None, self.dest)
        self.child.assert_not_called()
        self.assertEqual(json.loads((self.dest / "status.json").read_text())["status"], "failed")

    def test_timeout_targets_only_own_child_process_group(self):
        process = Mock(pid=991)
        process.wait.side_effect = [subprocess.TimeoutExpired("p0", 1), 1, 1]
        with patch.object(ex.subprocess, "Popen", return_value=process) as spawn, \
                patch.object(ex.os, "killpg") as kill:
            with self.assertRaises(subprocess.TimeoutExpired):
                # Use the real launch logic with a fake process and fake signals.
                self.real_child(self.dest.parent, devices([0, 2]), 1)
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])
        self.assertEqual(spawn.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-0,GPU-2")
        self.assertEqual([c.args[0] for c in kill.call_args_list], [991, 991])


class SignatureTests(unittest.TestCase):
    def test_rounding_environment_affects_identity(self):
        key = "TORCHINDUCTOR_EMULATE_PRECISION_CASTS"
        with patch.dict(os.environ, {key: "0"}):
            before = ex._signature()
            os.environ[key] = "1"
            self.assertNotEqual(before, ex._signature())
