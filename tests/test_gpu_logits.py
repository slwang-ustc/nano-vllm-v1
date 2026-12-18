"""CPU-only checks for GPU reference alignment, persistence and verdicts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.gpu.logits import _reference_logits, build_reference, compare_logits, load_logits, save_logits


class LogitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU PyTorch required for logit comparisons")
        cls.torch = torch

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.case = SimpleNamespace(name="mixed", prompts=[[2, 1], [4]], outputs=[[3, 2, 7], [1]])

    def test_teacher_forcing_matches_independent_prefixes(self):
        torch = self.torch
        calls = []

        class CausalModel:
            device = "cpu"
            config = SimpleNamespace(vocab_size=8)

            def eval(self):
                return self

            def to(self, device):
                assert device == "cuda:0"  # Capture the target without using it.
                return self

            def __call__(self, *, input_ids, use_cache, logits_to_keep):
                calls.append((input_ids.tolist(), use_cache, logits_to_keep, torch.is_grad_enabled()))
                sums = input_ids.cumsum(dim=1)[:, -logits_to_keep:]
                return SimpleNamespace(logits=(sums[..., None] + torch.arange(8)).bfloat16())

        loader = Mock(return_value=(CausalModel(), {}))
        hf = SimpleNamespace(Qwen3ForCausalLM=SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"transformers": hf}):
            result = build_reference("local-model", [self.case], self.path)
        self.assertEqual(result["samples"], 4)
        self.assertEqual((result["mode"], result["dtype"], result["use_cache"]),
                         ("bulk", "bfloat16", False))
        self.assertTrue(loader.call_args.kwargs["local_files_only"])
        self.assertTrue(loader.call_args.kwargs["use_safetensors"])
        self.assertEqual(calls, [([[2, 1, 3, 2]], False, 3, False), ([[4]], False, 1, False)])
        matrices = load_logits(self.path, self.case)
        for prompt, forced, matrix in zip(self.case.prompts, self.case.outputs, matrices, strict=True):
            self.assertEqual(matrix.dtype, torch.float32)
            self.assertEqual(matrix.device.type, "cpu")
            for j, row in enumerate(matrix):
                expected = sum(prompt + forced[:j]) + torch.arange(8, dtype=torch.float32)
                torch.testing.assert_close(row, expected)

    def test_cached_steps_and_cold_prefixes_match_bulk_and_reset_between_requests(self):
        torch = self.torch
        calls = []

        class CausalModel:
            device = "cpu"
            config = SimpleNamespace(vocab_size=8)

            def __call__(self, *, input_ids, use_cache, logits_to_keep, past_key_values=None):
                history = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], 1)
                calls.append((input_ids[0].tolist(), use_cache, logits_to_keep, past_key_values is not None))
                logits = history.cumsum(1)[:, -logits_to_keep:, None] + torch.arange(8)
                return SimpleNamespace(logits=logits.float(), past_key_values=history if use_cache else None)

        model = CausalModel()
        prompts = list(zip(self.case.prompts, self.case.outputs, strict=True))
        expected = [_reference_logits(model, p, o) for p, o in prompts]
        for mode, expected_calls in (
            ("incremental", [([2, 1], True, 1, False), ([3], True, 1, True),
                             ([2], True, 1, True), ([4], True, 1, False)]),
            ("prefix", [([2, 1], False, 1, False), ([2, 1, 3], False, 1, False),
                        ([2, 1, 3, 2], False, 1, False), ([4], False, 1, False)]),
        ):
            with self.subTest(mode=mode):
                calls.clear()
                actual = [_reference_logits(model, p, o, mode=mode) for p, o in prompts]
                self.assertEqual(calls, expected_calls)
                torch.testing.assert_close(actual, expected)

    def test_no_silent_fallback_for_bad_shapes_or_missing_kv(self):
        torch = self.torch
        model = Mock(device="cpu", config=SimpleNamespace(vocab_size=8))
        model.return_value = SimpleNamespace(logits=torch.ones(1, 1, 8), past_key_values=None)
        with self.assertRaisesRegex(ValueError, "cache"):
            _reference_logits(model, [1], [2, 3], mode="incremental")
        model.return_value.past_key_values = SimpleNamespace(get_seq_length=lambda: 1)
        with self.assertRaisesRegex(ValueError, "cache length"):
            _reference_logits(model, [1], [2, 3], mode="incremental")
        model.return_value = SimpleNamespace(logits=torch.ones(1, 2, 8))
        for mode in ("prefix", "incremental"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "shape"):
                _reference_logits(model, [1], [2, 3], mode=mode)

    def test_invalid_token_ids_are_rejected_before_model_call(self):
        model = Mock(device="cpu", config=SimpleNamespace(vocab_size=8))
        for prompt, forced in (([1], [8]), ([-1], [1]), ([], [2]), ([2], [])):
            with self.subTest(prompt=prompt, forced=forced), self.assertRaises(ValueError):
                _reference_logits(model, prompt, forced)
        model.assert_not_called()

    def test_fp32_metadata_and_bad_options(self):
        torch = self.torch
        model = Mock(device="cpu", config=SimpleNamespace(vocab_size=8))
        precision = torch.get_float32_matmul_precision()
        model.return_value = SimpleNamespace(logits=torch.ones(1, 1, 8), past_key_values=object())
        loader = Mock(return_value=(model, {}))
        hf = SimpleNamespace(Qwen3ForCausalLM=SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"transformers": hf}):
            for bad in (dict(mode="unknown"), dict(dtype="float16")):
                with self.assertRaises(ValueError):
                    build_reference("unused", [self.case], self.path, **bad)
            loader.assert_not_called()
            meta = build_reference("unused", [self.case], self.path, mode="incremental", dtype="float32")
        self.assertEqual(torch.get_float32_matmul_precision(), precision)
        self.assertEqual(loader.call_args.kwargs["torch_dtype"], torch.float32)
        self.assertEqual((meta["mode"], meta["dtype"], meta["use_cache"], meta["attention"]),
                         ("incremental", "float32", True, "sdpa"))
        self.assertEqual(meta["samples"], 4)

    def test_float32_disables_tf32_and_restores_precision_after_error(self):
        torch = self.torch
        model = Mock(device="cpu", config=SimpleNamespace(vocab_size=8), side_effect=ValueError("bad forward"))
        loader = Mock(return_value=(model, {}))
        hf = SimpleNamespace(Qwen3ForCausalLM=SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"transformers": hf}), \
                patch.object(torch, "get_float32_matmul_precision", return_value="high"), \
                patch.object(torch, "set_float32_matmul_precision") as precision, \
                self.assertRaisesRegex(ValueError, "bad forward"):
            build_reference("unused", [self.case], self.path, dtype="float32")
        self.assertEqual([call.args[0] for call in precision.call_args_list], ["highest", "high"])

    def test_partial_weight_load_fails_before_device_transfer(self):
        model = Mock()
        loader = Mock(return_value=(model, {"missing_keys": ["model.embed_tokens.weight"]}))
        hf = SimpleNamespace(Qwen3ForCausalLM=SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"transformers": hf}), self.assertRaisesRegex(ValueError, "missing_keys"):
            build_reference("local-model", [self.case], self.path)
        model.eval.assert_not_called()
        self.assertFalse(list(self.path.iterdir()))

    def test_reject_invalid_files_and_preserve_existing_result(self):
        torch = self.torch
        matrices = [torch.zeros(3, 8), torch.ones(1, 8)]
        save_logits(self.path, self.case, matrices)
        filename = self.path / "mixed.npz"
        original = filename.read_bytes()
        for invalid in (matrices[::-1], matrices[:1], [matrices[0], torch.ones(1, 7)],
                        [matrices[0], torch.full((1, 8), float("nan"))]):
            with self.assertRaises(ValueError):
                save_logits(self.path, self.case, invalid)
        with patch.object(np, "savez", side_effect=OSError("disk full")), self.assertRaises(OSError):
            save_logits(self.path, self.case, matrices)
        self.assertEqual(filename.read_bytes(), original)
        self.assertEqual(list(self.path.iterdir()), [filename])
        np.savez(filename, np.zeros((3, 8), np.float32), np.zeros((1, 8), object))
        with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
            load_logits(self.path, self.case)

    def test_numeric_and_top1_verdicts_are_independent(self):
        torch = self.torch
        ref = torch.tensor([0., 1., 2., 3., 4., 5., 5.001])
        same = compare_logits(ref, ref)
        self.assertTrue(same["passed"])
        self.assertEqual(same["top5_overlap"], 1)
        self.assertEqual(same["max_abs"], 0)
        json.dumps(same, allow_nan=False)
        switched = compare_logits(ref, ref[[0, 1, 2, 3, 4, 6, 5]])
        self.assertTrue(switched["numeric_passed"])
        self.assertFalse(switched["passed"])
        self.assertFalse(switched["tied_winner"])
        tied = compare_logits(ref, ref.clamp(max=5))
        self.assertTrue(tied["tied_winner"])
        self.assertFalse(tied["passed"])
        self.assertEqual((switched["reference_top1"], switched["actual_top1"]), (6, 5))
        self.assertAlmostEqual(switched["reference_margin"], 0.001, places=5)
        scaled = compare_logits(ref, 1.04 * ref)
        self.assertTrue(scaled["top1_match"])
        self.assertFalse(scaled["passed"])
        self.assertAlmostEqual(scaled["relative_l2"], 0.04, places=5)

    def test_bad_inputs_cannot_pass(self):
        torch = self.torch
        ref = torch.arange(10).float()
        for bad in (ref[:-1], ref[None], torch.zeros(10), torch.full((10,), float("inf")),
                    torch.full((10,), float("nan"))):
            with self.assertRaises(ValueError):
                compare_logits(bad, ref)
