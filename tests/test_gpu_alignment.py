"""CPU-only coverage for the test worker's temporary arithmetic controls."""
from contextlib import ExitStack
import sys
import unittest
from unittest.mock import patch

from tests.gpu.alignment import arithmetic_mode


class ModeTests(unittest.TestCase):
    def test_native_and_argument_validation_do_not_import_torch(self):
        with patch.dict(sys.modules, torch=None):
            with arithmetic_mode("native"):
                pass
            with self.assertRaisesRegex(ValueError, "Unknown arithmetic"):
                with arithmetic_mode("typo"):
                    pass


class AlignedTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU PyTorch required for arithmetic tests")
        self.torch = torch
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules))
        stack.enter_context(patch.object(torch, "compile", lambda f: f))
        stack.enter_context(patch.object(torch.distributed, "get_rank", return_value=0))
        stack.enter_context(patch.object(torch.distributed, "get_world_size", return_value=1))
        stack.enter_context(torch.no_grad())
        from nanovllm.layers.activation import SiluAndMul
        from nanovllm.layers.layernorm import RMSNorm
        from nanovllm.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
        self.norm, self.activation = RMSNorm, SiluAndMul
        self.qkv, self.merged = QKVParallelLinear, MergedColumnParallelLinear

    def test_restore_original_and_inherited_methods_even_after_exception(self):
        classes = (self.norm, self.activation, self.qkv, self.merged)

        def methods():
            return [(cls.forward, "forward" in vars(cls)) for cls in classes]

        initial = methods()
        with arithmetic_mode("native"):
            self.assertEqual(methods(), initial)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with arithmetic_mode("aligned"):
                for (fn, _), (original, _) in zip(methods(), initial):
                    self.assertIsNot(fn, original)
                raise RuntimeError("injected")
        self.assertEqual(methods(), initial)

    def test_bf16_residual_norm_and_activation_rounding(self):
        torch = self.torch
        rng = torch.Generator(device="cpu").manual_seed(11)
        x, skip, up = [torch.randn(32, 8, generator=rng).bfloat16() for _ in range(3)]
        norm = self.norm(8).bfloat16()
        norm.weight.copy_(up[0])

        def normalized(y):
            y = y.float()
            return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.eps)

        state = skip + x
        z = normalized(state)
        expected = z.bfloat16() * norm.weight
        silu = torch.nn.functional.silu
        activation = silu(x) * up
        # Ensure these fixtures distinguish each rounding boundary.
        self.assertFalse(torch.equal(expected, normalized(skip.float() + x.float()).bfloat16() * norm.weight))
        self.assertFalse(torch.equal(expected, (z * norm.weight).bfloat16()))
        self.assertFalse(torch.equal(activation, (silu(x.float()) * up).bfloat16()))
        with arithmetic_mode("aligned"):
            output, residual = norm(x, skip)
            self.assertTrue(torch.equal(residual, state))
            self.assertTrue(torch.equal(output, expected))
            self.assertTrue(torch.equal(norm(state), expected))
            self.assertTrue(torch.equal(self.activation()(torch.cat([x, up], -1)), activation))

    def test_packed_weights_are_split_from_each_layers_geometry(self):
        torch = self.torch
        linear = torch.nn.functional.linear
        x = torch.arange(6).view(2, 3).float()
        with arithmetic_mode("aligned"):
            for layer, sizes in (
                (self.qkv(3, 2, 4, 2, bias=True), [8, 4, 4]),
                (self.qkv(3, 128, 40, 8), [5120, 1024, 1024]),
                (self.merged(3, [5, 7]), [5, 7]),
            ):
                layer.weight.copy_(torch.arange(layer.weight.numel()).view_as(layer.weight))
                if layer.bias is not None:
                    layer.bias.copy_(torch.arange(layer.bias.numel()))
                expected = linear(x, layer.weight, layer.bias)
                with patch.object(torch.nn.functional, "linear", wraps=linear) as calls:
                    self.assertTrue(torch.equal(layer(x), expected))
                self.assertEqual([c.args[1].size(0) for c in calls.call_args_list], sizes)
                layer.tp_size = 2
                with self.assertRaisesRegex(ValueError, "TP=1"):
                    layer(x)
