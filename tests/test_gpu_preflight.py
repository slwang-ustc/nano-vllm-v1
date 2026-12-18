"""GPU preflight tests. Never invoke device utilities, CUDA or model loading."""
from contextlib import nullcontext
import json
from math import prod
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from tests.gpu import preflight as pf


def gpu_id(i):
    return f"GPU-{UUID(int=i+1)}"


class DeviceTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        cmd = patch.object(pf.subprocess, "check_output", side_effect=self.answer)
        self.call = cmd.start()
        self.addCleanup(cmd.stop)
        self.used = 5
        self.pid = ""

    def answer(self, args, **kwargs):
        self.assertEqual(args[:2], ["nvidia-smi", "-i"])
        i = int(args[2])
        if args[3] == "--query-compute-apps=pid":
            return self.pid
        return f"{i}, {gpu_id(i)}, RTX A6000, 48000, 49140, {self.used}, 0, 580, Default\n"

    def test_only_selected_indices_in_requested_order(self):
        os.environ.update(CUDA_VISIBLE_DEVICES="0,1,3", NVIDIA_VISIBLE_DEVICES=f"{gpu_id(3)},{gpu_id(0)}")
        devices = pf.select_devices([3, 0])
        self.assertEqual([row["uuid"] for row in devices], [gpu_id(3), gpu_id(0)])
        self.assertEqual([c.args[0][2] for c in self.call.call_args_list], ["3", "3", "0", "0"])
        json.dumps(devices)

    def test_invalid_or_masked_indices(self):
        for indices in ([], [4], [1, 1], [-1], [True]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                pf.select_devices(indices)
        for mask in ("", "-1", "0,-1,2", "0,1", "0,2,2"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask), self.assertRaises(RuntimeError):
                pf.select_devices([2])
        self.call.assert_not_called()
        with patch.dict(os.environ, NVIDIA_VISIBLE_DEVICES=gpu_id(1)), self.assertRaisesRegex(RuntimeError, "excluded"):
            pf.select_devices([0])

    def test_busy_memory_or_active_process(self):
        for self.used, self.pid in ((5, "123"), (900, "")):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                pf.select_devices([0])

    def test_probe_requires_matching_uuids_and_reduces_in_place(self):
        fake = Mock(__version__="test")
        fake.testing.assert_close = Mock()
        fake.cuda.device.return_value = nullcontext()
        fake.cuda.device_count.return_value = 2
        fake.cuda.get_device_properties.side_effect = [
            SimpleNamespace(uuid=SimpleNamespace(bytes=list(UUID(int=1).bytes)), name="a"),
            SimpleNamespace(uuid=gpu_id(1), name="b"),
        ]
        with patch.dict("sys.modules", torch=fake), patch.object(pf, "_probe_ops", return_value={}):
            with self.assertRaises(ValueError):
                pf.run_probes()
            os.environ["CUDA_VISIBLE_DEVICES"] = f"{gpu_id(0)},{gpu_id(1)}"
            self.assertTrue(pf.run_probes()["nccl_all_reduce"])
            fake.cuda.nccl.all_reduce.assert_called_once()
            self.assertEqual(fake.testing.assert_close.call_count, 2)
            fake.cuda.get_device_properties.side_effect = [SimpleNamespace(uuid=gpu_id(2))]
            with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                pf.run_probes()


class ModelTests(unittest.TestCase):
    def setUp(self):
        try:
            from safetensors import SafetensorError
            from tokenizers import Tokenizer, models
        except ImportError:
            self.skipTest("CPU tokenizers and safetensors required")
        self.header_error = SafetensorError
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = dict(model_type="qwen3", torch_dtype="bfloat16", attention_bias=False, hidden_act="silu",
                   num_attention_heads=2, num_key_value_heads=1, hidden_size=4, head_dim=2,
                   intermediate_size=4, num_hidden_layers=1, tie_word_embeddings=False,
                   max_position_embeddings=128, vocab_size=8, eos_token_id=1)
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "[EOS]"}))
        Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")).save(str(self.root / "tokenizer.json"))
        self.shard = self.root / "weights.safetensors"
        self.index = self.root / "model.safetensors.index.json"
        self.shapes = pf._shapes(cfg)
        self.write_shard()

    def write_shard(self):
        offset = 0
        header = {}
        for name, shape in self.shapes.items():
            end = offset + 2 * prod(shape)
            header[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
            offset = end
        data = json.dumps(header).encode()
        self.shard.write_bytes(struct.pack("<Q", len(data)) + data + bytes(offset))
        self.index.write_text(json.dumps({"weight_map": dict.fromkeys(header, self.shard.name)}))

    def test_header_fingerprint_and_truncation(self):
        before = pf.inspect_model(self.root)
        self.assertEqual(before["num_tensors"], 14)
        json.dumps(before)
        self.assertEqual(before, pf.inspect_model(self.root))
        self.index.write_text(self.index.read_text() + "\n")
        self.assertNotEqual(before["fingerprint"], pf.inspect_model(self.root)["fingerprint"])
        self.shard.write_bytes(self.shard.read_bytes()[:-1])
        with self.assertRaises(self.header_error):
            pf.inspect_model(self.root)

    def test_reject_missing_or_malformed_weight_even_if_index_agrees(self):
        self.shapes["lm_head.weight"] = [4, 4]
        self.write_shard()
        with self.assertRaisesRegex(ValueError, "shape"):
            pf.inspect_model(self.root)
        del self.shapes["lm_head.weight"]
        self.write_shard()
        with self.assertRaisesRegex(ValueError, "Missing model weights"):
            pf.inspect_model(self.root)

    def test_reject_inconsistent_index_and_eos(self):
        self.index.write_text(json.dumps({"weight_map": {"bad": self.shard.name}}))
        with self.assertRaisesRegex(ValueError, "index"):
            pf.inspect_model(self.root)
        self.write_shard()
        (self.root / "tokenizer_config.json").write_text('{"eos_token": "[UNK]"}')
        with self.assertRaisesRegex(ValueError, "EOS"):
            pf.inspect_model(self.root)
