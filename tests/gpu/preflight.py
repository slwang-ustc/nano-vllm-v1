"""P0 checkpoint checks and opt-in, model-free device probes."""
import csv
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import subprocess
from uuid import UUID


def _shapes(cfg):
    """Expected unpacked dense Qwen3 parameters before tensor parallelism."""
    h, m, d = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q, kv = d * cfg["num_attention_heads"], d * cfg["num_key_value_heads"]
    shapes = {"model.embed_tokens.weight": [cfg["vocab_size"], h], "model.norm.weight": [h],
              "lm_head.weight": [cfg["vocab_size"], h]}
    layer = {"input_layernorm": [h], "post_attention_layernorm": [h],
             "self_attn.q_proj": [q, h], "self_attn.k_proj": [kv, h], "self_attn.v_proj": [kv, h],
             "self_attn.o_proj": [h, q], "self_attn.q_norm": [d], "self_attn.k_norm": [d],
             "mlp.gate_proj": [m, h], "mlp.up_proj": [m, h], "mlp.down_proj": [h, m]}
    for i in range(cfg["num_hidden_layers"]):
        shapes.update({f"model.layers.{i}.{key}.weight": shape for key, shape in layer.items()})
    return shapes


def inspect_model(model: str) -> dict:
    """Read tokenizer and shard headers on CPU. The fingerprint is not a weight checksum."""
    from safetensors import safe_open
    from tokenizers import Tokenizer

    root = Path(model).resolve()
    cfg = json.loads((root / "config.json").read_bytes())
    if (cfg.get("model_type") != "qwen3" or cfg.get("torch_dtype", cfg.get("dtype")) != "bfloat16"
            or cfg.get("hidden_act") != "silu" or cfg.get("attention_bias") is not False
            or cfg.get("quantization_config") or cfg.get("rope_scaling") or cfg.get("use_sliding_window")):
        raise ValueError("P0 requires a dense BF16 Qwen3 checkpoint without bias, sliding window or RoPE scaling")
    dims = {key: cfg[key] for key in ("vocab_size", "max_position_embeddings", "hidden_size", "intermediate_size",
                                      "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers")}
    if (any(type(v) is not int or v < 1 for v in dims.values())
            or cfg["num_attention_heads"] % cfg["num_key_value_heads"]):
        raise ValueError("Invalid Qwen3 dimensions")

    digest = sha256(str(root).encode())
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_bytes()) if index_path.exists() else None
    shards = sorted(root.glob("*.safetensors"))
    if not shards or (index is None and [s.name for s in shards] != ["model.safetensors"]):
        raise ValueError("Expected one model.safetensors or a sharded safetensors index")
    if index is not None and set(index["weight_map"].values()) != {p.name for p in shards}:
        raise ValueError("Missing or unexpected safetensors shards")
    shapes = _shapes(cfg)
    names = {}
    size = 0
    for shard in shards:
        info = shard.stat()
        digest.update(json.dumps((shard.name, info.st_size, info.st_mtime_ns)).encode())
        with safe_open(shard, framework="numpy") as weights:
            for key in weights.keys():
                if key in names or key not in shapes:
                    raise ValueError(f"Duplicate or unexpected weight {key} in {shard.name}")
                tensor = weights.get_slice(key)
                if tensor.get_dtype() != "BF16" or tensor.get_shape() != shapes[key]:
                    raise ValueError(f"Invalid shape or dtype for {key} in {shard.name}")
                size += 2 * prod(shapes[key])
                names[key] = shard.name
    # HF may omit the second name for a shared embedding / output projection.
    if cfg.get("tie_word_embeddings") and "lm_head.weight" not in names:
        del shapes["lm_head.weight"]
    if missing := shapes.keys() - names.keys():
        raise ValueError(f"Missing model weights, including {min(missing)}")
    if index is not None and (names != index["weight_map"] or index.get("metadata", {}).get("total_size", size) != size):
        raise ValueError("Tensor mapping or total size does not match the index")

    tok_cfg = json.loads((root / "tokenizer_config.json").read_bytes())
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode("Nano-vLLM 中文", add_special_tokens=False).ids
    eos = tok_cfg["eos_token"]
    eos_id = tok.token_to_id(eos if isinstance(eos, str) else eos["content"])
    if not ids or eos_id is None or eos_id != cfg["eos_token_id"] or max(tok.get_vocab().values()) >= cfg["vocab_size"]:
        raise ValueError("Invalid tokenizer IDs or EOS does not match the model")
    for name in ("config.json", index_path.name, "tokenizer_config.json", "tokenizer.json"):
        if (root / name).exists():
            digest.update((root / name).read_bytes())
    shared = cfg.get("tie_word_embeddings") and "lm_head.weight" in names
    unique = size - 2 * cfg["vocab_size"] * cfg["hidden_size"] if shared else size
    return dict(**dims, model=str(root), torch_dtype="bfloat16", num_shards=len(shards), unique_weight_bytes=unique,
                num_tensors=len(names), weight_bytes=size, tie_word_embeddings=cfg["tie_word_embeddings"],
                fingerprint=digest.hexdigest())


def _query(index, query):
    return subprocess.check_output(["nvidia-smi", "-i", str(index), query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).strip()


def select_devices(indices: list[int]) -> list[dict]:
    """Check requested physical indices only. This idle snapshot does not reserve a GPU."""
    if (not indices or any(type(i) is not int or i not in range(4) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Choose distinct GPU indices in 0–3")
    masks = {}
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        raw = os.getenv(name)
        if raw is None or (name == "NVIDIA_VISIBLE_DEVICES" and raw == "all"):
            continue
        allowed = [s.strip() for s in raw.split(",")]
        if len(set(allowed)) != len(allowed):
            raise RuntimeError(f"Duplicate entries in {name}")
        if all(s.isdecimal() for s in allowed):
            if any(str(i) not in allowed for i in indices):
                raise RuntimeError(f"Selected GPUs excluded by {name}")
        elif all(s.startswith("GPU-") for s in allowed):
            masks[name] = allowed
        else:
            raise RuntimeError(f"Respecting disabled or unsupported device mask {name}={raw!r}")
    devices = []
    for i in indices:
        fields = "index,uuid,name,memory.free,memory.total,memory.used,utilization.gpu,driver_version,compute_mode"
        row = _query(i, "--query-gpu=" + fields)
        if len(row.splitlines()) != 1:
            raise RuntimeError(f"Expected exactly one GPU {i} from nvidia-smi")
        index, uuid, label, free, total, used, util, driver, mode = next(csv.reader([row], skipinitialspace=True))
        if int(index) != i or not uuid.startswith("GPU-") or any(g["uuid"] == uuid for g in devices):
            raise RuntimeError(f"Unexpected GPU identity for physical index {i}")
        for name, allowed in masks.items():
            if uuid not in allowed:
                raise RuntimeError(f"GPU {i} excluded by {name}")
        if (mode not in ("Default", "Exclusive_Process") or int(used) >= 512 or int(util) != 0
                or _query(i, "--query-compute-apps=pid")):
            raise RuntimeError(f"GPU {i} is busy or unavailable ({used} MiB used, {util}%, mode={mode})")
        devices.append(dict(index=i, uuid=uuid, name=label, memory_free_mib=int(free),
                            memory_total_mib=int(total), memory_used_mib=int(used), driver_version=driver))
    return devices


def _probe_ops(device):
    """Two rows of 257 and 3 tokens, with reversed pages and one sentinel write."""
    import torch
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    from nanovllm.layers.attention import store_kvcache

    mat = torch.ones(16, 16, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(mat @ mat, mat * 16, atol=0, rtol=0)
    rng = torch.Generator(device="cpu").manual_seed(100)

    def sample(n, h):
        return torch.randn(n, h, 128, generator=rng, device="cpu").bfloat16().to(device)

    def ids(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    q, k, v = sample(260, 4), sample(261, 2), sample(261, 2)
    kc = torch.zeros((3, 256, 2, 128), device=device, dtype=q.dtype)
    vc = torch.zeros_like(kc)
    slots = [*range(256, 512), 0, 512, 513, 514]
    store_kvcache(k, v, kc, vc, ids(slots + [-1]))
    for actual, rows in ((kc, k), (vc, v)):
        expected = torch.zeros_like(actual, device="cpu").flatten(0, 1)
        expected[slots] = rows[:-1].cpu()
        torch.testing.assert_close(actual.cpu().flatten(0, 1), expected, rtol=0, atol=0)

    def dense(start, end):
        query, key, value = [t[start:end].cpu().float().transpose(0, 1) for t in (q, k, v)]
        return torch.nn.functional.scaled_dot_product_attention(
            query, key.repeat_interleave(2, 0), value.repeat_interleave(2, 0), is_causal=True).transpose(0, 1)

    expected = torch.cat((dense(0, 257), dense(257, 260)))
    offsets, pages = ids([0, 257, 260]), ids([[1, 0], [2, -1]])
    flat = flash_attn_varlen_func(q, k[:-1], v[:-1], offsets, offsets, 257, 257, causal=True)
    mixed = flash_attn_varlen_func(q[[256, 258, 259]], kc, vc, ids([0, 1, 3]), offsets, 2, 257,
                                  causal=True, block_table=pages)
    decode = flash_attn_with_kvcache(q[[256, 259]].unsqueeze(1), kc, vc, cache_seqlens=ids([257, 3]),
                                     causal=True, block_table=pages).squeeze(1)
    errors = {}
    for name, actual, ref in (("varlen", flat, expected), ("paged", mixed, expected[[256, 258, 259]]),
                              ("decode", decode, expected[[256, 259]])):
        result = actual.cpu().float()
        torch.testing.assert_close(result, ref, atol=0.01, rtol=0.01)
        errors[name] = (result - ref).abs().max().item()
    return errors


def run_probes() -> dict:
    """Run in an isolated process masked to UUIDs from select_devices()."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not 1 <= len(mask) <= 4 or len(set(mask)) != len(mask) or not all(s.startswith("GPU-") for s in mask):
        raise ValueError("Explicit GPU UUIDs required for the probe process")
    expected = [UUID(s[4:]) for s in mask]
    import torch
    if torch.cuda.device_count() != len(mask):
        raise RuntimeError("CUDA device count differs from the selected mask")
    devices, tensors = [], []
    for rank, uuid in enumerate(expected):
        with torch.cuda.device(rank):
            props = torch.cuda.get_device_properties(rank)
            # PyTorch exposes CUuuid bytes on some builds and text on others.
            value = props.uuid
            actual = UUID(bytes=bytes(value.bytes)) if hasattr(value, "bytes") else UUID(str(value).removeprefix("GPU-"))
            if actual != uuid:
                raise RuntimeError(f"CUDA device identity mismatch at rank {rank}")
            errors = _probe_ops(f"cuda:{rank}")
            devices.append(dict(rank=rank, uuid=mask[rank], name=props.name, attention_max_abs=errors))
            tensors.append(torch.full((8,), rank + 1, dtype=torch.bfloat16, device=f"cuda:{rank}"))
    if len(tensors) > 1:
        torch.cuda.nccl.all_reduce(tensors)
        for t in tensors:
            torch.testing.assert_close(t, torch.full_like(t, sum(range(1, len(mask) + 1))), rtol=0, atol=0)
    return dict(devices=devices, nccl_version=torch.cuda.nccl.version(), nccl_all_reduce=len(tensors) > 1,
                torch=torch.__version__, cuda=torch.version.cuda)
