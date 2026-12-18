from __future__ import annotations

from contextlib import ExitStack
from io import BufferedReader
from typing import Callable, TYPE_CHECKING

import torch
import torch.distributed as dist

from nanovllm.engine.ipc import BatchPreparationError, BatchWriter, StepBatch, StepRow, receive_batch, send_batch
from nanovllm.utils.context import set_context, get_context, reset_context

if TYPE_CHECKING:
    from nanovllm.config import Config
    from nanovllm.engine.sequence import Sequence


def _to_cuda(values, dtype=torch.int32):
    # The default device is CUDA during warmup. Only CPU tensors can be pinned.
    return torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True).cuda(non_blocking=True)


class ModelRunner:

    def __init__(self, config: Config, rank: int, connection: BufferedReader | list[BatchWriter], *,
                 on_phase: Callable[[str], None] = lambda phase: None):
        from nanovllm.layers.sampler import Sampler
        from nanovllm.models.qwen3 import Qwen3ForCausalLM
        from nanovllm.utils.loader import load_model

        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.connection = connection

        with ExitStack() as resources:
            if rank:
                resources.callback(connection.close)
            torch.cuda.set_device(rank)
            on_phase("device")
            dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
            # Only destroy a group we successfully created, even on partial startup.
            resources.callback(dist.destroy_process_group)
            with ExitStack() as defaults:
                defaults.callback(torch.set_default_dtype, torch.get_default_dtype())
                torch.set_default_dtype(hf_config.torch_dtype)
                defaults.enter_context(torch.device("cuda"))
                self.model = Qwen3ForCausalLM(hf_config)
                load_model(self.model, config.model)
                self.sampler = Sampler()
                on_phase("model")
                self.warmup_model()
                self.allocate_kv_cache(on_phase)
                on_phase("cache")
                if not self.enforce_eager:
                    self.capture_cudagraph()
            self._resources = resources.pop_all()

    def exit(self):
        try:
            if not self.enforce_eager:
                del self.graphs, self.graph_pool
            torch.cuda.synchronize()
        finally:
            self._resources.close()

    def loop(self):
        try:
            while (batch := receive_batch(self.connection)) is not None:
                self.run(batch)
        finally:
            self.exit()

    def call(self, method_name: str, seqs: list[Sequence] | None = None):
        if method_name == "exit":
            try:
                send_batch(self.connection, None)
            finally:
                self.exit()
            return
        if method_name != "run" or not seqs:
            raise ValueError("Expected run with a nonempty batch, or exit")
        try:
            batch = StepBatch.from_sequences(seqs)
            temperatures = [seqs[i].temperature for i in batch.sample_indices]
        except Exception as exc:
            raise BatchPreparationError(str(exc)) from exc
        send_batch(self.connection, batch)
        return self.run(batch, temperatures)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        config = self.config
        length = min(config.max_num_batched_tokens, config.max_model_len)
        count = min(config.max_num_batched_tokens // length, config.max_num_seqs)
        # Explicitly profile the head and sampler even though KV is not allocated yet.
        rows = [StepRow([0] * length, 0, []) for _ in range(count)]
        self.run(StepBatch(rows, list(range(count)), False), [1.0] * count)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self, on_phase: Callable[[str], None] = lambda phase: None):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
        blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        if self.world_size > 1:
            # Physical block IDs are shared across ranks, including the smallest cache.
            limit = torch.tensor(blocks, dtype=torch.int64, device="cuda")
            on_phase("profile")
            dist.all_reduce(limit, op=dist.ReduceOp.MIN)
            blocks = limit.item()
        if blocks <= 0:
            raise RuntimeError("Insufficient GPU memory for a KV cache block on all ranks")
        config.num_kvcache_blocks = blocks
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_model_input(self, batch: StepBatch):
        input_ids, positions, slot_mapping = [], [], []
        cu_seqlens_q, cu_seqlens_k = [0], [0]
        max_seqlen_q = max_seqlen_k = 0
        context_lens = []
        block_tables = None
        for token_ids, cached, table in batch.rows:
            n = len(token_ids)
            end = cached + n
            input_ids.extend(token_ids)
            positions.extend(range(cached, end))
            context_lens.append(end)
            cu_seqlens_q.append(cu_seqlens_q[-1] + n)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(n, max_seqlen_q)
            max_seqlen_k = max(end, max_seqlen_k)
            if not table:  # warmup
                continue
            for i in range(cached // self.block_size, (end - 1) // self.block_size + 1):
                offset = (table[i] - i) * self.block_size
                first = max(cached, i * self.block_size)
                last = min(end, (i + 1) * self.block_size)
                slot_mapping.extend(range(offset + first, offset + last))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            width = max(len(row.block_table) for row in batch.rows)
            block_tables = _to_cuda([row.block_table + [-1] * (width - len(row.block_table))
                                     for row in batch.rows])
        set_context(_to_cuda(cu_seqlens_q), _to_cuda(cu_seqlens_k), max_seqlen_q, max_seqlen_k,
                    _to_cuda(slot_mapping), _to_cuda(context_lens), block_tables, _to_cuda(batch.sample_indices))
        return _to_cuda(input_ids, torch.int64), _to_cuda(positions, torch.int64)

    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, decode_only: bool):
        context = get_context()
        bs = input_ids.size(0)
        if self.enforce_eager or not decode_only or context.block_tables is None or bs > self.graph_bs[-1]:
            return self.model(input_ids, positions)

        bucket = next(x for x in self.graph_bs if x >= bs)
        graph_vars = self.graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].fill_(1)
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        self.graphs[bucket].replay()
        return graph_vars["outputs"][:bs]

    @torch.inference_mode()
    def run(self, batch: StepBatch, temperatures: list[float] | None = None) -> tuple[list[int], list[int]]:
        try:
            input_ids, positions = self.prepare_model_input(batch)
            hidden = self.run_model(input_ids, positions, batch.decode_only)
            # Every rank writes KV, but a batch of unfinished chunks needs no
            # vocabulary projection, cross-rank gather or sampling.
            if not batch.sample_indices:
                return [], []
            logits = self.model.compute_logits(hidden)
            if self.rank:
                return [], []
            scales = _to_cuda(temperatures, torch.float32)
            return self.sampler(logits, scales).tolist(), batch.sample_indices
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(config.max_num_seqs, config.max_num_batched_tokens, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        # Capture and padded rows must never modify the KV cache. They read one
        # valid slot and their outputs are discarded before the LM head.
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.ones(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [n for n in (1, 2, 4, 8, *range(16, max_bs, 16)) if n < max_bs] + [max_bs]
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            try:
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                with torch.cuda.graph(graph, self.graph_pool):
                    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[bs] = graph
                torch.cuda.synchronize()
            finally:
                reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
