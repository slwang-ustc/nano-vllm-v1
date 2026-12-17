from collections import deque

import numpy as np
import xxhash

from nanovllm.engine.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """Only full blocks whose forward pass has completed are prefix hits."""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("KV cache block count and size must be positive")
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @staticmethod
    def compute_hash(token_ids: list[int], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
        return h.intdigest()

    def get_cached_blocks(self, seq: Sequence) -> list[int]:
        """Read-only prefix probe. Leave one input token for the LM head."""
        assert not seq.block_table
        prefix = []
        h = -1
        for i in range((len(seq) - 1) // self.block_size):
            tokens = seq.block(i)
            h = self.compute_hash(tokens, h)
            block_id = self.hash_to_block_id.get(h)
            if block_id is None or self.blocks[block_id].token_ids != tokens:
                break
            prefix.append(block_id)
        return prefix

    def get_token_layout(self, seq: Sequence, prefix: list[int] | None = None) -> tuple[int, int, int]:
        """Return reusable active tokens, reusable idle tokens, and uncached tokens."""
        if prefix is None:
            prefix = self.get_cached_blocks(seq)
        idle = sum(self.blocks[i].ref_count == 0 for i in prefix)
        active = len(prefix) - idle
        return active * self.block_size, idle * self.block_size, len(seq) - len(prefix) * self.block_size

    def can_allocate(self, num_tokens: int) -> bool:
        return num_tokens <= len(self.free_block_ids) * self.block_size

    def allocate(self, seq: Sequence, prefix: list[int] | None = None):
        """Pin cached blocks before reusing any of the remaining idle slots."""
        if prefix is None:
            prefix = self.get_cached_blocks(seq)
        for block_id in prefix:
            block = self.blocks[block_id]
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            block.ref_count += 1
            seq.block_table.append(block_id)
        seq.num_cached_tokens = len(prefix) * self.block_size
        self.may_append(seq)

    def append_capacity(self, seq: Sequence) -> int:
        return (len(seq.block_table) + len(self.free_block_ids)) * self.block_size - seq.num_cached_tokens

    def can_append(self, seq: Sequence, num_new_tokens: int) -> bool:
        return num_new_tokens <= self.append_capacity(seq)

    def may_append(self, seq: Sequence):
        """Reserve private writable blocks without advertising them as hits."""
        while len(seq.block_table) * self.block_size < seq.num_context_tokens:
            block_id = self.free_block_ids.popleft()
            block = self.blocks[block_id]
            assert block.ref_count == 0
            # A second sequence can have committed the same hash in the same step.
            if self.hash_to_block_id.get(block.hash) == block_id:
                del self.hash_to_block_id[block.hash]
            block.hash = -1
            block.token_ids = []
            block.ref_count = 1
            self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

    def commit(self, seq: Sequence):
        """Publish the newly computed full blocks, excluding the sampled token."""
        for i in range(seq.num_cached_blocks, seq.num_context_tokens // self.block_size):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            assert block.ref_count == 1 and block.hash == -1
            previous = self.blocks[seq.block_table[i - 1]].hash if i else -1
            block.token_ids = seq.block(i)
            block.hash = self.compute_hash(block.token_ids, previous)
            self.hash_to_block_id[block.hash] = block_id

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            assert block.ref_count > 0
            block.ref_count -= 1
            if block.ref_count == 0:
                self.used_block_ids.remove(block_id)
                self.free_block_ids.append(block_id)
        seq.num_cached_tokens = 0
        seq.num_new_tokens = 0
        seq.block_table.clear()
