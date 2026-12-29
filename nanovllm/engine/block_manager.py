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
    """Index full blocks immediately. Only the current batch can reuse pending writes."""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("KV cache block count and size must be positive")
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        # Each inner dict is an ordered set of physical copies, oldest first.
        self.hash_to_block_ids: dict[int, dict[int, None]] = {}
        self.pending_block_ids: set[int] = set()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @property
    def capacity(self) -> int:
        """Total KV token slots, including those in use."""
        return len(self.blocks) * self.block_size

    @staticmethod
    def compute_hash(token_ids: list[int], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
        return h.intdigest()

    def get_prefix_cached_blocks(self, seq: Sequence) -> list[int]:
        """Match indexed prefixes, including pending writes, leaving one token for logits."""
        assert not seq.block_table
        prefix_cached_blocks = []
        h = -1
        for i in range((len(seq) - 1) // self.block_size):
            tokens = seq.block(i)
            h = self.compute_hash(tokens, h)
            block_ids = self.hash_to_block_ids.get(h)
            if not block_ids:
                break
            block_id = None
            for bid in reversed(block_ids):
                if self.blocks[bid].token_ids == tokens:
                    block_id = bid
                    break
            if block_id is None:
                break
            prefix_cached_blocks.append(block_id)
        return prefix_cached_blocks

    def can_allocate(self, prefix_cached_blocks: list[int], num_new_tokens: int) -> bool:
        """Count idle prefix hits and new blocks against the free pool."""
        num_cached_free_blocks = sum(self.blocks[i].ref_count == 0 for i in prefix_cached_blocks)
        num_new_blocks = (num_new_tokens + self.block_size - 1) // self.block_size
        return num_cached_free_blocks + num_new_blocks <= len(self.free_block_ids)

    def allocate(self, seq: Sequence, prefix_cached_blocks: list[int]) -> int:
        """Pin prefix blocks before reserving writes. Return tokens shared within this step."""
        intra_batch_tokens = 0
        for block_id in prefix_cached_blocks:
            block = self.blocks[block_id]
            if block_id in self.pending_block_ids:
                intra_batch_tokens += self.block_size
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            block.ref_count += 1
            seq.block_table.append(block_id)
        seq.num_cached_tokens = len(prefix_cached_blocks) * self.block_size
        self.may_append(seq)
        return intra_batch_tokens

    def append_capacity(self, seq: Sequence) -> int:
        return (len(seq.block_table) + len(self.free_block_ids)) * self.block_size - seq.num_cached_tokens

    def can_append(self, seq: Sequence, num_new_tokens: int) -> bool:
        return num_new_tokens <= self.append_capacity(seq)

    def may_append(self, seq: Sequence):
        """Reserve writes and index only blocks that this forward pass will fill."""
        while len(seq.block_table) * self.block_size < seq.num_context_tokens:
            block_id = self.free_block_ids.popleft()
            block = self.blocks[block_id]
            assert block.ref_count == 0
            if block.hash != -1:
                block_ids = self.hash_to_block_ids[block.hash]
                del block_ids[block_id]
                if not block_ids:
                    del self.hash_to_block_ids[block.hash]
            block.hash = -1
            block.token_ids = []
            block.ref_count = 1
            self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # Include a partial block completed by this chunk, but never the unfinished tail.
        # The writer stays scheduled. Each layer stores the batch's KV before attention.
        for i in range(seq.num_cached_blocks, seq.num_context_tokens // self.block_size):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            assert block.ref_count == 1 and block.hash == -1
            previous = self.blocks[seq.block_table[i - 1]].hash if i else -1
            assert i == 0 or previous != -1
            block.token_ids = seq.block(i)
            block.hash = self.compute_hash(block.token_ids, previous)
            self.pending_block_ids.add(block_id)
            self.hash_to_block_ids.setdefault(block.hash, {})[block_id] = None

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
