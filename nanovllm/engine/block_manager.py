from collections import deque

import numpy as np
import xxhash

from nanovllm.engine.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.pending_hash = -1
        self.token_ids = []


class BlockManager:
    """Committed prefixes persist across steps. Scheduled prefixes are local to one batch."""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("KV cache block count and size must be positive")
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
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

    def _lookup_blocks(self, seq: Sequence, count: int, batch_prefixes: dict[int, int] | None = None):
        assert not seq.block_table
        h = -1
        for i in range(count):
            tokens = seq.block(i)
            h = self.compute_hash(tokens, h)
            # Prefer a pinned producer to reclaiming an idle copy of the same prefix.
            block_id = batch_prefixes.get(h) if batch_prefixes else None
            if block_id is None:
                block_id = self.hash_to_block_id.get(h)
            yield block_id if block_id is not None and self.blocks[block_id].token_ids == tokens else None

    def missing_prefix_tokens(self, seq: Sequence, count: int) -> int:
        """How far a producer must write to fill all gaps in the first count blocks."""
        # Later blocks can survive eviction of an earlier block. Only preflight
        # may look past a gap. At admission we require a contiguous prefix.
        missing = 0
        for i, block_id in enumerate(self._lookup_blocks(seq, count)):
            if block_id is None:
                missing = (i + 1) * self.block_size
        return missing

    def get_cached_blocks(self, seq: Sequence, batch_prefixes: dict[int, int] | None = None) -> list[int]:
        """Match full prefix blocks, leaving at least one input token for the LM head."""
        prefix = []
        for block_id in self._lookup_blocks(seq, (len(seq) - 1) // self.block_size, batch_prefixes):
            if block_id is None:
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

    def allocate(self, seq: Sequence, prefix: list[int] | None = None,
                 batch_prefixes: dict[int, int] | None = None) -> int:
        """Pin prefix blocks before reserving writes. Return tokens shared within this step."""
        if prefix is None:
            prefix = self.get_cached_blocks(seq, batch_prefixes)
        intra_batch_tokens = 0
        for block_id in prefix:
            block = self.blocks[block_id]
            if block.pending_hash != -1:
                intra_batch_tokens += self.block_size
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            block.ref_count += 1
            seq.block_table.append(block_id)
        seq.num_cached_tokens = len(prefix) * self.block_size
        self.may_append(seq, batch_prefixes)
        return intra_batch_tokens

    def append_capacity(self, seq: Sequence) -> int:
        return (len(seq.block_table) + len(self.free_block_ids)) * self.block_size - seq.num_cached_tokens

    def can_append(self, seq: Sequence, num_new_tokens: int) -> bool:
        return num_new_tokens <= self.append_capacity(seq)

    def may_append(self, seq: Sequence, batch_prefixes: dict[int, int] | None = None):
        """Reserve writes and index only blocks that this forward pass will fill."""
        while len(seq.block_table) * self.block_size < seq.num_context_tokens:
            block_id = self.free_block_ids.popleft()
            block = self.blocks[block_id]
            assert block.ref_count == 0
            # A later producer may have replaced the mapping for this hash.
            if self.hash_to_block_id.get(block.hash) == block_id:
                del self.hash_to_block_id[block.hash]
            block.hash = -1
            block.pending_hash = -1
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
            previous = -1
            if i:
                parent = self.blocks[seq.block_table[i - 1]]
                previous = parent.hash if parent.hash != -1 else parent.pending_hash
                assert previous != -1
            block.token_ids = seq.block(i)
            block.pending_hash = self.compute_hash(block.token_ids, previous)
            if batch_prefixes is not None:
                batch_prefixes[block.pending_hash] = block_id

    def commit(self, seq: Sequence):
        """Only the writer publishes a completed block. Readers skip the shared prefix."""
        for i in range(seq.num_cached_blocks, seq.num_context_tokens // self.block_size):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            assert block.ref_count > 0 and block.hash == -1 and block.pending_hash != -1
            block.hash, block.pending_hash = block.pending_hash, -1
            self.hash_to_block_id[block.hash] = block_id

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            assert block.ref_count > 0
            block.ref_count -= 1
            if block.ref_count == 0:
                # Engine shutdown can release a batch before commit.
                if block.pending_hash != -1:
                    block.pending_hash = -1
                    block.token_ids = []
                self.used_block_ids.remove(block_id)
                self.free_block_ids.append(block_id)
        seq.num_cached_tokens = 0
        seq.num_new_tokens = 0
        seq.block_table.clear()
