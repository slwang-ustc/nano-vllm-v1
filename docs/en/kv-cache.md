# Paged KV cache and prefix reuse

**English** · [简体中文](../zh-CN/kv-cache.md) · [Project home](../../README.md)

Attention stores a key and a value for each processed token at each layer.
A [sequence](../../nanovllm/engine/sequence.py) maps its logical blocks to physical
blocks through `block_table`. Several requests can share a full prefix block,
even if the first request is scheduled to finish writing it in the same step.

## See a cache hit on CPU

Run this from the repository root with NumPy and xxhash installed. The simulator
uses the real block manager with synthetic tokens and a virtual clock.

```bash
python serving_bench.py --simulate --num-requests 3 --request-rate 0 \
    --warmup-requests 0 --random-input-len 513 --shared-prefix-len 512 \
    --random-output-len 8 --max-model-len 2048 --max-num-batched-tokens 2048 \
    --max-num-seqs-list 1 2 3
```

Three prompts arrive together with a cold cache. Each has 513 tokens and shares
the first 512 with the others. Look at `system.cache` in each
[`runs/<run_id>.json` report](experiments.md). Varying the admission limit
changes **when** the prefix is reused, while the amount reused stays the same.

| `max_num_seqs` | `intra_batch_tokens` | `inter_batch_tokens` | `token_hit_rate` |
|---:|---:|---:|---:|
| 1 | 0 | 1,024 | 66.54% |
| 2 | 512 | 512 | 66.54% |
| 3 | 1,024 | 0 | 66.54% |

With two slots, A and B enter the first batch. A reserves blocks `[0, 1, 2]`.
B references the same first two blocks and gets its own tail `[0, 1, 3]`.
A contributes 513 tokens to the forward pass and B contributes just one.
Both attend to 513 tokens. C later reuses the two completed blocks and also
contributes just one token. The whole trial schedules **515 prefill tokens**.

The [scheduler](scheduler.md) counts each request at first admission only.
Here `cached_tokens` totals 1,024 of 1,539 input tokens, and `request_hit_rate`
is 2/3 (66.67%). Repeated lookups and readmission after preemption leave both
counts unchanged. These are logical reuse counts. Run `python -B -m tests.gpu check --group prefix`
on CPU to verify the `shared-1`, `shared-2` and `shared-3` scheduling traces.
Comparing logits and measuring throughput require [hardware tests](architecture.md#validation).

## Why block boundaries matter

The engine needs at least one input token to compute the logits for the next
token. For a sequence of length `L` and block size `B`, the maximum reusable
prefix is `((L - 1) // B) * B` tokens. The table assumes identical inputs,
a previous completed forward pass and no eviction.

| Input tokens | Reusable tokens at B = 256 | Tokens still to process |
|---:|---:|---:|
| 128 | 0 | 128 |
| 256 | 0 | 256 |
| 257 | 256 | 1 |
| 512 | 256 | 256 |
| 513 | 512 | 1 |

A **chunk** is work scheduled in one step. A **block** is a storage unit.
A 128-token chunk can fill half of a 256-token block. Even if the scheduler
knows the rest of the prompt, that half block stays private. It can be shared
once the second half is scheduled to finish the block.

## Life of a block

1. **Look up.** Enqueueing checks prompt length and total capacity.
   The [block manager](../../nanovllm/engine/block_manager.py)
   hashes each complete block's token IDs together with the previous block's
   hash. At [admission](scheduler.md#waiting-and-preemption) it checks the
   physical blocks listed under each hash in `hash_to_block_ids`, newest
   registration first. It takes the first match on token IDs and stops the
   prefix search if none match. The scheduler keeps the selected block IDs
   in `prefix_cached_blocks` for this attempt only.
2. **Check capacity.** `can_allocate(prefix_cached_blocks, num_new_tokens)`
   counts one free block per idle hit plus `ceil(num_new_tokens / B)` blocks
   for new writes. Active hits need no extra space. If the request must wait,
   the scheduler repeats the lookup on the next attempt because another
   request may have overwritten an idle block.
3. **Reserve.** Once the checks pass, `allocate()` pins the same blocks by
   increasing their reference counts and removing idle hits from the free
   queue before allocating space for new writes.
   For `c` cached tokens and `n` tokens to process, the sequence needs
   `ceil((c + n) / B)` total blocks. Only blocks with indices in
   `[c // B, (c + n) // B)` will become full this step. Before the forward pass,
   `may_append()` indexes these blocks and adds their physical IDs to
   `pending_block_ids`. The writer stays scheduled. Later requests in the same
   batch can reference these blocks without writing them again.
4. **Execute.** At each layer the model projects only the scheduled token
   slices. The [attention layer](../../nanovllm/layers/attention.py) writes
   those keys and values before reading the block tables for paged attention.
   B can therefore use the prefix computed by A at that very layer.
5. **Finish the step.** After processing the complete batch successfully,
   `postprocess()` clears `pending_block_ids`. Later batches can now reuse
   these blocks. A sampled token enters KV on its next forward pass.
6. **Release.** Completion or preemption drops references. A zero-reference
   block returns to the free queue with its KV and index entry intact.
   Reassigning a block for new writes removes only its ID from the index.
   The hash key disappears when its last copy is gone.

This explains how `kv_usage` can reach zero while a later request still gets a
prefix hit. On an idle engine, `llm.reset_metrics()` preserves cached prefixes.
Use `llm.reset_scheduler()` to discard logical mappings and start with a cold
cache while keeping the model and GPU allocations.

### Which copy does a lookup return?

Suppose the three full blocks of prefix `A B C` occupy physical blocks
`[0, 1, 2]`. A second prompt contains exactly `A B`, so the engine
recomputes `B` for logits in block 3. The index now
lists `[1, 3]` for `B`. A lookup for `A B C` plus one token returns
`[0, 3, 2]`. If block 3 is later overwritten, the same lookup returns
`[0, 1, 2]` and still reuses the full prefix.

### Who can reuse a pending block?

`get_prefix_cached_blocks(seq)` can select the newest copy even while its ID
is in `pending_block_ids`. Only rows in the same batch can use the pending KV.
The scheduler waits for the complete batch to finish before scheduling the next one.

A [retry before dispatch](architecture.md#recovering-from-a-failed-step)
keeps the original batch and its pending IDs. Shutting down the engine,
including after a possible partial dispatch, clears both the index and the set.

## Estimate per-GPU capacity

The [model runner](../../nanovllm/engine/model_runner.py) profiles memory before
allocating the KV pool. The default `kvcache_block_size` is 256 tokens and must
be a positive multiple of 256. Per-rank block storage in bytes is

```text
2 × layers × block_size × (KV_heads / TP) × head_dim × bytes_per_element
```

For 40 layers, 8 KV heads, TP = 8, head dimension 128 and BF16, one block
costs **5 MiB per GPU**. This estimate covers the KV tensors alone. All ranks
use the smallest available block count across ranks. CPU simulation instead
uses `--num-kvcache-blocks` (default 4096) to model capacity.

Multiply the block count by the block size to find the
[KV capacity per request](scheduler.md#kv-capacity-per-request). A prompt
that fills the pool can still yield one token if the context limit allows it.

See [metrics](metrics.md), [benchmark options](benchmark.md) and
[cache regression tests](../../tests/test_scheduler.py).
