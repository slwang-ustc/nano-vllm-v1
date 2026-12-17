# Paged KV cache and prefix reuse

**English** · [简体中文](../zh-CN/kv-cache.md) · [Project home](../../README.md)

Attention stores a key and a value for each processed token at each layer.
A [sequence](../../nanovllm/engine/sequence.py) maps its logical blocks to physical
blocks through `block_table`. This lets a sequence grow without contiguous memory
and lets several requests share an already computed prefix.

## See a cache hit on CPU

Run this from the repository root with NumPy and xxhash installed. The simulator
uses the real block manager with synthetic tokens and a virtual clock.

```bash
python serving_bench.py --simulate --num-requests 3 --request-rate 0 \
    --warmup-requests 0 --random-input-len 513 --shared-prefix-len 512 \
    --random-output-len 8 --max-num-seqs 1 --max-num-batched-tokens 128 \
    --chunked-prefill
```

All three requests arrive together. With one sequence slot, the first request
finishes before the next one checks the cache. Its first 512 tokens occupy two
complete blocks. The next two requests reuse both and process token 513.

```text
Prefix hit rate 66.54% of tokens, 66.67% of requests
```

| Field in `llm.get_metrics()["cache"]` | Calculation | Example |
|---|---|---|
| `token_hit_rate` | `cached_tokens / prompt_tokens` | 1,024 / 1,539 |
| `request_hit_rate` | `hit_requests / requests` | 2 / 3 |

The [scheduler](scheduler.md) counts each request at its first admission.
Queue retries, repeated prefix lookups and readmission after preemption leave
both counts unchanged. Rates start at zero. Each detailed request record
retains its original `cached_tokens` value.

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
A 128-token chunk can fill half of a 256-token block. The second chunk
finishes the block and makes it eligible for reuse.

## Life of a block

1. **Look up.** The [block manager](../../nanovllm/engine/block_manager.py)
   hashes each complete block's token IDs together with the previous block's
   hash. It checks the stored token IDs and stops at the first miss.
2. **Reserve.** Pin matching blocks before taking free slots. An active hit
   increments the reference count. An idle hit also leaves the free queue.
   For `c` cached tokens and `n` tokens to process, the sequence needs
   `ceil((c + n) / B)` total blocks. New writable blocks remain private.
3. **Commit.** After successful execution, publish newly completed blocks with
   indices in `[c // B, (c + n) // B)`. A newly sampled token enters KV on
   its next forward pass. Two identical cold requests admitted in the same
   step can therefore allocate separate blocks.
4. **Release.** Completion or preemption drops references. A zero-reference
   block returns to the free queue and keeps its cached content until reuse.
   Overwriting a slot removes the old hash entry only if it still points to
   that slot. Blocks in use by another sequence remain pinned.

This explains how `kv_usage` can reach zero while a later request still gets a
prefix hit. On an idle engine, `llm.reset_metrics()` preserves cached prefixes.
Use `llm.reset_scheduler()` to discard logical mappings and start with a cold
cache while keeping the model and GPU allocations.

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

See [metrics](metrics.md), [benchmark options](benchmark.md) and
[cache regression tests](../../tests/test_scheduler.py).
