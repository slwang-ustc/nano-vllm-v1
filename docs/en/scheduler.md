# Scheduling prefill and decode

**English** · [简体中文](../zh-CN/scheduler.md) · [Project home](../../README.md)

The [scheduler](../../nanovllm/engine/scheduler.py) builds a fresh batch at every
step. Two independent decisions shape that batch. **Admission** controls how many
requests can run at once. **Prefill budgeting** controls how many prompt tokens
they can process after the scheduler has assigned decode work.

## Follow one step

1. Update the admission limit using the current KV usage and any preemption
   during the previous step.
2. Schedule running sequences that have already produced output and have one
   token left to process. Each consumes one decode token.
3. Give the remaining prefill budget to unfinished prompts first. If the step
   has not preempted any requests, admit waiting requests from the front of
   the queue while the token, sequence and [KV block](kv-cache.md) limits allow.
   A later admission can reuse a prefix that an earlier sequence will finish
   writing in this step. Only the remaining suffix consumes token budget.
4. Execute the selected token ranges. Only rows that reach the end of their
   current sequence need logits. A prefill-only step can write KV and produce
   zero output tokens. All ranks then skip the LM head, gather and sampling.
5. Validate the batch order and sampling rows, advance cached lengths and
   append sampled tokens. Release finished requests' block references and
   clear the pending block IDs before scheduling the next batch.

### Why one pass over running requests is enough

At the start of a step, the `running` list holds decodes followed by at most
one unfinished prefill or replay. An unfinished chunk consumed the entire
prefill budget, so no later request could enter the batch. Preemption removes
only unscheduled requests from the tail. Completion preserves the order of
the remaining requests.

The scheduler walks `running` in order and sets the prefill budget once, at
the unfinished chunk or at the end of the list if all rows were decodes.
The chunk and new admissions from `waiting` share that budget. A prompt
with one token left still counts as prefill until it produces its first output.

### A mixed batch in two steps

With static chunking, a budget of 256 tokens and an empty cache, enqueue A
(1 input, 2 outputs) followed by B (300 inputs, 1 output). Assume sufficient
blocks, two sequence slots and no early EOS.

| Step | Work for A | Work for B | Output |
|---|---|---|---|
| 1 | Prefill 1 token | Prefill 255 tokens | A produces its first token |
| 2 | Decode 1 token | Prefill the remaining 45 tokens | A and B both finish |

B's first 255 tokens occupy a partial block. B cannot share this block in step 1
because that step leaves one slot unwritten. In step 2, B will fill the block,
so a matching request admitted later in step 2 could reuse it if a sequence
slot were available. See [who can reuse a pending block](kv-cache.md#who-can-reuse-a-pending-block).

## Configure the policies

These are the [Python engine defaults](../../nanovllm/config.py). The
[benchmark entry points](benchmark.md) have their own default budgets.

| Option | Default | Controls |
|---|---|---|
| `max_num_seqs` | `512` | Hard limit on running sequences |
| `max_model_len` | `40960` | Combined input and output length, capped by the checkpoint's maximum position count |
| `max_num_batched_tokens` | Automatic | Hard token limit across prefill and decode per step |
| `chunked_prefill` | `False` | Allow a new prompt to span steps |
| `adaptive_batching` | `False` | Adjust the admission limit |
| `dynamic_chunked_prefill` | `False` | Adjust the prefill budget and enable chunking |

The `static` policy in the [scheduling sweep](experiments.md) and the V1 side
of the [engine comparison](engine-comparison.md) sets `chunked_prefill=True`
and leaves both adaptive batching and dynamic chunked prefill off. To reproduce
this policy with the Python defaults above, pass `chunked_prefill=True`.

### Configuration and submission checks

Let `T = max_num_batched_tokens`, `S = max_num_seqs` and `L = max_model_len`.
The engine caps `L` at the checkpoint's position limit before checking the
budget. CPU simulation uses the configured `L` directly.

| When | Chunking disabled | Chunking enabled, including dynamic chunking |
|---|---|---|
| Create a scheduler | `T >= S` and `T >= L` | `T >= S` |
| Submit each prompt | `0 < P < L` and `P <= C` | `0 < P < L` and `P <= C` |

`P` is the prompt length and `C` counts all KV slots. When the budget is omitted,
the Python engine starts at 16384 and raises it as needed. For example, with
`S=512` and `L=40960`, the budget is 40960 without chunking and 16384 with
chunking. An explicit budget below either required limit raises `ValueError`.
Adaptive batching leaves these checks in place. An idle `reset_scheduler()`
uses the existing budget. If the new policy fails validation, the engine
keeps its previous scheduler, cache and metrics.

`add_request()` calls `Scheduler.add(seq)`. The batch path in `generate()` calls
`Scheduler.add(seqs)` once with a list. It validates every prompt before
enqueueing any of them in order. An empty list leaves the queue unchanged.
If any prompt fails, the entire submission leaves earlier requests and
acceptance counters intact. Enqueueing requires no prediction of cache hits.

### Adaptive batching

For a hard limit `M = max_num_seqs`, the soft limit starts at
`min(8, max(1, M // 2))`. Before every step, including the first, apply the
first matching rule. KV usage is the fraction of physical blocks in use.

| Condition | New admission limit |
|---|---|
| Previous step preempted a request, or usage ≥ 90% | `max(1, limit // 2)` |
| Waiting queue nonempty and usage ≤ 70% | `min(M, limit + max(1, M // 32))` |
| Otherwise | Keep the current limit |

A lower limit delays new admissions. Existing sequences keep their slots, so
the length of `running` can temporarily exceed `Scheduler.batched_seqs_limit`.
Benchmark traces record this limit as `batch_limit`.

### Dynamic chunked prefill

Let `T = max_num_batched_tokens`, `D` be the number of decode tokens actually
scheduled, and `R = T - D`. Static chunking allows up to `R` prefill tokens.
Dynamic chunking allows `max(1, R * R // T)` when `R > 0`, and zero otherwise.
This is a shared limit for all ongoing and new prefills in the step.

With `T = 1024` and `D = 256`, static chunking leaves 768 tokens for prefill.
Dynamic chunking allows 576. With no decode work, both allow 1024.

## KV capacity per request

Let `P` be the prompt length and `C = num_kvcache_blocks * kvcache_block_size`
the total KV capacity in tokens. With tensor parallelism the engine uses the
smallest block count across ranks. Before enqueueing the batch, the engine
requires `0 < P < max_model_len`, `max_tokens > 0` and `P <= C`, even with
chunking enabled. It reserves no space for future output.

The output can contain up to `min(max_tokens, max_model_len - P, C - P + 1)`
tokens. The last sampled token needs no forward pass of its own. For example,
with `P = C = 256`, a request for eight output tokens can still return one.

After each sample, the scheduler records the first applicable `finish_reason`
in this order.

1. `eos` if the token is EOS and `ignore_eos` is false.
2. `max_tokens` at the requested output length.
3. `max_model_len` at the model's effective context limit.
4. `kv_capacity` if processing the sampled token would exceed `C` even with
   the whole pool available. The request keeps that token and releases its
   block references. Other requests continue.

## Waiting and preemption

Admission checks actual prefix matches. Without chunking, the **entire uncached
suffix** of the first waiting request must fit the remaining budget. Suppose
`T=L=258` and two decodes leave 256 tokens. A 257-token prompt with 256 cached
tokens needs just one more token. A cold prompt of the same length waits,
and shorter requests behind it also wait. With chunking enabled, the cold
prompt can process 256 tokens now and one in the next step. This example
assumes enough KV space and sequence slots.

Temporary contention for free blocks does not trigger `kv_capacity`.
The scheduler sizes each chunk from the token budget. If free blocks cannot
hold the planned chunk, a waiting request stays queued. A running request
may preempt unscheduled work from the tail, starting with partial prefills.
It can even preempt itself. Preemption releases blocks, moves the request
to the front of the queue and prevents new admissions in that step.

Replays reuse surviving prefixes. Without chunking, every unfinished history
is shorter than `L`, and `L <= T`. Even after eviction, the whole history fits
in a step with a full budget. See the [scheduler compatibility tests](../../tests/test_original_scheduler.py)
and [how the engine handles a failed step](architecture.md#recovering-from-a-failed-step).

Use `--record-steps` in the serving benchmark to compare `batch_limit`,
`prefill_budget`, `prefill_tokens` and `decode_tokens`. See the
[metrics guide](metrics.md), [four-policy experiments](experiments.md) and
[CPU regression tests](../../tests/test_scheduler.py).
