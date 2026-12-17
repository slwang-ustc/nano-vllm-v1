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
4. Execute the selected token ranges. Only rows that reach the end of their
   current sequence need logits. A prefill-only step can write KV and produce
   zero output tokens. All ranks then skip the LM head, gather and sampling.
5. Commit computed blocks, advance the cached length, and append sampled tokens.
   A request releases its blocks on EOS (unless ignored), the output limit or
   the context limit. The next step can admit more requests.

### A mixed batch in two steps

With static chunking, a budget of 256 tokens and an empty cache, enqueue A
(1 input, 2 outputs) followed by B (300 inputs, 1 output). Assume sufficient
blocks, two sequence slots and no early EOS.

| Step | Work for A | Work for B | Output |
|---|---|---|---|
| 1 | Prefill 1 token | Prefill 255 tokens | A produces its first token |
| 2 | Decode 1 token | Prefill the remaining 45 tokens | A and B both finish |

B's first 255 tokens occupy a partial block. Publishing that block before it
is complete could let another request reuse KV that has not been computed.
The [cache guide](kv-cache.md) explains the commit boundary.

## Configure the policies

These are the [Python engine defaults](../../nanovllm/config.py). The
[benchmark entry points](benchmark.md) have their own default budgets.

| Option | Default | Controls |
|---|---|---|
| `max_num_seqs` | `512` | Hard limit on running sequences |
| `max_num_batched_tokens` | `16384` | Hard token limit across prefill and decode per step |
| `chunked_prefill` | `False` | Allow a new prompt to span steps |
| `adaptive_batching` | `False` | Adjust the admission limit |
| `dynamic_chunked_prefill` | `False` | Adjust the prefill budget and enable chunking |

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
`running` can temporarily exceed `batch_limit`.

### Dynamic chunked prefill

Let `T = max_num_batched_tokens`, `D` be the number of decode tokens actually
scheduled, and `R = T - D`. Static chunking allows up to `R` prefill tokens.
Dynamic chunking allows `max(1, R * R // T)` when `R > 0`, and zero otherwise.
This is a shared limit for all ongoing and new prefills in the step.

With `T = 1024` and `D = 256`, static chunking leaves 768 tokens for prefill.
Dynamic chunking allows 576. With no decode work, both allow 1024.

## Admission failures and preemption

A batch is validated before any of its requests enter the queue. Each prompt
must be nonempty, leave room for generation and fit the full step budget if
chunking is off. The output limit must be positive. A request must also fit
alone in the KV pool for up to `min(prompt_tokens + max_tokens, max_model_len) - 1`
cached tokens. Its final sampled token never needs a forward pass.

If a running request has no writable KV space, the scheduler can preempt an
unscheduled request from the tail, preferring partial prefills over decode
requests as victims. It releases that request's blocks and returns it to the
front of the waiting queue. On readmission, the scheduler reuses any surviving
prefix and recomputes the rest in bounded chunks, even if the original prompt
fit in a single step.

Use `--record-steps` in the serving benchmark to compare `batch_limit`,
`prefill_budget`, `prefill_tokens` and `decode_tokens`. See the
[metrics guide](metrics.md), [four-policy experiments](experiments.md) and
[CPU regression tests](../../tests/test_scheduler.py).
