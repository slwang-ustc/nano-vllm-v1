# CPU regression and differential tests

**English** · [简体中文](../zh-CN/testing.md) · [Project home](../../README.md)

Before changing scheduling or KV cache behavior, identify which decisions should stay
the same. The reference is this project's
[`357860a`](https://github.com/slwang-ustc/nano-vllm-v1/commit/357860a688f1a9ed4b36881b5fc86144be703468).
The [compatibility tests](../../tests/test_original_scheduler.py) capture ten original
scheduling scenarios. The [differential tests](../../tests/differential/) replay identical
requests and synthetic samples against both versions, one step at a time.

## Run locally

Use a separate Python 3.10–3.12 environment on Linux and run these commands at the
repository root. No GPU, model weights, FlashAttention, Triton or Transformers are required.

```bash
python -m pip install -r tests/requirements-cpu.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
python -m unittest discover -s tests -v
python -m tests.differential
```

You can keep an existing PyTorch installation. Without PyTorch, unit tests skip the
cases that require it. The differential `runner` suite requires PyTorch. To run just the
static comparison, use `python -m tests.differential --suite static`.
Unit tests work without Git history. Differential tests read the pinned sources from
local Git objects and leave the checkout untouched. If a shallow clone lacks the
reference, run `git fetch --unshallow`. Keep assertions enabled by omitting `python -O`.

## Check workloads and reporting on CPU

The [hardware test harness](../../tests/gpu/__main__.py) can list stages and replay
the scheduler on CPU. The following commands need no checkpoint. The last command
tests the [two-engine benchmark](engine-comparison.md) with synthetic measurements.

```bash
python -B -m tests.gpu plan
python -B -m tests.gpu check --group prefix
python -B -m tests.gpu check --group prefix --isolated
python -B -m unittest tests.test_engine_compare tests.test_compare_worker tests.test_compare_report tests.test_compare_s3_report
```

`--isolated` replays each request separately with a full token budget. The checks
cover scheduling, token accounting and report generation. Checking model logits
and measuring GPU latency require separate runs on hardware.

## Quick and full runs

[GitHub Actions](../../.github/workflows/cpu-tests.yml) runs unit tests on Python 3.10
and 3.12. Pushes and pull requests also run quick comparisons. Manual runs and the
Sunday 19:17 UTC schedule use the full comparisons. To start a manual run, select a
branch under **Actions → CPU tests → Run workflow** on GitHub.

| Suite | Quick | Full | Coverage |
|---|---:|---:|---|
| `static` | 129 | 10,000 | Simultaneous arrivals, shared prefixes, prefill budgets and KV pressure |
| `staggered` | 64 | 20,000 | Staggered arrivals, decode completing a prefix and unchunked admission |
| `replay` | 64 | 1,875 | Recomputing preempted requests near block boundaries |
| `state` | 64 | 12,000 | KV history, write conflicts, reference counts, release and budgets across the four policies |
| `runner` | 12 | 800 | Identical scheduled rows before and after serialization, including positions, slots, block tables and sampled rows |

The first three suites compare request order, cached lengths, new token counts, physical
block tables, sample indices and preemption victims at each step. The `state` suite checks
the current implementation independently. The `runner` suite uses CPU tensors and one
continuous random stream, replayed from the start. The [two-layer Qwen3 test](../../tests/test_qwen3_cpu.py)
uses synthetic weights and CPU attention to compare paged logits with independent dense
recomputation. See the [hardware validation checklist](architecture.md) for real kernels and performance.

## Investigate a difference

```bash
python -m tests.differential --full
python -m tests.differential --suite static --seed 7944
python -m tests.differential --suite state --seed 3
python -m tests.differential --suite runner --full
```

Unexpected differences exit with a nonzero status. Use the suite and seed from the
failure message to replay the case. In scheduling comparisons, `exact` means the
traces match. `exact_with_unsampled_steps` includes chunks with no sampling.
For known assertions in the original code, the report separates recovered cases
from explicit budget and capacity rejections. A new assertion or failure to finish
a previously valid workload fails the check.

The quick run includes seed 7944. The original scheduler replaced a complete prefix
index with a block containing just one token. With the fix, the first row in step 4
reuses 768 tokens and computes only 2. The comparison corrects just that row in the
reference trace and checks every other field. Explain any intentional change and
add a minimal regression test before adjusting expectations.
