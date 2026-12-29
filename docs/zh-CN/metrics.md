# 推理指标

[English](../en/metrics.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

查看[压测报告](benchmark.md)时，可以从 `requests` 中定位单个请求。
`summary` 汇总整轮表现，`profiles` 按长度组合分组，`system` 提供调度和缓存计数。
引擎在 rank 0 上记录这些事件。

## 在 CPU 上查看一次请求

在仓库根目录运行以下示例，需要安装 NumPy 和 xxhash。
示例使用虚拟时钟和模拟 token 驱动调度器。

```python
from benchmarks.runner import SimulationClock
from nanovllm import LLM, SamplingParams

clock = SimulationClock()
llm = LLM.simulated(
    clock=clock, advance=clock.advance, enable_metrics=True,
    chunked_prefill=True, max_num_batched_tokens=128, max_num_seqs=1,
)
try:
    request_id = llm.add_request([7] * 300, SamplingParams(max_tokens=3))
    while not llm.is_finished():
        llm.step()
    row, = llm.drain_request_metrics()
    assert row["request_id"] == request_id
    assert row["finish_reason"] == "max_tokens"
    print(round(row["ttft_ms"], 2), round(row["tpot_ms"], 2))
    print(llm.get_metrics()["completed_requests"])
finally:
    llm.exit()
```

第一行输出 `6.0 1.01`。模拟器为每步计入 1 ms，再为每个调度的 token 计入 0.01 ms。
预填充分三步处理 128、128、44 个 token，第三步产生首个输出。
随后两个解码步各用 1.01 ms。第二行输出 `1`，因为取走请求记录后系统计数仍然保留。
这些数字可用于核对计算过程。测量硬件性能需要运行真实模型。

## 请求计时

设 `A` 为到达时刻，`S` 为首次调度该请求的步骤开始时刻，`t₁ … tₙ` 为各个输出 token 的时间戳，
`N` 为输出 token 数。下表以毫秒为单位。每一步完成后处理时，引擎为本步的输出记录时间戳。

| 字段 | 计算公式 | 含义 |
|---|---|---|
| `queue_ms` | S − A | 首次调度前的等待时间 |
| `prefill_ms` | t₁ − S | 从首次调度到首个输出的时间，涵盖所有初始预填充分块 |
| `ttft_ms` | t₁ − A | 首 token 延迟，包含排队时间 |
| `itl_ms` | [t₂ − t₁, …, tₙ − tₙ₋₁] | 每对相邻输出 token 的时间间隔 |
| `decode_ms` | tₙ − t₁ | 从首个到最后一个输出的时间 |
| `tpot_ms` | decode_ms / (N − 1) | 首个输出之后，每生成一个 token 的平均耗时 |
| `latency_ms` | tₙ − A | 请求端到端延迟，等于 TTFT 加解码时间 |

只有一个输出 token 时，`itl_ms` 为空列表，`decode_ms` 为零，`tpot_ms` 为 `null`。
抢占后保留原来的首次调度和首 token 时间。各阶段时长包含步骤之间的暂停。
如需测量 GPU 内核执行时间，请使用设备性能分析工具。

在线压测以计划到达时刻为起点，因此 `queue_ms` 包括等待前一步结束才能入队的时间。
测量窗口包含请求到达间隔及队列排空时间。离线压测对整个 `generate()` 调用计时，
包含最后将 token 转回文本的耗时，单条请求的延迟则截止到最后一个 token。
两种压测都在进程内运行，模型初始化和请求预热均在测量窗口之外。

[单卡对比工具](engine-comparison.md)通过[同一套记录逻辑](../../benchmarks/engine_compare/worker.py)
采集两个引擎的在线 token 时间戳。它的 `submission_lag_ms` 从计划到达算到
`add_request()` 返回。入队后，请求还可能等待首次调度。TTFT 和端到端延迟包含这两段等待。

## 系统计数与缓存复用

`llm.get_metrics()` 返回当前快照。各项吞吐量以 `elapsed_s` 为分母，
即初始化或上次重置以来经过的秒数，包含空闲时间。

| 字段 | 解读方法 |
|---|---|
| `accepted_requests`、`completed_requests`、`cancelled_requests` | 已入队、已完成、关闭引擎时仍未完成的请求数。整批校验失败时三项均不变。 |
| `kv_capacity_requests`、`kv_capacity_rate` | 以 `finish_reason="kv_capacity"` 结束的请求数及其占 `completed_requests` 的比例。尚无请求完成时比例为零。 |
| `requests_per_s`、`output_tokens_per_s`、`total_tokens_per_s` | 分别用完成请求数、生成 token 数、原始输入与生成 token 总数除以经过的秒数。请求完成时累计输入，每生成一个 token 就累计一次输出。 |
| `scheduled_prefill_tokens`、`scheduled_decode_tokens` | 实际参与调度的 token 数。缓存复用会减少计算量，重算会增加计算量。 |
| `waiting`、`running`、`peak_waiting`、`peak_running` | 等待队列和运行队列的当前长度及峰值。`preemptions` 统计抢占次数，同一请求可累计多次。 |
| `steps`、`mean_batch_size`、`max_batch_size` | 调度步数、每步选中的序列数均值和最大值 |
| `kv_usage`、`peak_kv_usage` | 在用物理 KV 块的比例。峰值在已完成请求释放块之前采样。 |
| `cache.intra_batch_tokens` | 同批复用的输入 token 数。共享的块由另一个请求在本步写满。 |
| `cache.inter_batch_tokens` | 跨批复用的输入 token 数。缓存块在之前的步骤已写满，可能仍在使用中。 |
| `cache.token_hit_rate`、`cache.request_hit_rate` | 复用的输入 token 数占原始输入 token 数的比例，以及至少命中一次的请求占已准入请求的比例。各请求仅在首次准入时计入。 |

首次准入时，若命中的物理块号在 `pending_block_ids` 中，就计为同批复用，其余命中计为跨批复用。
即使该批随后被取消，计数也会保留。抢占后重算不会重复计数。
`cache.cached_tokens` 包含两种来源的复用。每条请求明细也满足
`cached_tokens = intra_batch_tokens + inter_batch_tokens`。
可通过[三请求实验](kv-cache.md)区分本步共享与复用先前计算的 KV。
两项计数均不含输出 token。

执行器返回后、后处理开始前，引擎更新 `steps`、`scheduled_prefill_tokens` 和
`scheduled_decode_tokens`。批次准备失败时，这三项不变。若[调度步在后续阶段失败](architecture.md#调度步失败后如何处理)，
引擎会保留已更新的计数，并将未完成的请求计入取消数。

设置 `enable_metrics=True` 可保留每个请求的明细，其中 `finish_reason` 记录[结束原因](scheduler.md#单条请求的-kv-容量)。
定期调用 `drain_request_metrics()` 取走已完成请求的记录及其 token 间隔，避免明细持续占用内存。
系统计数始终可读。引擎空闲时，`reset_metrics()` 重置统计和调度策略状态，保留已有前缀。
`reset_scheduler()` 还会清空逻辑 [KV 缓存](kv-cache.md)映射。
两种重置都会丢弃尚未取走的记录。

## 分位数与服务目标

[报告统计模块](../../benchmarks/metrics.py)计算均值及 P50、P90、P95、P99。
计算 TPOT 分布时，每个有定义的请求贡献一个样本。计算 ITL 分布时，合并所有相邻 token 间隔，
因此长输出的样本更多。无定义的值会被排除。每个长度分组的吞吐量都以整轮测量时长为分母。

例如，第一条请求只有一个 12 ms 的间隔，第二条请求有三个 2 ms 的间隔。
TPOT 均值为 `(12 + 2) / 2 = 7 ms`，ITL 均值为 `(12 + 2 + 2 + 2) / 4 = 4.5 ms`。
要统计最长停顿的分布，先取每条请求的最大间隔，再对这些最大值计算分位数。

按需组合 `--slo-ttft-ms`、`--slo-tpot-ms` 和 `--slo-e2e-ms`。
请求的每一项指定指标都小于或等于上限才算达标。比较前将测量值与上限都舍入到纳秒精度（毫秒保留六位小数）。
只有一个输出 token 时跳过 TPOT 检查。
达标数 `slo_passed` 除以完成请求数得到达标率 `slo_attainment`，除以测量秒数得到达标吞吐量
`goodput_rps`。未设置任何上限时，这三个字段均为 `null`。跨轮配对方法见[对照实验](experiments.md)。

## 调度轨迹与设备采样

- 给 `serving_bench.py` 添加 `--record-steps`，在 `step_trace` 中查看每步的[调度决策](scheduler.md)。可把 `batch_limit` 和 `prefill_budget` 与实际的 `batch_size`、`prefill_tokens`、`decode_tokens` 对照。队列长度和 KV 使用率反映本步完成后的状态。记录轨迹会引入额外开销，对照实验请使用相同的采集设置。
- 真实推理时，`--gpu-monitor-interval 2` 大约每两秒采集一次[设备利用率和显存](../../benchmarks/gpu_monitor.py)。采样范围覆盖 `nvidia-smi` 报告的设备，可能包含其他任务的负载。短时峰值可能落在两次采样之间。设备采样默认关闭，模拟模式不支持此选项。
