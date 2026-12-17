# 分页 KV 缓存与前缀复用

[English](../en/kv-cache.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

注意力层会为每个已处理的 token 保存键和值。
每条[序列](../../nanovllm/engine/sequence.py)通过 `block_table` 将逻辑块映射到物理块。
这样，序列增长时无需申请连续的显存，多条请求也可以共享已经算好的前缀。

## 用 CPU 观察缓存命中

安装 NumPy 和 xxhash 后，在仓库根目录执行以下命令。
模拟器运行实际的块管理逻辑，使用合成 token 和虚拟时钟。

```bash
python serving_bench.py --simulate --num-requests 3 --request-rate 0 \
    --warmup-requests 0 --random-input-len 513 --shared-prefix-len 512 \
    --random-output-len 8 --max-num-seqs 1 --max-num-batched-tokens 128 \
    --chunked-prefill
```

三个请求同时到达，但每次只允许一条序列运行。
因此，后续请求查询缓存前，第一条请求已经完成。
它的前 512 个 token 填满了两个块。后两条请求都能复用这两个块，
只需再处理提示词的第 513 个 token。

```text
Prefix hit rate 66.54% of tokens, 66.67% of requests
```

| `llm.get_metrics()["cache"]` 中的字段 | 计算方式 | 示例 |
|---|---|---|
| `token_hit_rate` | `cached_tokens / prompt_tokens` | 1,024 / 1,539 |
| `request_hit_rate` | `hit_requests / requests` | 2 / 3 |

[调度器](scheduler.md)仅在首次准入时统计每条请求。
等待重试、重复查询前缀、抢占后重新准入都不会重复计数。
尚无请求时，两项命中率均为零。每条请求的详细记录保留首次准入时的
`cached_tokens`。

## 块边界如何影响命中率

为了计算下一个 token 的 logits，引擎至少需要处理一个输入 token。
设序列长度为 `L`，块大小为 `B`，则最多可以复用
`((L - 1) // B) * B` 个前缀 token。
下表假设输入完全相同、上一次前向计算已经完成，且缓存没有被淘汰。

| 输入 token 数 | B = 256 时可复用的 token 数 | 仍需处理的 token 数 |
|---:|---:|---:|
| 128 | 0 | 128 |
| 256 | 0 | 256 |
| 257 | 256 | 1 |
| 512 | 256 | 256 |
| 513 | 512 | 1 |

**分块（chunk）**表示一个调度步内处理的工作量，**缓存块（block）**是存储单位。
假设缓存块容量为 256 个 token，每步预填充 128 个 token，第一步只会填满一半，
第二步才写满这个块，使它可以被其他请求复用。

## 缓存块的生命周期

1. **查询。** [块管理器](../../nanovllm/engine/block_manager.py)用每个完整块的
   token ID 和上一个块的哈希值计算本块的哈希，
   再核对已存的 token ID，遇到首次未命中就停止匹配。
2. **预留。** 先固定命中的块，再分配空闲槽位。命中在用块时增加引用计数，
   命中空闲块时还要将它移出空闲队列。若已有 `c` 个 token 的缓存，
   本步需处理 `n` 个 token，则该序列共需 `ceil((c + n) / B)` 个块。
   新分配的可写块暂由这条序列独占。
3. **提交。** 本步成功执行后，将新写满的块加入前缀索引，
   块号范围为 `[c // B, (c + n) // B)`。刚采样的 token 在下一次前向计算时才写入 KV。
   同一步准入的两条相同请求若都未命中已有缓存，就可能分配到各自独立的块。
4. **释放。** 完成或被抢占的请求释放引用。引用计数降至零的块回到空闲队列，
   重新分配前仍保留缓存内容。覆写槽位时，只有旧哈希条目仍指向该槽位才删除它。
   其他序列仍在使用的块继续保留。

因此，即使 `kv_usage` 已经降至零，后续请求仍可能命中缓存。
引擎空闲时，`llm.reset_metrics()` 会保留前缀。
调用 `llm.reset_scheduler()` 则清除逻辑映射，让下一轮从冷缓存开始，
同时保留模型和已分配的 GPU 显存。

## 估算每张 GPU 的容量

[模型执行器](../../nanovllm/engine/model_runner.py)会先评估显存，再分配 KV 池。
`kvcache_block_size` 默认为 256 个 token，取值必须是 256 的正整数倍。
单个并行进程存储一个缓存块所需的字节数按下式计算。

```text
2 × layers × block_size × (KV_heads / TP) × head_dim × bytes_per_element
```

以 40 层、8 个 KV 头、TP = 8、头维度 128、BF16 为例，
每个块在**每张 GPU 上占 5 MiB**。该估算仅涵盖 KV 张量。
所有并行进程采用各自可用块数中的最小值。CPU 模拟通过
`--num-kvcache-blocks` 指定容量，默认为 4096 个块。

详见[指标指南](metrics.md)、[压测参数](benchmark.md)
和[缓存回归测试](../../tests/test_scheduler.py)。
