# 分页 KV 缓存与前缀复用

[English](../en/kv-cache.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

注意力层会为每个已处理的 token 保存键和值。
每条[序列](../../nanovllm/engine/sequence.py)通过 `block_table` 将逻辑块映射到物理块。
多条请求可以共享完整的前缀块。即便第一条请求要到本步才写满该块，
同批中后准入的请求也能复用它。

## 用 CPU 观察缓存命中

安装 NumPy 和 xxhash 后，在仓库根目录执行以下命令。
模拟器运行实际的块管理逻辑，使用合成 token 和虚拟时钟。

```bash
python serving_bench.py --simulate --num-requests 3 --request-rate 0 \
    --warmup-requests 0 --random-input-len 513 --shared-prefix-len 512 \
    --random-output-len 8 --max-model-len 2048 --max-num-batched-tokens 2048 \
    --max-num-seqs-list 1 2 3
```

三个请求同时到达，初始缓存为空。每条输入有 513 个 token，前 512 个相同。
查看各组 [`runs/<run_id>.json` 报告](experiments.md)中的 `system.cache`。
在这个例子里，并发上限改变了前缀的**复用时机**，复用总量保持不变。

| `max_num_seqs` | 同批复用 `intra_batch_tokens` | 跨批复用 `inter_batch_tokens` | `token_hit_rate` |
|---:|---:|---:|---:|
| 1 | 0 | 1,024 | 66.54% |
| 2 | 512 | 512 | 66.54% |
| 3 | 1,024 | 0 | 66.54% |

并发上限为 2 时，A 和 B 进入首批。A 预留物理块 `[0, 1, 2]`，
B 引用相同的前两块，另分配一个独立的尾块，块表为 `[0, 1, 3]`。
本步前向计算中，A 提供 513 个 token，B 只提供 1 个，但两者都能访问
513 个 token 的上下文。随后 C 复用这两个已写满的块，也只需计算 1 个 token。
整轮实验共调度 **515 个预填充 token**。

[调度器](scheduler.md)仅在首次准入时统计每条请求。此例的 1,539 个输入 token 中，
`cached_tokens` 共计 1,024 个，`request_hit_rate` 为 2/3（66.67%）。
重复查询和抢占后重新准入均不会重复计数。这里验证的是逻辑复用量。
在 CPU 上运行 `python -B -m tests.gpu check --group prefix` 可核验
`shared-1`、`shared-2`、`shared-3` 的调度轨迹。比较 logits 和测量吞吐量需要[硬件验证](architecture.md#验证)。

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
假设缓存块容量为 256 个 token，每步预填充 128 个 token。第一步只能填满一半，
即使已知剩余提示词，这个半块也只能由原请求使用。调度器安排第二步写满该块时，
其他请求才可以复用它。

## 缓存块的生命周期

1. **查询。** 入队时只检查长度和总容量。
   [块管理器](../../nanovllm/engine/block_manager.py)用每个完整块的
   token ID 和上一个块的哈希值计算本块的哈希。
   [实际准入](scheduler.md#等待与抢占)时，块管理器查询 `hash_to_block_ids`，
   按登记时间从新到旧检查同一哈希下的物理块，选取第一个 token ID 完全匹配的块。
   若没有匹配块，前缀查询就此停止。调度器将选中的物理块号保存在
   `prefix_cached_blocks` 中，仅供本次准入使用。
2. **检查容量。** `can_allocate(prefix_cached_blocks, num_new_tokens)` 检查空闲块是否足够。
   每个命中的空闲块都要重新占用，新增写入还需 `ceil(num_new_tokens / B)` 个块，
   命中的在用块不额外占用空间。若请求继续等待，其他请求可能覆写空闲块，
   因此调度器下次尝试准入时会重新查询。
3. **预留。** 检查通过后，`allocate()` 先增加命中块的引用计数，
   将命中的空闲块移出空闲队列，再为新增写入分配空间。若已有 `c` 个 token 的缓存，
   本步需处理 `n` 个 token，则该序列共需 `ceil((c + n) / B)` 个块。
   本步将写满的逻辑块号范围为 `[c // B, (c + n) // B)`。前向计算开始前，
   `may_append()` 将这些块登记到全局索引，并把物理块号加入 `pending_block_ids` 集合。
   负责写入的序列保留在本步的执行批次中，后准入的请求可以引用这些块，无需重复写入。
4. **执行。** 每一层只对本步调度的 token 切片做投影。
   [注意力层](../../nanovllm/layers/attention.py)先将本层的键和值写入缓存，
   再按块表读取 KV 执行分页注意力。因此 B 在这一层就能用到 A 刚算出的前缀。
5. **完成本步。** `postprocess()` 成功处理完整批次后清空 `pending_block_ids`，
   后续批次即可复用这些块。
   刚采样的 token 在下一次前向计算时才写入 KV。
6. **释放。** 完成或被抢占的请求释放引用。引用计数降至零的块回到空闲队列，
   仍保留 KV 和索引记录。重新分配该块用于写入时，只从索引中移除它的物理块号。
   最后一个副本被移除后，才删除对应的哈希键。

因此，即使 `kv_usage` 已经降至零，后续请求仍可能命中缓存。
引擎空闲时，`llm.reset_metrics()` 会保留前缀。
调用 `llm.reset_scheduler()` 则清除逻辑映射，让下一轮从冷缓存开始，
同时保留模型和已分配的 GPU 显存。

### 同一前缀有多个副本时如何选择

假设前缀 `A B C` 的三个完整块占用物理块 `[0, 1, 2]`。第二条提示词恰好是 `A B`，
为了得到 logits，需要在物理块 3 中重算 `B`。此时 `B` 对应的物理块号为 `[1, 3]`。
对于在 `A B C` 后多一个 token 的请求，查询会返回 `[0, 3, 2]`。
若物理块 3 随后被覆写，同样的查询会返回 `[0, 1, 2]`，仍可复用完整前缀。

### 待写满的块何时可见

即使最新副本的块号仍在 `pending_block_ids` 中，`get_prefix_cached_blocks(seq)`
也可以选中它。待写块只供同批请求复用，调度器要等整批处理成功后才能调度下一批。

若派发前发生[可重试的错误](architecture.md#调度步失败后如何处理)，引擎会保留原批次和待写满的物理块号。
若批次可能只发往了部分进程，引擎会终止执行。引擎退出时会清空全局索引和待写满的块号集合。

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

块数乘以块大小即为 [KV 池能容纳的最大提示词长度](scheduler.md#单条请求的-kv-容量)。
即使提示词占满整个缓存，只要上下文上限允许，仍可生成 1 个 token。

详见[指标指南](metrics.md)、[压测参数](benchmark.md)
和[缓存回归测试](../../tests/test_scheduler.py)。
