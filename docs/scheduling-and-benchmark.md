# nano-vllm-v1 调度、通信与性能测量设计

## 目标与边界

以当前 `357860a` 的单机、单引擎、同步 step 模型为基线。保持 `LLM.generate` 的结果格式、`step()` 两项返回、原有 CLI 参数和静态策略默认值。新增策略独立开关，先保证 KV 和采样语义，再改调度预算，最后用同一套指标对照。CPU 用例不能给出 CUDA 正确性、模型质量或吞吐提升结论。

### 每一步的数据流

1. 请求入队时记录计划到达时间、原始 prompt 长度及稳定的序列 ID。按上下文、每步预算和单请求可用 KV 容量做准入检查。
2. 调度器根据等待数、活跃数、解码需求、KV 使用和抢占历史计算新请求上限及 prefill 预算。只对本轮选中请求预留块和计算区间。
3. 主进程构建本轮所需的紧凑输入，通知所有 TP worker。所有 rank 都执行模型主体，只对完整处理到末尾的请求计算 logits。只由 rank 0 采样。
4. 执行成功后提交新写满的 KV 块、推进已计算长度、追加实际采样的 token，结束时回收引用。按同一个单调时钟记录本步输出和请求完成时间。
5. 执行监控从上述事件更新计数器，Benchmark 消费公开快照和请求记录。预热和正式计时分开，不读取 waiting[-1]、不通过缓存长度猜测首 token。

## 1. 修复分块与缓存

- 将块大小从配置传到 Sequence，消除 256 固定值与配置矛盾。空提示、无效长度和不可能容纳的请求显式拒绝。无分块时，提示长于整轮预算在入队时明确报错，不进入空调度断言。抢占重算必须能在预算内继续推进。
- 分离分配和发布。设 c 为本轮开始前已计算长度，n 为新处理长度，B 为块大小。按 ceil((c+n)/B) 预留。只有执行完成才把块号区间 [floor(c/B), floor((c+n)/B)) 加入哈希表。哈希链使用上一个完整块的哈希及本块 token。末尾残块不发布，刚采样但尚未写入 KV 的 token 不计入本轮提交。
- 最多复用 floor((len(seq)-1)/B) 个块，保留产生 logits 的输入。复用空闲块恢复引用，复用在用块增加引用。释放至零仍保留可复用内容，覆写时只删除仍指向该物理块的映射。相同请求同批首次计算不能命中对方未提交的数据。
- 某步仅处理不完整前缀时，所有 rank 一致跳过 LM head、gather 和采样，返回空 token 与空索引，仍推进 KV。混合批只返回对应序列的索引。非纯 decode 的图模式走 eager，必须避免使用空 block table。
- 缓存统计以首次实际准入为单位。分母是已首次准入请求的原始输入 token 数，分子是复用的已计算前缀 token 数。另计至少命中一个块的请求比例。等待重试、被抢占后重新入队、重复探测不能增加分母或重复计命中。无查询时返回零。重置统计不会删除有效 KV。

## 2. 消除 TP 的 1 MiB 限制

改用每个 worker 独立的单向 multiprocessing 管道。rank 0 只序列化一次，用 send_bytes 发给每个 worker，接收端 recv_bytes 按消息长度读取。保留同步 run 和 exit 顺序，明确关闭多余的管道端点。不再创建或删除固定名字的共享内存。管道提供背压，不允许下一条消息覆盖未消费的数据。

每次只传本步新增 token、已计算偏移、块表及是否采样等必要元数据。不发送完整历史、指标或字符串。保留完整块表以便抢占或换块后无状态重建，先不引入需要版本号同步的块表增量。大消息代价随 worker 数增长，后续用真实 TP=2、8 对比 CPU 开销。所有 rank 用最小可用块数，避免分配超出某个 worker 的容量。

## 3. 两个独立的可选策略

| 选项 | 默认 | 行为 |
|---|---|---|
| adaptive_batching | false | 调节同时运行请求的准入上限，不改每步总 token 硬上限 |
| dynamic_chunked_prefill | false | 启用分块并根据解码压力调整本轮 prefill 总额 |
| chunked_prefill | false | 保留静态分块开关 |
| enable_metrics | false | 开启逐请求明细与 ITL，系统计数器随时可读 |

- 自适应批处理以 max_num_seqs 为上限，至少为 1。等待积压且空闲块充足时加性增长，抢占或 KV 高水位时乘性收缩，水位之间保持。只影响新准入，已有请求不因软上限下降而被剔除。调度仍受真实块容量和 token 预算约束。给出每步实际上限、抢占次数和调度批大小，便于观察策略变化。
- 动态分块优先满足活跃 decode，剩余 token 中按 decode 压力连续缩减 prefill 总预算。空载可用整轮预算，有剩余容量时至少推进一个 token。先处理已在运行的部分 prefill，再按队列顺序准入新请求。超长请求不能超过单步硬限制。抢占只发生于实际 KV 容量不足时，不能抢占本轮已选中的任务。策略阈值是初始实验值，不能预设性能收益。
- 两个策略做四组消融，固定输入、到达时序和随机种子。观察系统的等待峰值、实际批大小、缓存、抢占及延迟尾部，防止吞吐增长掩盖首 token 等待。

### 具体参数

以 `M = max_num_seqs` 为硬并发上限。自适应准入从 `min(8, max(1, M // 2))` 起步，在每次调度前执行以下规则。优先检查收缩条件。

| 上一步或当前状态 | 对下一次准入的影响 |
|---|---|
| 上一步出现抢占，或使用中的物理块比例 ≥ 90% | 上限减半，向下取整，最低为 1 |
| 有等待请求且物理块使用率 ≤ 70% | 增加 `max(1, M // 32)`，最高为 M |
| 其余情况 | 保持上限 |

取 `T = max_num_batched_tokens`，本步实际调度 D 个 decode token，剩余 `R = T - D`。静态分块可用 R，动态分块在 R 大于 0 时可用 `max(1, R * R // T)`，否则为 0。例如 T 为 1024 且 D 为 256 时，静态可用 768，动态可用 576。总预算在进行中的分块与新请求之间共享。重算按 prefill 计。无分块时新提示要能一次放进预算。预留容量按 `min(prompt_tokens + max_tokens, max_model_len) - 1` 检查单个请求能否完成，即使可能提前遇到 EOS，也按最坏长度检查。

## 4. 监控与 Benchmark

使用 perf_counter 秒作为单调时间基准，输出延迟用毫秒。add_request 返回请求 ID 并接受可选 arrival_time。get_metrics() 提供 JSON 可序列化的系统快照，drain_request_metrics() 取走已完成明细，reset_metrics() 仅允许空闲时使用。详细跟踪按需开启，Benchmark 主动取走完成记录。

| 指标 | 口径 |
|---|---|
| 队列、prefill、decode | 首次调度减计划到达，首 token 减首次调度，最后 token 减首 token。均为墙钟阶段时长，含阶段内暂停，不声称是独占 GPU 耗时 |
| TTFT、端到端 | 从计划到达到首个、最后一个实际生成 token |
| ITL、TPOT | 相邻输出间隔，每请求 TPOT = decode 时间 / (输出数 - 1)。单输出无 ITL，TPOT 为 null |
| 请求、输出、总吞吐 | 完成数、实际输出数、原始输入加实际输出数分别除以同一测量窗口。另计实际调度 token，含重算 |
| Goodput | 满足全部已配置延迟上限的完成请求数除以同一时长。边界包含等号，单 token 不受 TPOT 约束。未设置 SLO 则为空 |
| 系统状态 | waiting/running 当前与峰值、KV 使用率和峰值、前缀命中、抢占、步数、批大小和预算。真实压测可选按间隔采样 GPU 利用率和显存 |

保留 serving_bench.py 入口，支持固定种子、预热、泊松到达和突发、共享前缀、SLO 阈值和 JSON 导出。请求级延迟输出均值、P50/P90/P95/P99，ITL 按所有相邻 token 间隔合并。输入在计时外生成。排队从计划到达开始，最后一个请求完成才停止计时。CPU 模拟使用真实调度器和确定性假执行器，单独标注模拟，禁止调用 CUDA、NCCL、nvidia-smi 或加载模型。

### 使用指标

```python
# llm 初始化时传入 enable_metrics=True
llm.reset_metrics()
request_id = llm.add_request(prompt_ids, sampling_params)
while not llm.is_finished():
    finished, _ = llm.step()
    snapshot = llm.get_metrics()
    for row in llm.drain_request_metrics():
        print(row["request_id"], row["ttft_ms"], row["tpot_ms"])
print(snapshot["cache"])
```

`get_metrics()` 的时间窗口从初始化或重置到取快照的时刻，包含其中的空闲时间。请求完成时累计原始输入，生成时逐 token 累计输出。系统计数和缓存统计默认可读。详细记录占用空间随未取走的请求和输出 token 数增长，长时间运行时应定期调用 `drain_request_metrics()`。请求首次被调度前可在等待队列中停留多步，抢占不会重置首次调度和首 token 时间。

- `bench.py` 用固定种子生成长度在 100 到 1024 的输入和输出，使用离线 `generate()`。总时长包含正式批次提交与结果解码。请求首尾时间取自引擎实际出 token 的步骤。
- `serving_bench.py` 可用 `--request-rate 0` 或 `inf` 生成突发流量，正数表示每秒泊松到达率。在线模式不包含 HTTP 或客户端延迟。用 `--warmup-requests` 调整预热，预热使用不同随机输入。用 `--shared-prefix-len` 控制公共前缀。默认块长 256，重复 128 token 的请求不能命中完整块。
- `--json-output FILE` 保存模式、配置、汇总、系统快照、请求、可选 GPU 样本与步骤记录。在线模式的 `--record-steps` 开启逐步采集，每行含本轮调度时的准入上限、有效批大小、prefill 预算、实际 prefill/decode token 数和输出数，队列与 KV 使用率取本轮完成后状态。峰值使用率在回收完成请求前采样。开启跟踪有额外 CPU 与内存成本，比较策略时保持相同设置。
- `--slo-ttft-ms`、`--slo-tpot-ms`、`--slo-e2e-ms` 可单独或组合使用。指定任一阈值时输出 `slo_passed`、`slo_attainment`、`goodput_rps`。
- `--simulate` 的执行器每步按 1 ms 加每个本步输入 token 0.01 ms 推进虚拟时钟，输出固定 token。模拟只检查控制流程和指标公式，不使用任何权重。可通过 `--num-kvcache-blocks` 缩小 CPU 模拟池以触发抢占。

### CPU 复现

在仓库根目录使用 Python 3.10 到 3.12，调度模拟只依赖 NumPy 和 xxhash。runner 张量测试使用 CPU PyTorch 和模拟的模型，缺少 PyTorch 时相关用例会跳过。

```bash
export CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s tests -v
python -B bench.py --simulate --num-requests 8 --json-output /tmp/nanovllm-offline.json
python -B serving_bench.py --simulate --num-requests 48 --request-rate 0 \
    --seed 33 --warmup-requests 3 --max-num-seqs 32 --max-num-batched-tokens 128 \
    --random-input-len 513 --shared-prefix-len 512 --random-output-len 16 \
    --chunked-prefill --adaptive-batching --dynamic-chunked-prefill \
    --slo-ttft-ms 100 --slo-tpot-ms 50 --record-steps --json-output /tmp/nanovllm-steps.json
```

保留 `--chunked-prefill`，分别关闭两个可选开关、只开自适应、只开动态分块和同时开启。每组使用不同文件名。对照场景包括无共享前缀、共享 512 token、只给 8 个 KV 块、每秒 10 请求的泊松到达。

## 5. 验收计划

**CPU 阶段** 使用标准库 unittest，不下载模型。覆盖 B-1/B/B+1、预算 128 处理 300 token、预算 256 混合 1 和 300、1025/1024、零采样、共享块命中与回收、重算、软上限伸缩、四种策略组合、超过 1 MiB 的多进程管道往返、长历史单 token 消息、请求时间公式与统计重置。用短请求和重复 513 token 前缀分别校验零命中和实际命中。每次检查输出长度、引用守恒、无空转、无越界和最终回收。

**GPU 阶段等待用户明确许可**。不启动 GPU 或后台定时任务。获准后按单卡 eager、TP=2、TP=8 顺序验证相同输入的 logits/输出、整批无采样与混合批、长上下文、大消息、反复启动退出、CUDA Graph 与 eager 一致性，最后进行四组策略压测和持续 GPU 监控，记录环境、参数和统计分位数。

### 待授权的 GPU 验证清单

下列项目均未运行，未安排后台测试。参考模型为 Qwen3-14B BF16。先确认单机资源分配与可见卡数，使用相同权重、prompt 和固定 token 序列检查数值，随机采样结果不能作为唯一对照。

| 状态 | 场景 | 通过条件 |
|---|---|---|
| 待授权 | 单卡 eager，300/128、1025/1024、混合 1+300/256 | 中间分块无输出，完成时索引正确。相同 token 历史下，分块与整段前向的末位 logits 在选定 BF16 容差内一致 |
| 待授权 | 先单卡再 TP=2、8，重复 513 token 输入并交错完成 | 命中 512 token 前缀时输出与无缓存基线一致。共享块引用正确，完成后在用块归零 |
| 待授权 | TP=2、8，512 条 1024 上下文，另测 128 条 4096 上下文 | 原本会超过 1 MiB 的历史输入可以持续解码，所有 rank 对齐，检查峰值显存和 CPU 调度成本。另以 CPU 大帧测试验证管道本身 |
| 待授权 | 纯 decode 的 CUDA Graph，对照 eager，含非整桶批次和混合批 | 填充行不写 KV，实际行输出一致。混合批与 prefill 走 eager，无空块表访问 |
| 待授权 | TP 反复启动、退出，受控测试 worker 异常 | 无卡死、无残留进程，通信端点和分布式进程组释放 |
| 待授权 | 八卡四组策略，128/100 基线和长共享前缀负载，至少三轮 | 核对实际输入输出数，比较输出吞吐、P95/P99 TTFT、TPOT、ITL、Goodput、抢占和命中率。用 `--gpu-monitor-interval 2` 采集设备级利用率及显存，辨别同机其他任务影响 |
