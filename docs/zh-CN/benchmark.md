# 运行单次基准测试

[English](../en/benchmark.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

要测量一整批请求的处理时间，可以用离线压测。要观察生成期间陆续到达的请求如何排队，可以用在线压测。
两个入口都在 Nano-vLLM-v1 引擎进程内执行，计时范围不含 HTTP 和网络延迟。
要让 Nano-vLLM 原版和 V1 回放相同的请求，请参阅[单卡对比指南](engine-comparison.md)。

## 选择入口

在仓库根目录下使用 Python 3.10–3.12 执行命令。CPU 模拟依赖 NumPy 和 xxhash。
两个入口都支持 `--help`，也可以直接查阅[命令行参数定义](../../benchmarks/cli.py)。

| 设置 | [`bench.py`](../../bench.py) | [`serving_bench.py`](../../serving_bench.py) |
|---|---|---|
| 测量范围 | 一次完整的 `generate()` 调用，真实模型推理时包含文本解码 | 从开始回放到最后一个请求完成 |
| 默认负载 | 256 个请求，输入和输出长度分别在 100–1024 个 token 之间独立均匀采样 | 256 个请求，每个输入 128、输出 128 个 token |
| 到达方式 | 整批同时提交 | 默认按泊松过程到达，平均每秒 8 个请求 |
| 预热请求数 / 随机种子 | 1 / 0 | 50 / 100 |
| 每步 token 预算 / 最大运行序列数 | 16384 / 512 | 40960 / 2048 |
| 请求的上下文上限 | 4096 | 40960 |

表中采用默认的非分块策略。省略 `--max-num-batched-tokens` 时，离线从 16384 起算，
在线从 2048 起算，逐个参数点提高到满足[预算约束](scheduler.md#配置与入队检查)的值。
在线默认上下文为 40960，开启分块后，默认预算降至 2048。

**CPU 模拟**使用真实调度器和 KV 块管理器，输出为合成 token。每步虚拟时间增加 1 ms，
本步每个调度的 token 再增加 0.01 ms，空闲时直接推进到下次到达。可用它核对调度决策和计数。
硬件吞吐和延迟需要用真实推理测量。

`--json-output` 默认只写入新文件。如需替换已有报告，请在命令行显式传入 `--overwrite`。
输入配置始终受保护，通过链接指向同一文件的路径也不能作为输出。
`--dry-run` 会忽略配置中的 `json_output`。保存预览时，在命令行用 `--json-output` 单独指定计划文件。

## 回放固定长度的请求

下面同时提交 32 个请求。每个提示有 513 个输入 token，每步预算只有 128，
因此需要[分块预填充](scheduler.md)。所有请求的前 512 个 token 相同，
已有完整块可用时，后续请求便能[复用前缀](kv-cache.md)。

```bash
python serving_bench.py --simulate --num-requests 32 --request-rate 0 \
    --random-input-len 513 --shared-prefix-len 512 --random-output-len 16 \
    --max-num-batched-tokens 128 --max-num-seqs 8 \
    --adaptive-batching --dynamic-chunked-prefill \
    --record-steps --json-output /tmp/nanovllm-prefix.json
```

`--random-*-len` 指定固定长度，随机生成的是输入 token ID。
`--request-rate` 为正值时表示泊松到达率，单位为请求/秒。传入 `0` 或 `inf` 表示突发流量。
在线测量包含首个请求到达前的等待、一步执行期间新请求的等待，以及最后一批请求的排空时间。
只有在线入口接受到达率和逐步跟踪参数。

## 混合请求长度

用**加权长度对**保留输入和输出长度的关联。每项格式为 `输入 token 数:输出 token 数:权重`。

```bash
python bench.py --simulate --num-requests 20 --seed 33 \
    --length-mix 32:8:60 257:16:30 513:32:10 \
    --chunked-prefill --max-num-batched-tokens 128 --max-num-seqs 16 \
    --json-output /tmp/nanovllm-offline.json
```

报告中应有 12 条 `32:8`、6 条 `257:16` 和 2 条 `513:32`。
[负载生成器](../../benchmarks/workload.py)先将正权重归一化，各组配额向下取整，
再按小数余数从大到小补齐。余数相同时按声明顺序分配，最后用指定种子打乱顺序。
每个长度对只能出现一次。使用该模式时，请省略固定长度、长度列表和独立分布选项。

用**均匀分布**独立控制输入和输出长度。区间包含两端，也可以只配置其中一侧，
让另一侧沿用入口的默认值。

```bash
python serving_bench.py --simulate --num-requests 32 --warmup-requests 0 \
    --input-len-distribution uniform --min-input-len 64 --max-input-len 1024 \
    --output-len-distribution uniform --min-output-len 1 --max-output-len 32 \
    --chunked-prefill --max-num-batched-tokens 128 --max-num-seqs 16 --record-steps \
    --json-output /tmp/nanovllm-uniform.json
```

均匀采样的请求统一归入 `uniform` 组，每条记录仍保存实际长度。
每个请求有独立的输出长度目标，并设置 `ignore_eos=True`。
即使完成顺序变化，也可以按 `workload_index` 跨轮对齐请求。
程序在生成报告前会逐条核对输入和输出长度。

### 运行前检查限制

- `--shared-prefix-len` 不能超过最短输入。
- 输入和输出长度之和要在 `--max-model-len` 内。
  加权模式逐对检查，独立均匀分布则检查两侧最大长度之和。
- 每步预算须至少等于 `--max-num-seqs`。关闭分块时还须至少等于 `--max-model-len`，
  即使当前负载只有短输入。命令行和 `--dry-run` 按指定的上下文上限检查。
  需要更小预算时，可启用 `--chunked-prefill` 或 `--dynamic-chunked-prefill`。
- 压测要求完整输出目标长度。请求预热前，程序会按引擎的有效上下文上限和
  [KV 容量](scheduler.md#单条请求的-kv-容量) `C` 逐条检查预热与正式测量请求。
  若 `输入长度 + 输出长度 - 1 > C`，本轮压测报错。
- 模拟还会按 `C = 256 * num_kvcache_blocks` 检查配置允许的最大请求。
  可以用 `--num-kvcache-blocks`（默认 4096）调整模拟时的缓存压力。

## 回放历史压测输入

`--legacy-workload` 在当前调度器上回放本仓库提交 `357860a` 的输入。
默认生成器分开使用多条随机流，单靠相同种子无法复现这些输入。
以下命令按当时的默认设置回放提示词 token ID、目标输出长度和到达时间。

```bash
python bench.py --simulate --legacy-workload
python serving_bench.py --simulate --legacy-workload
```

离线回放使用均匀分布，默认种子为 0。在线回放使用固定长度，默认种子为 100。
即使设置 `--warmup-requests 0`，在线回放也会跳过原版 50 个预热提示词占用的随机数。
在线各轮种子须在 32 位无符号整数范围内。两种回放都请省略 `--length-mix` 和共享前缀。
回放保留当前的预热隔离与计时方式。比较历史吞吐量前，还需核对计时口径及硬件环境。

## 预热与正式测量

1. **模型初始化。** 在 GPU 上，[模型执行器](../../nanovllm/engine/model_runner.py)
   在分配 KV 缓存前用合成输入测量显存峰值。CPU 模拟跳过此阶段。
2. **请求预热。** [基准测试程序](../../benchmarks/runner.py)单独提交一批突发请求，
   经过调度、缓存和采样路径。预热使用独立的随机流，不刻意构造共享前缀。
   `--warmup-requests 0` 仅跳过这一阶段。
3. **正式测量。** 每轮开始时重建逻辑 KV 映射，重置调度策略状态和计数器，
   并重新设置采样种子或归零虚拟时钟。权重与已编译的内核可以保留。
   JSON 中的 `warmup` 单独记录未计入正式结果的预热请求数和耗时。

真实推理请参考 [GPU 环境与引擎架构](architecture.md)，将 `--simulate` 换成
`--model /path/to/Qwen3-14B`，同时去掉模拟专用的 KV 块数。
延迟、达标吞吐与设备采样见[指标说明](metrics.md)，GPU 计划预览与配对比较见[对照实验](experiments.md)。
