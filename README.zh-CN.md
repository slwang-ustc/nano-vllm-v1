<h1 align="center">
  <img src="assets/logo.png" alt="Nano-vLLM-v1" width="510">
</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

Nano-vLLM-v1 是一个帮助开发者学习大语言模型推理原理的轻量级推理引擎。

项目沿用 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的自动前缀缓存和分块预填充，
新增 [vLLM V1 风格](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)的预填充与解码混合调度、
四种请求调度策略和请求级指标统计。[离线与在线基准测试](#基准测试)均支持 CPU 仿真和 GPU 真实推理，
可生成固定长度、均匀分布或长短混合的请求负载。

## 核心功能

- **推理执行** — 支持分页 KV 缓存、自动前缀缓存、FlashAttention 和张量并行。
  部分算子使用 `torch.compile`，符合条件的纯解码批次可使用 CUDA Graph。
- **请求调度** — 支持连续批处理、分块预填充和抢占后重算。自适应批处理和动态分块预填充可独立启用。
- **对照实验** — 支持混合长度请求、参数扫描和断点续跑。可查看延迟分位数、
  缓存命中率以及满足延迟目标的有效吞吐量。

使用 `--ablation scheduling` 可在相同负载下比较四种调度策略。四组均开启分块预填充。

| 策略 | 并发准入上限 | 预填充预算 |
|---|---|---|
| `static` 静态基线 | 固定 | 解码后的全部剩余预算 |
| `adaptive` 自适应批处理 | 随缓存压力和排队情况调整 | 解码后的全部剩余预算 |
| `dynamic` 动态分块预填充 | 固定 | 随解码负载调整 |
| `both` 两者同时启用 | 随缓存压力和排队情况调整 | 随解码负载调整 |

## 与 Nano-vLLM 的区别

两个项目都支持分块预填充和前缀缓存。下表以 [Nano-vLLM 的 `bb823b3` 版本](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 为对照。

| 对比项 | Nano-vLLM | Nano-vLLM-v1 |
|---|---|---|
| 请求调度 | 优先预填充，每步在[预填充和解码之间二选一](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L73) | [优先解码](docs/zh-CN/scheduler.md)，同一步内可用剩余预算执行预填充 |
| 负载控制 | 使用固定的并发上限和 token 预算 | 可在硬上限内动态调整请求准入数量和预填充预算 |
| 前缀缓存 | [复用匹配的 KV 块](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L92) | 支持[同批次内复用完整前缀块](docs/zh-CN/kv-cache.md)，最新副本被覆写后仍可复用旧副本，分别统计同批复用和跨批命中 |
| 张量并行进程间消息 | 使用[固定 1 MiB 共享缓冲区](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L41-L48) | 通过[每个进程的独立管道](nanovllm/engine/ipc.py)传输本步 token 切片和块表 |
| 性能测试 | [离线吞吐量测试](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/bench.py) | 支持离线和在线负载、CPU 模拟及[调度策略消融实验](docs/zh-CN/experiments.md) |

例如，一个请求正在解码时，又来了一个长度为 300 个 token、未命中前缀缓存的请求。
假设每步预算为 256 个 token，Nano-vLLM 会先预填充 256 个 token，推迟解码。
Nano-vLLM-v1 开启静态分块后，同一步可以解码 1 个 token，并预填充 255 个 token。

## 单卡性能对比

在同一张 NVIDIA A100 80GB PCIe 上，**Nano-vLLM**（蓝色，`bb823b3`）和 **Nano-vLLM-v1**
（橙色，`665cfc7`）使用 Qwen3-14B BF16 回放相同请求。两端均采用 eager 模式，关闭 CUDA Graph。

Nano-vLLM-v1 在所有场景中均采用 **`static` 静态调度策略**。每步优先安排解码，再用剩余的 token
预算执行分块预填充。自适应批处理和动态分块预填充均已关闭。

每根柱子展示四次测量的中位数。在线测试在进程内回放请求，不含 HTTP 开销。

### 离线吞吐量

左侧为 256 条输入和输出长度均匀随机的请求，右侧为 64 条短、中、长输入混合的请求。
纵轴为每秒输出的 token 数，越高越好。

<p align="center">
  <img src="assets/engine-comparison/offline-throughput.png" width="720" alt="均匀随机长度和长短混合两组请求的离线输出吞吐量">
</p>

### 泊松到达的 1,024 条请求

在相同到达率下，Nano-vLLM-v1 的**端到端延迟**、**每个输出 token 的平均耗时**（TPOT）
和**相邻 token 间隔**（ITL）均低于 Nano-vLLM，首 token 延迟（TTFT）更高。
这一结果在平均值、P50、P95 和 P99 上均成立。图中从左到右依次展示这四项统计量，单位为毫秒，越低越好。

<table>
  <tr><th width="50%">端到端延迟</th><th width="50%">每个输出 token 的平均耗时</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s3-e2e.png" alt="泊松到达时的端到端延迟"></td>
    <td><img src="assets/engine-comparison/s3-tpot.png" alt="泊松到达时的 TPOT"></td>
  </tr>
  <tr><th width="50%">首 token 延迟</th><th width="50%">相邻 token 间隔</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s3-ttft.png" alt="泊松到达时的首 token 延迟"></td>
    <td><img src="assets/engine-comparison/s3-itl.png" alt="泊松到达时的相邻 token 间隔"></td>
  </tr>
</table>

### 解码期间突发长输入

首批 16 条请求到达 500 毫秒后，追加 8 条长输入。下图只统计首批 16 条请求。
它们同步输出 token，因此各图中的平均值和三个百分位数相同。最长停顿取每条请求内最大的相邻 token 间隔。

<table>
  <tr><th width="50%">端到端延迟</th><th width="50%">每个输出 token 的平均耗时</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s2-e2e.png" alt="已有请求的端到端延迟"></td>
    <td><img src="assets/engine-comparison/s2-tpot.png" alt="已有请求的 TPOT"></td>
  </tr>
  <tr><th width="50%">首 token 延迟</th><th width="50%">最长停顿</th></tr>
  <tr>
    <td><img src="assets/engine-comparison/s2-ttft.png" alt="已有请求的首 token 延迟"></td>
    <td><img src="assets/engine-comparison/s2-max-itl.png" alt="每条已有请求的最长停顿"></td>
  </tr>
</table>

### 复现性能对比

按[环境准备指南](docs/zh-CN/engine-comparison.md)配置依赖。将 `NANO_VLLM_REPO` 设为原版仓库路径，
`QWEN3_MODEL` 设为本地模型目录，`GPU_INDEX` 设为空闲显卡编号。
在 V1 仓库根目录用同一 Python 环境依次运行两个套件。

```bash
out="benchmarks/results/nano-vllm-vs-v1/$(date +%Y%m%d-%H%M%S)"
for suite in standard s3; do
    python -B -m benchmarks.engine_compare run --suite "$suite" \
        --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL" \
        --gpu "$GPU_INDEX" --output-dir "$out/$suite" || break
done
```

离线和双波突发图保存在 `$out/standard/report/`，1,024 条请求的泊松到达图保存在 `$out/s3/report/`。
将 SVG 转成 PNG 的命令见[导出首页图表](docs/zh-CN/engine-comparison.md#导出首页图表)。

## 整体架构

```mermaid
flowchart LR
    A["Python 接口或压测脚本"] --> E["推理引擎"]
    E --> S["调度器"]
    S <--> K["KV 块管理器"]
    S -->|调度批次| R["模型执行器"]
    R -->|采样结果| E
    E -.-> M["指标统计"]
```

## 快速开始

使用 **Python 3.10–3.12**，在仓库根目录执行命令。没有 GPU 或模型权重时，
可直接从[基准测试](#基准测试)开始体验调度器。

### 在 GPU 上生成文本

在已配置 CUDA、NCCL 和兼容版 PyTorch 的环境中执行 `python -m pip install -e .`。
将下方路径替换为本地 Qwen3 稠密模型目录，其中应包含模型配置、分词器和 safetensors 权重。

```python
from nanovllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM("/path/to/Qwen3-14B", enforce_eager=True, chunked_prefill=True)
    try:
        params = SamplingParams(temperature=0.6, max_tokens=128)
        outputs = llm.generate(["Explain prefix caching."], params)
        print(outputs[0]["text"])
    finally:
        llm.exit()
```

每步预算 `max_num_batched_tokens` 必须至少等于 `max_num_seqs`，关闭分块时还须至少等于有效
`max_model_len`。省略预算时，引擎会按[调度规则](docs/zh-CN/scheduler.md#配置与入队检查)自动设置。
每条提示词须短于有效上下文上限，且能放入 KV 缓存。整批校验通过后才会入队。

每条结果包含 `text`、`token_ids` 和 `finish_reason`。生成时按需分配空间。
若请求因达到 [KV 容量上限](docs/zh-CN/scheduler.md#单条请求的-kv-容量)而截断，
`finish_reason` 为 `kv_capacity`，结果保留最后采样的 token。聊天模板用法见 [example.py](example.py)。

若[调度步执行失败](docs/zh-CN/architecture.md#调度步失败后如何处理)，引擎会取消未完成的请求并关闭。
要继续推理，请重新创建 `LLM` 实例。

## 基准测试

以下四个示例使用相同的 20 条正式测量请求。`--length-mix` 的每一项按
`输入 token 数:输出 token 数:权重` 编写，示例中包含 12 条短请求、6 条中等长度请求和 2 条长请求。

- **CPU 仿真**使用虚拟时钟验证调度行为。运行 `python -m pip install numpy xxhash` 安装依赖。
- **GPU 推理**需要先按上文[配置 GPU 环境](#在-gpu-上生成文本)，再将 `/path/to/Qwen3-14B` 替换为本地模型目录。示例使用单卡，另外执行 10 条预热请求，预热不计入结果。

### 离线基准测试

[`bench.py`](bench.py) 将整批请求一次性提交给 `LLM.generate()`，统计整批完成时间和 token 吞吐量。

**CPU 仿真**

```bash
python bench.py --simulate --num-requests 20 --seed 33 --warmup-requests 0 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill
```

**GPU 推理**

```bash
python bench.py --model /path/to/Qwen3-14B --tensor-parallel-size 1 --enforce-eager \
    --num-requests 20 --seed 33 --warmup-requests 10 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill
```

### 在线基准测试

[`serving_bench.py`](serving_bench.py) 在进程内模拟请求到达，统计排队时间、首 token 延迟和相邻 token 的生成间隔。
`--request-rate 8` 表示平均每秒到达 8 个请求，设为 `0` 则所有请求同时到达。

**CPU 仿真**

```bash
python serving_bench.py --simulate --num-requests 20 --seed 33 --warmup-requests 0 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill \
    --request-rate 8 --record-steps --json-output /tmp/nanovllm-serving.json
```

**GPU 推理**

```bash
python serving_bench.py --model /path/to/Qwen3-14B --tensor-parallel-size 1 --enforce-eager \
    --num-requests 20 --seed 33 --warmup-requests 10 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 --max-num-seqs 16 --chunked-prefill \
    --request-rate 8 --record-steps --json-output /tmp/nanovllm-serving-gpu.json
```

每次运行请为 JSON 报告选择新路径。确认要覆盖旧报告时，可加 `--overwrite`。
在 8 张 GPU 上测试 Qwen3-14B 时，将任一 GPU 命令中的参数改为 `--tensor-parallel-size 8`。
参数扫描和调度策略对比见[实验指南](docs/zh-CN/experiments.md)。

## 技术文档

如果你正在学习大模型推理框架，可以跟着这些文档追踪一个请求从入队到生成的全过程，
结合源码理解调度器如何分配计算资源、KV 缓存如何避免重复计算，再通过对照实验观察这些设计对吞吐量和延迟的影响。

| 文档 | 内容 |
|---|---|
| [引擎架构](docs/zh-CN/architecture.md) | 跟踪请求执行流程，配置 GPU 工作进程。 |
| [调度器](docs/zh-CN/scheduler.md) | 理解请求准入、token 预算和抢占重算。 |
| [KV 缓存](docs/zh-CN/kv-cache.md) | 跟踪缓存块的复用过程，复现前缀命中。 |
| [性能测试](docs/zh-CN/benchmark.md) | 运行离线批量推理，或在进程内模拟在线请求到达。 |
| [单卡性能对比](docs/zh-CN/engine-comparison.md) | 复现 Nano-vLLM 与 V1 的对比实验，核对配对结果并导出图表。 |
| [性能指标](docs/zh-CN/metrics.md) | 解读延迟、吞吐量、有效吞吐量和缓存统计。 |
| [对照实验](docs/zh-CN/experiments.md) | 比较调度策略、扫描多组参数并恢复中断的实验。 |
| [CPU 测试](docs/zh-CN/testing.md) | 对照原版调度轨迹，按种子复现回归问题。 |

## 致谢与许可

本项目基于 Xingkai Yu 的 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，
调度设计借鉴了 [vLLM](https://github.com/vllm-project/vllm)。
项目采用 [MIT 许可证](LICENSE)。
