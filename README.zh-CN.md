# Nano-vLLM-v1

[English](README.md) · **简体中文**

Nano-vLLM-v1 是一个面向 **Qwen3 稠密模型**的轻量级推理引擎，适合学习推理框架的工作原理和研究调度策略。
它基于 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，借鉴
[vLLM V1 的调度机制](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)，
在同一步内优先安排解码，再用剩余预算处理预填充。调度器还可根据 KV 缓存压力和解码负载，
分别调整并发准入上限和预填充预算。

张量并行时，主进程通过独立管道向各工作进程发送本步所需的 token 和调度信息。
项目还提供请求级与系统级指标，支持可复现的对照实验。你可以在 CPU 上模拟排队、抢占和前缀复用，
也可以在 NVIDIA GPU 上运行本地模型，测量吞吐量和延迟。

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
| 前缀缓存 | [复用匹配的 KV 块](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L92) | 还可分别统计 [token 级和请求级命中率](docs/zh-CN/kv-cache.md) |
| 张量并行进程间消息 | 使用[固定 1 MiB 共享缓冲区](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L41-L48) | 通过[每个进程的独立管道](nanovllm/engine/ipc.py)传输本步 token 切片和块表 |
| 性能测试 | [离线吞吐量测试](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/bench.py) | 支持离线和在线负载、CPU 模拟及[调度策略消融实验](docs/zh-CN/experiments.md) |

例如，一个请求正在解码时，又来了一个长度为 300 个 token、未命中前缀缓存的请求。
假设每步预算为 256 个 token，Nano-vLLM 会先预填充 256 个 token，推迟解码。
Nano-vLLM-v1 开启静态分块后，同一步可以解码 1 个 token，并预填充 255 个 token。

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

使用 **Python 3.10–3.12**，在仓库根目录执行以下命令。

### 在 CPU 上体验调度器

以下命令模拟 20 个同时到达的请求。`--length-mix` 的每一项按
`输入 token 数:输出 token 数:权重` 编写，示例中的权重会生成 12 条短请求、
6 条中等长度请求和 2 条长请求。模拟器使用合成 token 和虚拟时钟，适合检查
调度行为。评估硬件吞吐量和推理延迟时，请使用真实模型。

```bash
python -m pip install numpy xxhash
python serving_bench.py --simulate --num-requests 20 --request-rate 0 --warmup-requests 0 \
    --length-mix 32:8:60 257:16:30 513:32:10 --max-num-batched-tokens 128 \
    --adaptive-batching --dynamic-chunked-prefill
```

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

聊天模板用法见 [example.py](example.py)。要复现 32 次调度对照实验，请阅读
[实验指南](docs/zh-CN/experiments.md)。

## 技术文档

如果你正在学习大模型推理框架，可以跟着这些文档追踪一个请求从入队到生成的全过程，
结合源码理解调度器如何分配计算资源、KV 缓存如何避免重复计算，再通过对照实验观察这些设计对吞吐量和延迟的影响。

| 文档 | 内容 |
|---|---|
| [引擎架构](docs/zh-CN/architecture.md) | 跟踪请求执行流程，配置 GPU 工作进程。 |
| [调度器](docs/zh-CN/scheduler.md) | 理解请求准入、token 预算和抢占重算。 |
| [KV 缓存](docs/zh-CN/kv-cache.md) | 跟踪缓存块的复用过程，复现前缀命中。 |
| [性能测试](docs/zh-CN/benchmark.md) | 运行离线批量推理，或在进程内模拟在线请求到达。 |
| [性能指标](docs/zh-CN/metrics.md) | 解读延迟、吞吐量、有效吞吐量和缓存统计。 |
| [对照实验](docs/zh-CN/experiments.md) | 比较调度策略、扫描多组参数并恢复中断的实验。 |

## 致谢与许可

本项目基于 Xingkai Yu 的 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，
调度设计借鉴了 [vLLM](https://github.com/vllm-project/vllm)。
项目采用 [MIT 许可证](LICENSE)。
