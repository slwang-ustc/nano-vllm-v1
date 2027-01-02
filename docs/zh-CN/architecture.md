# 引擎架构

[English](../en/architecture.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

Nano-vLLM-v1 在单台主机上运行一个引擎。引擎维护请求队列和序列到缓存块的映射，
推理进程各自持有模型分片，并在 GPU 显存中保存键和值。职责分离后，CPU 模拟器
可以在不加载模型权重的情况下执行同一套调度逻辑。

## 从输入到输出

| 阶段 | 执行内容 | 源码 |
|---|---|---|
| 提交 | 对文本分词或接收 token ID，创建带请求 ID 的序列，调用 `Scheduler.add()` 校验并一次入队，再记录接收数。 | [LLMEngine](../../nanovllm/engine/llm_engine.py) |
| 调度 | 先处理解码，再继续未完成的提示词，最后在 token、序列数和缓存限制内接纳新请求。 | [Scheduler](../../nanovllm/engine/scheduler.py) |
| 预留 | 固定匹配的前缀块，分配写入空间，将本步计划写满的块登记到全局索引，供同批后续请求复用。 | [BlockManager](../../nanovllm/engine/block_manager.py) |
| 执行 | 构建位置、注意力元数据和物理 KV 槽位。完成模型前向后，仅对本步已处理到当前输入末尾的序列采样。 | [ModelRunner](../../nanovllm/engine/model_runner.py) |
| 后处理 | 校验批次，推进缓存长度，追加采样 token，释放已完成请求的块引用，清空待写满的物理块号集合。 | [Scheduler](../../nanovllm/engine/scheduler.py) |
| 统计 | 记录每步计数。开启明细后，记录各个输出 token 的产生时间。 | [EngineMetrics](../../nanovllm/engine/metrics.py) |

引擎重复以上过程，直到等待队列和运行队列都为空。一次分块预填充可以只推进
[KV 缓存](kv-cache.md)，不产生输出 token。[调度器指南](scheduler.md) 用一个
混合批次演示了逐步执行的过程。

## 运行 Qwen3 稠密模型

使用 Python 3.10–3.12、NVIDIA GPU、支持 CUDA 的 PyTorch 和 NCCL。
项目还依赖 FlashAttention、Triton、Transformers 和 xxhash。版本要求见
[项目配置](../../pyproject.toml)。在 GPU 环境中进入仓库根目录安装项目。

```bash
python -m pip install -e .
```

执行器会创建 [Qwen3ForCausalLM](../../nanovllm/models/qwen3.py) 实例。
本地稠密模型目录中需包含分词器、`config.json` 和所有权重分片。
[权重加载器](../../nanovllm/utils/loader.py) 直接读取模型目录下的
`*.safetensors` 文件。启动前请检查权重索引中列出的分片是否齐全。

替换模型路径后，将下面的代码保存为 Python 脚本。保留主入口判断，
避免子进程重复启动引擎。

```python
from nanovllm import LLM, SamplingParams


def main():
    llm = LLM(
        "/path/to/Qwen3-14B",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_num_batched_tokens=1024,
        adaptive_batching=True,
        dynamic_chunked_prefill=True,
        enable_metrics=True,
    )
    try:
        prompts = ["Explain prefix caching.", "What is a decode step?"]
        params = [SamplingParams(temperature=0.6, max_tokens=n) for n in (128, 64)]
        for result in llm.generate(prompts, params):
            print(result["text"], len(result["token_ids"]), result["finish_reason"])
        print(llm.get_metrics()["cache"])
        print(llm.drain_request_metrics())
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
```

`generate()` 接受字符串列表或由多条 token ID 序列组成的列表。可以整批共用一组
[SamplingParams](../../nanovllm/sampling_params.py)，也可以每条输入单独设置。
采样器要求 `temperature > 1e-10`。引擎按输入顺序返回结果字典，每条包含
`text`、`token_ids` 和 `finish_reason`。[调度器](scheduler.md#单条请求的-kv-容量)按优先级依次判断
`eos`（`ignore_eos=True` 时跳过）、`max_tokens`、`max_model_len` 和 `kv_capacity`。
处理聊天消息时，请先按 [example.py](../../example.py) 的示例套用分词器的聊天模板。

手动调度时，`add_request()` 返回请求 ID。要切换到 `generate()` 处理新提示，请先
调用 `step()` 直到 `is_finished()` 为真，取回所有带请求 ID 的结果。
`step()` 默认返回本步完成的
`(request_id, output_token_ids)` 列表，以及这些已完成请求的输入和输出长度之和。
`step(return_finish_reason=True)` 将列表中的每项扩展为
`(request_id, output_token_ids, finish_reason)`，长度之和保持不变。
要了解每步实际处理量和首 token 时间，可使用[指标接口](metrics.md)。

## 推理执行与张量并行

| [引擎参数](../../nanovllm/config.py) | 默认值 | 作用 |
|---|---|---|
| `tensor_parallel_size` | `1` | 每张 GPU 启动一个进程，单机使用 1 至 8 个 rank。 |
| `max_model_len` | `40960` | 有效上限还受模型支持的最大位置数限制。 |
| `gpu_memory_utilization` | `0.9` | 引擎根据显存总量的这一比例和预热测得的消耗计算 KV 预算。 |
| `enforce_eager` | `False` | 设为 `True` 时关闭 CUDA Graph，部分算子仍使用 `torch.compile`。 |
| `enable_metrics` | `False` | 保存已完成请求的时间明细，直到调用方取走。 |

引擎在启动工作进程前先确定有效上下文上限，校验[调度预算](scheduler.md#配置与入队检查)。
预热输入长度取每步预算和有效上下文上限的较小值。关闭分块且未指定预算时，
较长的上下文会增加预热工作量，可能改变可用于 KV 缓存的显存。

只需启动一个 Python 进程。引擎会创建其余 rank，通过 `tcp://localhost:2333`
初始化 NCCL。启动前请确认该端口空闲。张量并行度不能超过可见 GPU 数，
并且必须能整除注意力头数、KV 头数、词表大小和参与切分的线性层维度。

- **初始化**。各 rank 在加载权重后使用合成输入执行前向，测量显存峰值，再分配 KV。
  所有 rank 统一采用其中最小的可用块数。[启动流程](../../nanovllm/engine/workers.py)
  会在设备初始化、权重加载、显存评估、KV 分配和可选的图捕获结束后逐阶段确认所有进程就绪。
  rank 0 在每个检查点等待其他进程的上限为 600 秒。[性能测试](benchmark.md) 还会单独预热请求。
- **传输**。rank 0 将本步的 [StepBatch](../../nanovllm/engine/ipc.py) 序列化一次，
  通过独立管道发给各工作进程。每条序列携带本步 token 切片、已缓存长度和完整块表。
  抢占后可据此重建位置，无需传输完整历史。该方式移除了原来的 1 MiB 消息限制，
  每批写入单个工作进程的 POSIX 管道最多等待 60 秒。管道超时无法中断已经开始的 GPU 内核或 NCCL 集合通信。
- **注意力计算**。[Triton 内核](../../nanovllm/layers/attention.py) 将 KV 写入指定槽位。
  所有 eager 批次都使用变长 FlashAttention，包括纯解码批次。CUDA Graph 回放使用
  `flash_attn_with_kvcache`，要求有块表、已捕获的图能容纳当前批次，且每行恰好解码一个 token。
  单 token 提示词仍属于预填充。填充行的槽位为 `-1`，因此跳过 KV 写入。
- **采样**。如果当前没有需要采样的序列，所有 rank 都跳过语言模型输出层。
  否则，各 rank 计算各自的词表分片，将 logits 汇集到 rank 0 采样。
  使用完毕后调用 `exit()` 释放工作进程和管道。

### 调度步失败后如何处理

在 `step()` 中，若调度、批次执行、指标更新或后处理失败，引擎会取消未完成的请求、
释放资源并重新抛出原始异常。派发前的 `BatchPreparationError` 和 CPU 仿真推进时钟时的异常
也按此规则处理。引擎会丢弃当前批次。要继续推理，请重新创建 `LLM` 实例。

如果 `generate()` 在两步之间中断，例如更新进度条时出错，引擎可能仍然可用且队列中还有请求。
此时请调用 `step()` 直到 `is_finished()` 返回真，再提交新请求，也可调用 `exit()` 取消剩余请求。

## 验证

在仓库根目录运行[测试套件](../../tests)。调度和模拟测试需要 NumPy 和 xxhash。
安装 CPU 版 PyTorch 后还可运行使用 CPU 张量和模拟设备调用的执行器测试。

```bash
python -m unittest discover -s tests -v
```

CPU 测试覆盖调度、缓存引用、指标计算、超过 1 MiB 的管道消息和
[实验恢复](experiments.md)。下表列出硬件验证项目。比较 logits 时应固定 token 历史，
以免随机采样改变后续输入。

运行 `python -B -m tests.gpu plan` 可在不访问设备的情况下查看[测试阶段](../../tests/gpu/plan.py)。
测试工具按阶段限制，从物理编号 0–3 中选择一张、两张或四张卡。`prefix` 阶段使用单卡，
`tp` 阶段选择部分用例，将 TP2 或 TP4 与 TP1 对照。TP8 及下表的大并发长上下文负载需另行实验。

| 硬件验证场景 | 检查内容 |
|---|---|
| 单卡 eager | 对比整段和分块预填充的 logits。覆盖 300 token 配 128 预算、1025 token 配 1024 预算，以及 1 和 300 token 混合输入配 256 预算。 |
| 前缀复用 | 使用长度为 513、共享前 512 个 token 的输入，将同批复用和跨批复用时的 logits 分别与单独冷启动时比较，核对所有块引用最终归零。 |
| TP 2 和 8 的长上下文 | 分别解码 512 条长度为 1024 的序列和 128 条长度为 4096 的序列，检查各 rank 一致性、显存峰值和进程间通信成本。 |
| CUDA Graph | 比较纯解码与 eager 的结果，包括填充后的批次，确认预填充和混合批次走 eager 路径。 |
| 工作进程生命周期 | 重复启动与退出，包含受控的工作进程故障，检查端口、管道和进程组是否释放。 |
| 策略对比 | 在短请求与共享长前缀负载下重复实验，检查预热隔离、设备采样、吞吐、尾延迟、抢占和缓存命中。 |
