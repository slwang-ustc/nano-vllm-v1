# 单卡对比 Nano-vLLM 与 Nano-vLLM-v1

[English](../en/engine-comparison.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

[统一工具](../../benchmarks/engine_compare/)在同一张 GPU 上依次运行两个引擎，比较离线吞吐量和进程内在线延迟。
每轮两端共用 Python 环境、模型权重、输入 token、目标输出长度和计划到达时间。
调度、注意力实现和 Python 开销都会影响整体表现。

## 准备环境

A 使用本地可信的 [Nano-vLLM 原版](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8)，
B 使用当前仓库。两个仓库的 Python 包都叫 `nanovllm`，请分别保留两份源码，在 V1 根目录执行命令。
工具为每个引擎启动独立进程，核对已加载模块的来源。[首页图表](../../README.zh-CN.md#单卡性能对比)
对应的引擎版本是 A 的 `bb823b3` 和 B 的 `665cfc7`。这两个版本号标识引擎源码，
执行对比命令应使用含 `benchmarks/engine_compare/` 的工作树。

兼容环境示例包括 A100 80GB PCIe、Python 3.10.4、PyTorch 2.7.1+cu126、CUDA 12.6、
Triton 3.3.1、FlashAttention 2.8.1、NCCL 2.26.2、NumPy 2.2.6、safetensors 0.5.3
和 xxhash 3.5.0。两端共用的 Transformers 需要将 `dtype` 和 `torch_dtype` 都解析成 BF16。
要复用现有的 GPU 依赖，可将 `VIRTUAL_ENV_DIR` 设为新目录并执行

```bash
python -m venv --system-site-packages "$VIRTUAL_ENV_DIR"
source "$VIRTUAL_ENV_DIR"/bin/activate
python -m pip install transformers==4.57.1 tokenizers==0.22.1
python -m pip check
```

将 `NANO_VLLM_REPO` 设为原版仓库路径，`QWEN3_MODEL` 设为本地 Qwen3-14B BF16 模型目录，
`GPU_INDEX` 设为可用的单张物理卡编号（0–3）。工具遵循设备掩码，要求 GPU 空闲，
能通过 `nvidia-smi` 核验 ECC、恢复和行重映射状态，并且 TCP 端口 2333 空闲。

## 预览与运行

默认套件 `standard` 包含 D1、D2、S1、S2。两个套件各自校准，输出目录互相独立。
每次新实验先设置共同的输出路径，再用 `plan` 在 CPU 上核对两端配置并预览负载。
省略 `--model` 时只检查仓库与输入。预览默认每秒 8 个请求。

```bash
out="benchmarks/results/nano-vllm-vs-v1/$(date +%Y%m%d-%H%M%S)"
suite=standard
run_dir="$out/$suite"

python -B -m benchmarks.engine_compare plan --suite "$suite" \
    --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL"
```

确认预览结果和 GPU 状态后，在同一终端运行实测。工具会重新校准到达率。

```bash
python -B -m benchmarks.engine_compare run --suite "$suite" \
    --baseline-repo "$NANO_VLLM_REPO" --model "$QWEN3_MODEL" \
    --gpu "$GPU_INDEX" --output-dir "$run_dir"
```

给 `run` 加上 `--pilot-only` 可在校准完成时停止。
继续时保留原来的 `$run_dir` 和套件，将 `--pilot-only` 换成 `--resume`。
已完成的配对需通过环境和文件摘要校验。中途失败的配对保留原记录，双方一起重测。
要补做 S3，保持 `$out` 不变，从 `suite=s3` 开始重新设置 `run_dir` 并运行两条命令。

## 场景与校准

长度表示输入 → 输出 token 数。工具使用合成 token ID，打乱混合长度请求的顺序。
每个场景将序列上限设为该场景的请求总数，避免两个引擎对每步选中数和活跃请求数的限制差异影响比较。
实际并发仍受 KV 缓存容量约束。

| 场景 | 到达方式 | 请求组成 |
|---|---|---|
| D1 | 离线整批 | 256 条，输入与输出长度分别在 100–1,024 间均匀采样，沿用原版抽样顺序和种子 0 |
| D2 | 离线整批 | 32 × 128→64、20 × 512→128、12 × 3,072→32 |
| S1 | 进程内泊松到达 | D2 各组数量翻倍，共 128 条 |
| S2 | 进程内解码期间突发 | 16 × 128→128 计划于 0 毫秒到达，8 × 3,072→32 计划于 500 毫秒到达 |
| S3 | 进程内泊松到达 | D2 各组数量乘 16，共 1,024 条 |

校准时以种子 90 生成同配比请求，两端分别一次性接收全部请求。请求数除以完成耗时（秒）得到请求吞吐量。
S1 使用 128 条请求校准，取较低吞吐量的 80% 作为共同到达率。S3 使用 1,024 条请求独立校准，取较低吞吐量的 90%。
该速率在四轮正式测量中保持不变，仅用于选定共同负载，不能据此估计饱和率。校准和 S2 重叠预检均不计入图表。

## 测量方法

- 单卡 TP1，eager 模式，禁用 CUDA Graph，保留原生 `torch.compile`。上下文上限 4,096，
  每步预算 2,048，每个 KV 块容纳 256 个 token，显存比例 0.80。两端以校准时较小的物理容量作为逻辑容量。
  V1 启用静态分块预填充，关闭自适应批处理、动态分块和内置请求明细。
- 每个进程依次预热 2 × 128→8、1 × 128→2、1 × 3,072→3 和 16 × 128→4。
  每个场景前重置调度器、逻辑缓存与采样种子。温度 0.6，忽略 EOS。
  工具核对实际输出长度、token 范围和 KV 回收，采样内容可能不同。
- 两端按 AB、BA、AB、BA 的顺序运行四轮。每轮每端依次运行 D2、S2、S1、D1，独立套件只运行 S3。
  四轮种子为 100–103，D1 固定为 0，S2 第二波的输入种子额外加 10,000。
- 离线吞吐量为实际输出 token 数除以 `generate` 的完整墙钟耗时，包含反分词。
  在线通过进程内 `add_request` 和 `step` 回放，请求在调度步之间入队。
  调度后处理结束时记录实际新增 token 的时间，不含 HTTP 和反分词开销。

## 图表与统计口径

报告使用分组纵向柱状图，每组并排展示两个引擎。默认套件共 10 张图，D1 和 D2 在同一张图中比较
输出吞吐量（token/秒），S1 有 4 张延迟图，S2 有 5 张。S3 单独生成 4 张延迟图。

`run` 和 `report` 默认生成中文图（`--chart-language zh-CN`）。加上 `--chart-language en`
可生成文件名以 `-en.svg` 结尾的英文图。语言只影响图表，续跑时请保持与原运行相同的语言。

每张延迟图横轴依次为 **平均、P50、P95、P99**，纵轴为毫秒。每个引擎先在每一轮内分别计算
均值及三个百分位数，再对各统计量取四轮中位数。离线吞吐量也取各引擎四轮的中位数。

| 延迟图 | 每轮的统计样本 |
|---|---|
| 首 token 延迟（TTFT） | 每条请求从计划到达到首个输出 token 的时间，含入队前等待 |
| 每个后续 token 的平均耗时（TPOT） | 每条请求首末输出 token 的时间差除以（输出 token 数 − 1） |
| 端到端延迟（E2E） | 每条请求从计划到达到最后一个输出 token 的时间 |
| 相邻 token 间隔（ITL） | 汇集所有入选请求的相邻输出 token 时间差，每个间隔算一个样本 |
| 最长停顿（仅 S2） | 对每条入选请求取其全部相邻输出间隔的最大值，每条请求贡献一个样本 |

S1 和 S3 统计全部请求。**S2 的五张图只统计首波 16 条请求**，第二波 8 条长输入用于在解码期间施加负载。
最长停顿图展示这 16 个最大值的分布。

[报告工具](../../benchmarks/engine_compare/report.py)在 `trials.csv` 中保留各端原值，
在 `pairs.csv` 中先按同一轮的 A、B 配对。`summary.json` 分别汇总各端原值和配对变化的
P25、中位数、P75。离线吞吐倍率为 `B/A`，延迟降幅为 `100 × (A−B)/A`，正值表示 V1 更快。
直接相除两根柱子的高度可能得不到配对倍率。S3 另存 `stalled_requests_pct`，
每条至少出现一次 **超过 500 ms** 间隔的请求只计一次，降幅按 A−B 计算百分点。

## 复核与重新出图

实验输出目录包含清单、共享请求文件、进程日志、逐请求明细和校验和。
`report/` 保存逐轮数据、配对统计、汇总和 SVG 图表。这些输出均保留在本机。
中英文首页各使用 [assets/engine-comparison](../../assets/engine-comparison/) 中对应的 9 张 PNG。
中文图保留原文件名，英文图用 `-en.png` 后缀。可按[英文导出步骤](../en/engine-comparison.md#export-the-readme-charts)
在 CPU 上用同一批测量记录生成英文图。
将 `run_dir` 设为含 `manifest.json` 和 `SHA256SUMS` 的单套件目录，在 CPU 上核验并生成报告。
`report` 从实验清单识别套件，每次出图请使用新的 `--output-dir`。

```bash
(cd "$run_dir" && sha256sum -c SHA256SUMS) &&
python -B -m benchmarks.engine_compare report --input-dir "$run_dir" \
    --output-dir "${run_dir}-review-$(date +%Y%m%d-%H%M%S)"
```

## 导出首页图表

执行[首页的复现命令](../../README.zh-CN.md#复现性能对比)后，沿用其中的 `$out`，该目录下包含
`standard/` 和 `s3/`。以下 Bash 命令将选定的 9 张图导出到本机 `png/` 目录。
请先安装支持 SVG 的 `gdk-pixbuf-thumbnailer` 和中文字体，例如 Noto Sans CJK SC。

```bash
mkdir -p "$out/png"
for svg in "$out"/standard/report/{offline-throughput,s2-e2e,s2-tpot,s2-ttft,s2-max-itl}.svg \
           "$out"/s3/report/s3-{e2e,tpot,ttft,itl}.svg; do
    name=$(basename "$svg" .svg)
    gdk-pixbuf-thumbnailer -s 1200 "$svg" "$out/png/$name.png" || break
done
```
