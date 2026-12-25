# 调度策略对照与参数扫描

[English](../en/experiments.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

先按[单次压测指南](benchmark.md)选好负载。实验矩阵可以改变一项或多项配置，
重复运行各组实验，按轮次比较 Nano-vLLM-v1 的不同调度策略。以下命令均在仓库根目录运行。
对比 Nano-vLLM 原版与当前引擎时，请使用[单卡对比指南](engine-comparison.md)。

## 运行 32 次 CPU 模拟实验

[示例配置](../../benchmarks/configs/mixed-scheduling.json)启用了 CPU 模拟。
每次实验先预热 3 个请求，再测量 40 个请求。按输入和目标输出的 token 数分组，
其中 24 条为 32→8，12 条为 257→16，4 条为 513→32。

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json --dry-run
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu
```

第一条命令只打印展开的实验计划，不生成提示、不初始化引擎，也不探测设备。
预览会忽略配置中的 `json_output`。在命令行加上 `--json-output /tmp/nano-plan.json` 可单独保存计划。
第二条命令执行计划。首次执行请选择新目录或空目录。

两种到达方式（突发和每秒 1000 个请求）× 两档 token 预算（128 和 256）
× 四种策略 × 两个种子（33 和 34），共 **32 次实验**。
全部成功后会得到 16 行汇总和 24 对策略与基线的比较结果。
模拟时间只用于检查实验逻辑，硬件性能需要另行实测。

## 分别评估两项调度改动

`--ablation scheduling` 在所有组中启用分块预填充。
运行器自动控制两个策略开关，请省略这两个开关及其 `--no-` 形式。

| 策略 | 自适应准入 | 动态预填充预算 |
|---|---|---|
| `static` | 关 | 关 |
| `adaptive` | 开 | 关 |
| `dynamic` | 关 | 开 |
| `both` | 开 | 开 |

每个参数点的第 1 轮使用基础种子，之后每轮将种子加 1，并轮换策略的执行顺序。
默认情况下，长度、输入 token、到达时间和预热使用独立的随机流。
仅改变到达率时，请求的输入内容和长度保持一致。

同一轮内，各策略使用相同的请求。SHA-256 指纹 `workload_fingerprint` 覆盖
按请求顺序排列的输入 token ID、目标长度和到达时间。
引擎请求 ID 可能变化，跨实验对比时请按 `workload_index` 对齐。
两项策略的具体规则见[调度器指南](scheduler.md)。

## 构建参数扫描

两个入口都接受参数列表。[计划生成器](../../benchmarks/sweep.py)先对各维取值去重，
再取笛卡尔积，最后展开重复轮次和策略。
以下示例在一种策略下运行 2 × 2 × 2 × 2 = **16 次实验**。

```bash
python serving_bench.py --simulate --num-requests 16 --warmup-requests 2 \
    --request-rate-list 0 8 --max-num-batched-tokens-list 128 256 \
    --max-num-seqs-list 4 8 --repeat 2 --chunked-prefill \
    --output-dir benchmarks/results/sweep-cpu
```

| 扫描参数 | 限制 |
|---|---|
| `--request-rate-list` | 仅在线入口可用。`0` 和 `inf` 合并为一种突发设置。 |
| `--max-num-batched-tokens-list`、`--max-num-seqs-list` | 每组预算须覆盖并发上限，关闭分块时还须覆盖上下文上限。任一组合无效，整份计划在执行前被拒绝。 |
| `--input-len-list`、`--output-len-list` | 固定长度，也可写成 `--random-input-len-list` 和 `--random-output-len-list`。 |
| `--num-kvcache-blocks-list` | 仅模拟可用，每块容纳 256 个 token。 |
| `--tensor-parallel-size-list`、`--gpu-memory-utilization-list` | GPU 实验从 1–8 中选择支持的 TP 并行度，显存比例取值为 (0, 1]。 |

运行前，命令行工具会检查所有参数组合。配置文件采用平铺的 JSON 或 YAML 对象，
键名可用连字符或下划线。列表写成数组，布尔值直接写 true 或 false。
YAML 的长度配比需要用引号包裹，并需安装 PyYAML 才能读取配置。
命令行参数优先于配置文件，配置文件优先于默认值。
同一维度可以在命令行用单值替换文件中的列表，反之亦然。
同一来源里，每个维度只选一种写法。`--dry-run`、`--resume` 和 `--overwrite` 只能从命令行传入。
`--overwrite` 仅允许替换单个 JSON 输出文件，不能覆盖实验矩阵目录或输入配置。

### 预览 GPU 参数扫描

CPU 示例中包含模拟专用选项。下面用独立命令预览四种张量并行度。
预览不会检查设备是否可用。

```bash
python serving_bench.py --model /path/to/Qwen3-14B --dry-run \
    --tensor-parallel-size-list 1 2 4 8 --enforce-eager \
    --request-rate 10 --num-requests 256 --chunked-prefill \
    --random-input-len 128 --random-output-len 100
```

设置好权重路径、选择模型与硬件支持的 TP 并行度后，才能移除 `--dry-run` 进行实测。
实验串行执行。运行器按模型、TP、显存比例、图模式、上下文上限、批处理硬上限和 KV 容量分组。
真实推理的每个分组使用独立进程，组内切换策略时可复用引擎。
每次测量均从空逻辑缓存和全新的调度器状态开始。

## 解读实验结果

矩阵使用 `--output-dir`，默认在 `benchmarks/results/` 下创建带时间戳的目录。
即使只有一个参数点，指定输出目录也会启用矩阵格式。
如果只想保存一次实验的报告，请使用 `--json-output`。

| 文件 | 内容 |
|---|---|
| `plan.json` | 有效配置、任务 ID、参数点、轮次、种子和策略 |
| `runs/<run_id>.json` | 请求明细、系统指标、可选的步骤跟踪与设备采样，或失败原因 |
| `runs.csv` | 每次已尝试实验的状态、实际资源上限和主要指标 |
| `profiles.csv` | 各长度组的请求数、P95 延迟及按整轮测量时间计算的吞吐贡献 |
| `summary.csv`、`summary.json` | 每个参数点和策略的有效次数、中位数、样本标准差及配对变化率 |

先看 `paired_runs`、`missing_baselines`、`fingerprint_mismatches` 和 `resource_mismatches`。
[比较程序](../../benchmarks/comparison.py)仅配对参数点、轮次、种子、负载指纹和运行条件均相同的成功实验。
每一对先计算 `100 × (策略值 − 静态基线值) / 静态基线值`，再取中位数。
`ttft_p95_ms_delta_pct_median` 为负值表示 P95 首 token 延迟降低，
`output_tokens_per_s_delta_pct_median` 为正值表示输出吞吐提高。
P95 的中位数取自每轮各自的 P95。基线缺失、基线为零或[指标](metrics.md)无定义时，
该项不参与百分比计算。空统计量在 JSON 中为 `null`，在 CSV 中留空。

策略消融的基线是 V1 的 `static` 策略。未指定 `--ablation scheduling` 时，
策略标为 `single`，没有基线配对。矩阵提供 `itl_p95_ms_median`，不计算 ITL 的配对变化率。
独立的[双引擎报告](../../benchmarks/engine_compare/report.py)以 Nano-vLLM 原版为基线，
延迟降幅 `reduction_pct` 为**正值**表示 V1 延迟更低，离线吞吐倍率 `speedup` 为 V1 吞吐量除以原版吞吐量。

即使计划相同，重启后的可用显存也可能变化。请检查 `runs.csv` 中的实际 KV 块数
`kv_blocks_total`、有效上下文上限 `effective_max_model_len` 和环境标识 `environment_id`。
其中任一项不同，该对实验就不参与比较。若同一参数点、同一策略的多轮实验运行条件不一致，
`mixed_resources` 为真，程序保留每轮结果，将该组的汇总指标和配对变化率留空。

模拟环境的标识固定为 `simulation`。真实推理时，标识由主机名、模型路径、PyTorch 版本和
选择设备的环境变量计算哈希得到。它不能核验物理 GPU 身份或文件内容。

## 中断后续跑

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu --resume
```

续跑要求有效计划一致。第 3 版实验计划要求校验实际资源。第 1 版没有同批前缀复用，
第 2 版缺少资源校验。旧版结果以及硬件、代码或权重变化后的实验，请另选新目录运行。
运行器检查已保存的报告摘要和重新生成的负载指纹，
补跑缺失、损坏或失败的任务，再重建汇总表。
请将输入配置与程序生成的文件分开保存。
默认遇错停止。使用 `--continue-on-error` 时，运行器会为剩余任务启动新引擎。
若有任务失败、配对指纹或资源不符，或同组多轮的运行条件不一致，命令行返回非零退出码。
