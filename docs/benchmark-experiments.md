# Benchmark 实验设计

## 1. 目标与现状核查

在同一份请求上对比调度策略，并自动扫描负载和引擎参数。保留 `python serving_bench.py`、`python bench.py`、已有 CPU 模拟和单次 JSON 的主要字段。以进程内引擎为测量对象，时间窗口不包含网络，模拟时间只验证实验逻辑。保留原有八卡测试脚本和诊断记录。开发和验证仅使用 CPU，实际 CUDA、NCCL 和设备监控需用户另行许可。

### 两层 warmup

| 阶段 | 调用路径 | 目标与影响 |
|---|---|---|
| 引擎初始化 | ModelRunner 初始化 → warmup_model → allocate_kv_cache → 可选图捕获 | 用合成输入执行前向、LM Head 和采样，测量峰值后才决定 KV 容量。此时没有调度器，无法替代带 KV 的请求预热。不能通过关闭请求预热跳过显存评估 |
| 请求预热 | Benchmark → add_request → step → 完成并取走记录 | 覆盖调度、分块、KV 写入、decode 和采样等路径。会消耗随机数、改变调度器状态并留下可复用前缀。相同的 513 token 请求在单纯 reset_metrics 后仍可能复用 512 token |
| 正式测量 | 重建空闲调度器 → 重置采样种子 → 启动测量时钟 → 投递 → 排空 | 每次从空逻辑缓存开始，保留已分配的显存、模型和编译结果。不要把引擎初始化或预热计入正式统计 |

引擎预热与请求预热有部分算子重叠，用途不同。保留引擎生命周期中的显存评估。在线请求预热沿用默认 50，`--warmup-requests 0` 只跳过请求预热。预热独立生成，避免与正式输入共享随机流。重复使用引擎前先检查空闲，再以相同 KV 块容量和本轮的三个调度开关重建调度器。预热结束后清空逻辑缓存、策略历史和指标，重新设置 rank 0 的随机种子。已分配的 GPU 字节无需清零，旧块没有有效映射。保留对外 `reset_metrics()` 默认保留缓存的原语义。单独报告预热请求数和预热时间。CPU 模拟没有模型预热。

## 2. 代码结构与职责

| 模块 | 职责 |
|---|---|
| serving_bench.py | 保留命令行入口和既有 Python 调用的兼容导出 |
| bench.py | 保留离线 generate 测试，与在线入口共享计时、指标和导出模块 |
| benchmarks/cli.py | 命令行、JSON 实验配置、默认值与参数校验 |
| benchmarks/workload.py | 长度组合、公共前缀、请求 token、到达时间、确定性工作负载指纹 |
| benchmarks/runner.py | 真实或模拟引擎生命周期、预热隔离、逐请求提交与核验、逐步跟踪 |
| benchmarks/metrics.py、gpu_monitor.py | 单轮指标、分组统计、报告导出、按需采样设备 |
| benchmarks/sweep.py | 展开笛卡尔积、重复与消融、执行隔离、断点续跑 |
| benchmarks/comparison.py | 配对基线、跨轮聚合、CSV 和 JSON 汇总 |
| benchmarks/configs/ | 可复现的 CPU 示例配置 |

依赖方向为入口 → 计划/执行 → 负载与统计 → 引擎公开接口。引擎不依赖 benchmarks。单次运行只保留一份完整请求明细，扫描汇总只读取精简指标，不累计所有轮次的 ITL 和步骤列表。

## 3. 混合长度与公平回放

1. 默认继续使用固定 `--random-input-len` 与 `--random-output-len`。可分别选均匀分布 `--input-len-distribution uniform --min-input-len 64 --max-input-len 512` 以及对应的 output 参数。区间含两端。
2. 也可传 `--length-mix 128:32:60 513:128:30 2048:64:10`。每项依次给输入长度、目标输出长度、正权重。按权重分配请求数，向下取整后按余数从大到小补齐，余数相同按声明顺序，然后固定种子洗牌。小样本保留实际数量，避免独立抽样改变实验配比。该模式不与独立长度选项混用。
3. 每条请求都有稳定的 workload_index、输入 token、目标输出长度、profile 和相对到达时间。长度、token、到达间隔、预热各用独立随机流。每个重复轮次使用基础 seed 加从零开始的轮次偏移。速率为 0 或 inf 表示突发，正值采用泊松到达。改变速率时保持 token 与长度一致。每轮固化请求内容、长度、时间的摘要以核验配对。
4. 为每个请求使用自己的 SamplingParams，保持 ignore_eos=True。按引擎返回的 request_id 找回工作负载索引，逐条校验实际输出长度。即使完成顺序发生变化，也能分组对比。单输出 TPOT 保持 null。报告包含各 profile 数量及延迟分位数，整体指标由原始记录计算。
5. 所有组合在实例化模型之前校验。校验最短输入与共享前缀、最长输入与未分块预算、每种合法长度对与上下文上限、模拟单请求 KV 上限。独立均匀分布按可能的最大和检查，配对模式按每一对检查，不能把不同请求的最大值相加。

## 4. 实验展开、执行与恢复

`--ablation scheduling` 固定启用 Chunked Prefill，只切换下列两个因素。单独手动设置这两个开关时不同时使用自动消融。

| 策略 | adaptive_batching | dynamic_chunked_prefill |
|---|---|---|
| static | 关 | 关 |
| adaptive | 开 | 关 |
| dynamic | 关 | 开 |
| both | 开 | 开 |

支持速率、每步 token 预算、最大并发序列、固定输入/输出长度、TP、模拟 KV 块数和真实引擎显存利用率的列表。列表之间取笛卡尔积，之后展开重复轮次和策略。数值归一后去重，实验总数为各维长度之积乘以 repeat 和策略数。CLI 显式参数优先于 JSON 配置，配置优先于默认值。单一参数与同维列表含义须明确，禁止静默覆盖冲突。保持同一轮、同一配置的四组输入和到达时间一致。各轮轮换策略顺序以降低固定执行顺序偏差。

- `--dry-run` 只展示计划和总次数，禁止初始化引擎、访问 GPU 或加载模型。每个任务有独立 ID、参数、轮次、有效 seed 和策略名。
- 单次仍输出原有报告。矩阵使用 `--output-dir` 保存计划、各次原始 JSON、状态和比较表。默认创建新目录，不覆盖现有实验。保存结果使用同目录临时文件加原子替换。
- 每次只运行一个引擎。相同模型、TP、显存、图模式、上下文和调度硬上限可共用引擎，软策略在空闲边界切换。实际 GPU 扫描按硬配置分组，分组用独立进程，避免前一组持有显存、端口或分布式状态。模拟路径不启动 GPU 子进程。
- `--resume` 校验计划、有效参数与完整结果，只跳过匹配且成功的任务。失败记录保存原因。默认遇错停止，`--continue-on-error` 允许释放异常引擎后继续，不把失败当成零性能或补造对照组。
- 每轮按配置、重复编号、请求指纹配对静态组。变化百分比为 (实验值 - 基线值) / 基线值 × 100，吞吐上升为正，延迟下降为负。基线缺失、为零或指标无定义时写 null。跨轮按指标给出中位数和离散程度，标注有效轮次数与配对数。P95 汇总表示各轮 P95 的中位数。JSON 不写 NaN，CSV 缺失值为空。

## 5. 验收

CPU 用例覆盖旧 CLI 与单次报告、固定/均匀/加权长度、完成乱序、公共前缀、独立随机流、预热前后缓存与策略、混合单 token 输出、合法与非法组合、计划计数、四组配对、空基线、重复统计、失败隔离和恢复。通过 CPU CLI 完整执行一个小矩阵，核对所有轮次的输入输出、指纹和 CSV。模拟和 dry-run 测试禁止 GPU 探测。

GPU 待验收项目包括显存评估和图捕获、不同请求预热数量对首次编译的影响、分组复用时真实缓存一致性、TP=1/2/8 进程退出与端口释放、设备采样和多轮真实吞吐。获用户明确同意后再运行。

## 6. 命令与结果解读

下面的命令都在仓库根目录执行。推荐在 `my_vllm` 环境中运行。模拟需要 Python 3.10–3.12、NumPy 和 xxhash。YAML 需要 PyYAML，JSON 只需标准库。四组消融和扫描均可在 `bench.py` 的离线 `generate()` 或 `serving_bench.py` 的在线到达回放上运行。离线入口一次提交完整批次，因此不接受到达速率和逐步跟踪选项。

### 先查看计划，再运行小型模拟

示例配置 `benchmarks/configs/mixed-scheduling.json` 固定使用 CPU。每轮 40 个请求，包含 24 条 32→8、12 条 257→16 和 4 条 513→32。预热 3 条，正式计数不含预热。0 和 1000 两档请求速率、128 和 256 两档预算、四种策略、两个种子共 32 次实验。两个种子分别是 33 和 34。

```bash
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json --dry-run
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu
python serving_bench.py --config benchmarks/configs/mixed-scheduling.json \
    --output-dir benchmarks/results/mixed-cpu --resume
```

`--dry-run` 不构建模型或请求，可加 `--json-output /tmp/nano-plan.json` 单独保存展开的计划。单个场景用 `--json-output` 写报告，组合实验用 `--output-dir`。省略组合实验目录时默认在 `benchmarks/results/` 下创建新时间戳目录。默认拒绝覆盖非空目录。

### 直接指定混合比例

```bash
python serving_bench.py --simulate --num-requests 100 --request-rate 0 \
    --length-mix 128:32:60 513:128:30 2048:64:10 \
    --max-num-batched-tokens 256 --ablation scheduling --repeat 2
```

权重不必相加为 100，接受正小数。输入长度与输出长度是配对的，不能叠加固定长度列表、均匀分布或固定长度参数。公共前缀长度不得超过最短输入。若单独指定输入或输出分布，在线入口另一侧默认为 128，离线入口另一侧默认在 100–1024 间均匀采样。固定长度与混合配比按长度对分组，均匀采样合并到 `uniform` 组，每条请求仍保留实际长度。

```bash
python serving_bench.py --simulate --num-requests 32 --warmup-requests 0 \
    --input-len-distribution uniform --min-input-len 64 --max-input-len 1024 \
    --output-len-distribution uniform --min-output-len 1 --max-output-len 32 \
    --chunked-prefill --max-num-batched-tokens 128 --record-steps \
    --json-output /tmp/nano-uniform.json
```

### 扫描维度

| 参数 | 适用范围 |
|---|---|
| `--request-rate-list 0 8 16` | 在线。0 与 inf 都表示突发，会去重 |
| `--max-num-batched-tokens-list 128 256`、`--max-num-seqs-list 8 16` | 每步 token 与并发硬上限 |
| `--input-len-list 128 512`、`--output-len-list 1 100` | 固定长度，支持带 random- 的别名。多维列表取笛卡尔积 |
| `--num-kvcache-blocks-list 8 64` | 仅 CPU 模拟，单块 256 token |
| `--tensor-parallel-size-list 1 2 4 8`、`--gpu-memory-utilization-list 0.6 0.9` | 实际推理的硬配置。未获 GPU 许可前仅用于 `--dry-run` |

JSON 或 YAML 配置是平铺的 CLI 参数对象，可用下划线或连字符命名。列表写数组，布尔选项写 true/false，YAML 的长度配比请用引号包裹。命令行可以用同一维的标量替换文件中的列表，反之亦然。同一来源不能同时指定同维标量与列表。使用自动消融时不手动指定两个策略的正负开关，也不能强制禁用分块。实际执行会对硬配置分组以复用引擎，任务 ID、顺序配对与结果表按计划编号组织。

### 文件与恢复

| 文件 | 用途 |
|---|---|
| `plan.json` | 每次实验的有效参数、调度策略、轮次、种子和唯一编号 |
| `runs/<run_id>.json` | 单轮完成报告或失败原因。完整结果包含 workload_fingerprint、warmup、profiles、requests、system、summary 及可选采样或跟踪 |
| `runs.csv` | 一行一次实验，带状态、错误及主要指标 |
| `profiles.csv` | 每次成功实验按长度组合拆分的请求数、吞吐贡献和 P95 延迟。各组吞吐的分母都是该轮完整测量时间 |
| `summary.csv`、`summary.json` | 每个参数点和策略的有效次数、配对数、中位数、样本标准差、相对静态基线的百分比变化 |

`--resume` 使用同一个输出目录和相同的有效计划。它检查报告内容摘要和重建的工作负载指纹。未完成、失败、损坏或缺失的任务重新执行。若改变实验参数，应换新目录。摘要用于检查结果文件完整性，不覆盖模型文件或引擎源码变化，切换权重或修改代码后也应使用新目录。中途手动终止时已完成的 JSON 可以复用，续跑结束时重新生成 CSV。失败后默认停止，加 `--continue-on-error` 可从新引擎继续，存在失败或配对指纹不符时进程返回非零退出码。

`output_tokens_per_s_delta_pct_median` 是逐轮相对基线的输出吞吐变化率中位数，`ttft_p95_ms_delta_pct_median` 是逐轮 P95 TTFT 变化率中位数。后者为负表示首 token 延迟降低。先看 `paired_runs`、`missing_baselines` 和 `fingerprint_mismatches`，再比较百分比。CPU 模拟的计算时间是人为设定的，不能从表中判断真实提速。
