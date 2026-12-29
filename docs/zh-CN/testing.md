# CPU 回归测试与差分验证

[English](../en/testing.md) · **简体中文** · [项目首页](../../README.zh-CN.md)

修改调度器或 KV 缓存前，先确认哪些行为应当保持不变。这里的基准是本项目的
[`357860a`](https://github.com/slwang-ustc/nano-vllm-v1/commit/357860a688f1a9ed4b36881b5fc86144be703468)。
[兼容性测试](../../tests/test_original_scheduler.py)固定了十个原版调度案例。
[差分工具](../../tests/differential/)用相同的请求和合成采样结果逐步对比两个版本。

## 在本地运行

以下命令适用于 Linux 上的独立 Python 3.10–3.12 环境。在仓库根目录执行。
无需 GPU、模型权重、FlashAttention、Triton 或 Transformers。

```bash
python -m pip install -r tests/requirements-cpu.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
python -m unittest discover -s tests -v
python -m tests.differential
```

若已有可用的 PyTorch，可以沿用原环境。缺少 PyTorch 时，单元测试会跳过依赖它的项目，
差分工具中的 `runner` 需要 PyTorch。可单独运行 `python -m tests.differential --suite static`。
普通单元测试不依赖 Git 历史。差分工具从本地 Git 对象读取固定版本的源码，
不切换分支、不修改工作区。浅克隆缺少基准提交时，先执行 `git fetch --unshallow`。
测试依赖断言，请勿使用 `python -O`。

## 在 CPU 上检查用例和报告

[硬件测试工具](../../tests/gpu/__main__.py)可以在 CPU 上列出阶段并回放调度。
下列命令无需模型权重。最后一条用合成数据验证[双引擎对比工具](engine-comparison.md)。

```bash
python -B -m tests.gpu plan
python -B -m tests.gpu check --group prefix
python -B -m tests.gpu check --group prefix --isolated
python -B -m unittest tests.test_engine_compare tests.test_compare_worker tests.test_compare_report tests.test_compare_s3_report
```

`--isolated` 将请求逐条拆开，使用完整 token 预算回放。上述检查覆盖调度、token 计数和报告生成。
目标模型的 logits 对照和 GPU 延迟测量需另行实测。

## 快速与完整测试

[GitHub Actions](../../.github/workflows/cpu-tests.yml) 在 Python 3.10 和 3.12 上分别运行单元测试。
每次推送和提交 PR 时附加快速差分。每周一北京时间 03:17 或手动触发时附加完整差分。
手动执行可在 GitHub 的 **Actions → CPU tests → Run workflow** 中选择分支。

| 测试组 | 快速 | 完整 | 检查内容 |
|---|---:|---:|---|
| `static` | 130 | 10,000 | 同时到达的请求、共享前缀、预填充预算和 KV 压力 |
| `staggered` | 65 | 20,000 | 分时到达、解码补满前缀、非分块准入 |
| `replay` | 65 | 1,875 | 抢占后的重算时机及块边界 |
| `state` | 64 | 12,000 | 四种策略下的 KV 读取历史、写入冲突、引用计数、释放及预算 |
| `runner` | 12 | 800 | 相同调度结果经序列化往返后，输入、位置、槽位、块表与采样行是否一致 |

前三组还逐步比较请求顺序、命中长度、计算量、物理块表、采样行和抢占对象。
`state` 独立核对当前实现的状态。每个种子运行两次，先沿用原有输出上限，
再允许 `max_tokens` 超过 KV 容量或上下文限制，核对结束原因、token 数和块释放情况。
`runner` 使用固定随机流和 CPU 张量，复现时从头回放。
[两层 Qwen3 测试](../../tests/test_qwen3_cpu.py)另用合成权重和 CPU 注意力实现，
将分页执行的 logits 与逐条完整重算进行对照。真实内核和硬件性能仍需按[硬件验证清单](architecture.md)检查。

历史参数可能不满足[当前预算约束](scheduler.md#配置与入队检查)。工具先验证原配置
确实因对应约束被拒，再保留请求、到达顺序和随机抽样顺序进行回放。
前三组对受影响的用例统一设置两端的上下文上限和每步预算，取原预算、并发上限和最长
输入加输出长度三者的最大值。`state` 在非分块时补足上下文预算，`state` 和 `runner`
将并发上限限制在预算内。顶层的 `rejected_config` 单独统计这些检查，
`state` 按两轮分别计数。每个用例仍有一份回放结果。

## 定位差异

```bash
python -m tests.differential --full
python -m tests.differential --suite static --seed 552
python -m tests.differential --suite static --seed 7944
python -m tests.differential --suite staggered --seed 75
python -m tests.differential --suite state --seed 3
python -m tests.differential --suite runner --full
```

遇到非预期差异时，工具以非零状态退出。可按错误信息中的测试组和种子复现。
前三组中，`exact` 表示轨迹完全相同，`exact_with_unsampled_steps` 表示其中含有不采样的分块步骤。
若 `357860a` 触发已知断言，新版完整生成时记为 `recovered`，完成时至少有一条请求因
[KV 容量而截断](scheduler.md#单条请求的-kv-容量)则记为 `truncated_capacity`。
提示词本身超过 KV 总容量而被拒绝记为 `rejected_capacity`。
若新版触发断言，或原本能完整生成的请求被截断或无法完成，测试失败。

`static` 种子 552 只有一个 256 token 的块，提示词长度为 256，要求输出 8 个 token。
引擎返回 1 个 token，`finish_reason` 为 `kv_capacity`，差分结果为 `truncated_capacity`。

快速测试固定包含种子 7944。原版用一个只写入 1 个 token 的块覆盖了完整前缀的索引。
修复后，第 4 步第一条请求可复用 768 个 token，只需计算 2 个。工具只修正原版轨迹中的
这一行，其他字段仍逐一核对。若修改了预期行为，应先解释差异并补充最小回归用例。

快速测试还用 `static` 421、`staggered` 75 和 `replay` 114 覆盖[旧副本回退](kv-cache.md#同一前缀有多个副本时如何选择)。
除 `static` 7944 外，对于原版能完成的轨迹，工具再次回放 `357860a`，只改变回收逻辑。
当索引指向的副本被覆写时，[测试索引](../../tests/differential/reference.py)按登记顺序从新到旧扫描
物理块，查找仍然有效的完整副本。若这使轨迹发生变化，结果记为 `restored_copy`。
新版每一步都须与第二次回放一致，包括物理块号、采样行和抢占对象。
例如 `staggered` 75 在 tick 10 时，请求 5 命中 512 个 token，只需计算 2 个。
