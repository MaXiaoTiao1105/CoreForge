# CoreForge V1

CoreForge 是面向 ARM CPU 的算子优化框架。给定算子、输入尺寸与数值容差，模型生成手写 C11 或 C++17 内核。CPU Harness 负责验证正确性、与 PyTorch CPU 配对计时，并保存历史最优候选。V1 支持按冻结清单运行 KernelBench L1 的 100 道原尺寸任务，也保留自定义算子的单题入口。

## 工作流

![CoreForge V1 工作流](doc/workflow/coreforge_overview.png)

[查看原始 PDF](doc/workflow/coreforge_overview.pdf)

1. **构造起点。** Architector 根据题目契约和目标 CPU 画像生成候选。Opening Book 为相关题型提供路线参考，Architector 据此判断是否适用。起点通过编译、ABI、正确性和计时检查后被冻结。
2. **决定搜索方向。** Supervisor 根据已有评测和尝试记录选择继续或换路。换路时 P3 独立提出算法路线，经 Harness 绑定后交回 Supervisor。
3. **生成本轮候选。** Supervisor 选择 P1 或 P2 分别负责计算或访存优化。Planner 给出一个具体计划，Coder 根据计划实现一份候选。
4. **测量与接纳。** Harness 在 ARM 上运行候选和对应的 PyTorch CPU 参考。有效候选的配对计时决定是否更新历史最优，结构化诊断供下一轮使用。用完显式轮数预算后，输出本次运行的历史最优。

## 实现思路

- **评测条件由代码控制。** KernelBench 题目契约固定原尺寸、dtype、输入和状态语义，以及数值容差。候选和参考使用同一原生驱动、线程配置和 CPU 绑定，并在测试过程中重置状态。
- **各角色读取所需信息。** 每次请求按角色重新组装任务契约、硬件切片和相关记录。Coder 获得出发版本的完整源码，其他角色使用摘要及相关源码片段。
- **搜索预算和失败可追踪。** 起点、接纳状态和迭代记录分别保存。失败或退卡占用一轮，无效候选不进入最优记录。性能计数器作为辅助诊断，计数器不可用时记为 `unknown`。

角色定义、提示词与评测边界见[架构说明](doc/01_architecture_and_prompts.md)。

## 实测结果

加速比按同轮配对计时计算，即 PyTorch CPU 耗时中位数除以候选耗时中位数。大于 `1×` 表示候选比对应的 PyTorch CPU 参考更快。

### 历史 KernelBench L1 全量结果

历史结果覆盖 100 道题，每题使用已完成的四轮运行。起点加速比的几何平均为 **1.521×**，四轮最佳结果为 **2.302×**，其中 **82/100** 题超过配对的 PyTorch CPU 参考。

![KernelBench L1 优化过程](experiments/kernelbench_l1/optimization_progress/gemm_speedup_01.png)

[100 题汇总与图表](experiments/kernelbench_l1/full_l1/README.md) · [逐题来源记录](experiments/kernelbench_l1/figure_data/full_l1_source_records.json)

### 目录整理后的 ARM 复测

复测使用代码提交 `f1b6dff`、Architector 和 Opening Book，在 ARM CPU 80 上以单线程运行，每题预算 4 轮，配对计时取 3 组中位数。下表为 2026-12-04 的阶段性记录，历史对照取全量汇总中同题的四轮最佳。

| 题目 | 历史最佳 | 本次四轮最佳 | 相对变化 |
| --- | ---: | ---: | ---: |
| L1/06 | 0.905× | 0.914× | +1.03% |
| L1/11 | 1.021× | 0.699× | −31.58% |
| L1/12 | 1.052× | 1.028× | −2.30% |
| L1/17 | 0.650× | 0.744× | +14.49% |
| L1/23 | 1.954× | 2.857× | +46.17% |
| L1/35 | 1.694× | 1.621× | −4.36% |
| L1/40 | 1.613× | 2.245× | +39.15% |
| L1/47 | 3.471× | 3.119× | −10.13% |
| L1/70 | 0.921× | 第 4 轮进行中 |  |
| L1/82 | 4.525× | 待运行 |  |

已完成的 8 题均跑满 4 轮，四轮最佳加速比的几何平均由历史的 **1.360×** 变为本次的 **1.412×**。模型生成的路线与配对参考耗时也随运行变化，这组结果用于验证整理后的端到端流程。

## 复现

协调端发起模型请求，并通过 SSH 连接 ARM 评测端。两个环境使用同一份源码和目标 ARM 实测画像。安装 [Python 依赖](requirements.txt)，并准备目标环境的 NumPy、CPU 版 PyTorch 和 C/C++ 工具链。使用 `CORE_FORGE_OPENAI_API_KEY` 等环境变量配置模型接口。

在源码目录查看单题契约，无需发起模型请求。

```sh
python3 bench/run_task.py --kernelbench-problem 6 --stage inspect
```

在协调端运行一题。将画像路径换为本次使用的实际文件，并填写目标 CPU 和预算。

```sh
python3 bench/run_task.py --kernelbench-problem 6 --stage workflow \
  --remote-harness --opening-book --hw-profile /path/to/arm-hw-profile.json \
  --round-budget 4 --cores 80 --memory-limit-mib 262144 \
  --evaluation-seconds 14400 --timeout 1800 --samples 3
```

运行 L1 批次。下例复现本次抽样题单，省略 `--problems` 时按冻结清单运行全量。

```sh
python3 bench/controller.py \
  --batch-dir ../experiments/local/l1_check_01 \
  --hw-profile /path/to/arm-hw-profile.json \
  --round-budget 4 --cores 80 --memory-limit-mib 262144 \
  --evaluation-seconds 14400 --timeout 1800 --samples 3 \
  --problems 6 11 12 17 23 35 40 47 70 82
```

批次的 `status.json` 记录完成状态。使用相同配置恢复批次时，控制器跳过已完成题，未完成题使用新的 run 编号。运行目录保存起点、接纳结果和优化轨迹。批量入口的 100 题派发与恢复测试使用模拟模型和 ARM 响应。[批量回归](tests/test_kernelbench_controller.py)

## 代码位置

| 路径 | 职责 |
| --- | --- |
| `bench/run_task.py`、`bench/controller.py` | 单题和批量入口 |
| `bench/kernelbench/`、`bench/workflow/` | L1 搜索、远程评测客户端、共享模型接口和自定义任务流程 |
| `bench/kernelshift/`、`bench/run_kernelshift.py` | KernelShift 单题官方评测桥接 |
| `bench/harness/`、`bench/remote_harness_worker.py` | 编译、正确性、测量、接纳与 ARM 远程执行 |
| `tasks/`、`doc/kernelbench_l1_inventory.json` | 冻结题目和任务清单 |
| `experiments/kernelbench_l1/` | 历史结果、图表及校验来源 |

`main` 保存 V1 基线。后续迭代从 `codex/coreforge-overview-cleanup` 开始。[开发约定](AGENTS.md)
