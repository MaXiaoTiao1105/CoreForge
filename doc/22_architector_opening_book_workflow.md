# Architector 起点与 Opening Book 工作流

依据本次文档分支继承的 `ce13efd` 代码核对，日期 2026-11-24。图示为当前 KernelBench L1 `workflow` 的实现；历史批次的实际版本差异见 [逐题结果](21_l1_latest_four_round_results.md)。

![CoreForge 工作流](assets/coreforge_workflow.png)

可编辑文件见 [coreforge_workflow.drawio](assets/coreforge_workflow.drawio)。这张图沿用旧版的蓝色角色模块、黄色 Supervisor、灰色箭头和纵向迭代结构。 [旧版流程图](assets/coreforge_workflow_original.png)

## 起点流程如何变化

原图的准备阶段预设已有正确起点，随后由 P3 首次选路。当前 L1 流程把“生成起点”显式交给 **Architector**：Harness 准备任务与目标环境 → Architector 自主描述路线并写出候选 → Harness 验收并冻结 → Supervisor 开始有轮数预算的搜索。Architector 的路线就是初始绑定路线，进入第 1 轮无需再调用 P3；后续只有 Supervisor 决定换路时才调用独立 P3，再由 Supervisor 安排 P1/P2。

| 模块 | 输入 | 输出与处理 |
|---|---|---|
| Harness 准备 | 原题语义、完整 workload、dtype/stride/状态、容差；线程、CPU affinity、种子、轮数与资源预算 | 冻结任务契约、目标 ARM 硬件切片、typed ABI/编译配置、PyTorch CPU 参考证据 |
| Architector | 上述任务、硬件、ABI/工具链、候选限制、参考与预算；开启时还接收 Opening Book prior；无父版本源码 | 一份 C11/C++17 完整源码；开放路线 `family/route_id/reason/applicability`；workspace 字节数与说明；或 `blocked` 原因 |
| Harness 起点验收 | Architector 候选与路线 | 编译、符号/ABI、资源、原尺寸正确性和配对计时；通过后保存源码/task SHA、路线与结果，再交给 Supervisor |
| Supervisor | 冻结起点、现有路线、已测结果、版本与压缩尝试历史、预算、诊断 | 选择 start/best 父版本；继续或换路；继续时选择 P1/P2 和优化重点；换路时先调用 P3，再调度 Planner |
| P3 | 任务、目标硬件、已有路线及尝试摘要、换路原因 | 一条新的开放路线及理由/适用性；Harness 校验后绑定 |
| P1 / P2 | 固定路线、任务、角色硬件、父源码片段及绑定 perf、优化重点、尝试摘要与轮数 | 一个具体计划（若有参数则为固定值），或退卡；P1 偏计算，P2 偏访存 |
| Coder | 本轮计划、完整父源码、固定路线、ABI/工具链和实现门禁；修复时加失败源码与诊断 | 一份候选源码，或受阻；候选必须手写，保留任务语义和数值容差 |
| Harness 迭代评测 | 候选或退卡、固定评测协议、当前 run 状态 | 预检、正确性、配对计时、有限修复与诊断；更新结果、历史最优和无提升计数；剩余预算回到 Supervisor，否则输出最优代码与成绩 |

起点最多两次 Architector 尝试（初次加一次有限修复），起点阶段不消耗后续四轮预算。候选侧可修复失败会返回失败阶段、源码和诊断；reference、资源或基础设施阻断按类型记录。允许起点慢于 PyTorch，只要通过正确性、资源和计时证据要求即可冻结。后续每轮失败或退卡也消耗一轮；连续两轮无确认提升，下一轮必须换路。图中 Coder 修复按统一 Harness 的有界规则概括；不把起点修复与迭代修复计成同一阶段。

## Opening Book 放在哪里，做了什么

Opening Book 是**供起点构造参考的路线经验目录**，当前入口是 `--opening-book`。它位于 Harness 组装 Architector 请求的旁路：根据冻结任务语义推断一个 family，取出该 family 的全部条目，结合目标硬件、证据和日期计算建议权重，再把 `advisory_route_prior` 加入 Architector 请求。

例如 GEMM 会提供“不打包的 blocked ikj”“packed panel”“split-K partial”三种路线经验，附带适用条件、数据复用方式、打包成本、临时空间、tile/panel 索引和尾部处理等检查义务。模型据此选择起点组织方式，也可以提出目录外方案；每份候选仍须经过真实 Harness 验证。

实际处理顺序是：

1. 读取 `bench/opening_book.json`，检查 schema、字段和 ID。
2. `family_for()` 按原题模块和语义识别 family；100 道 L1 的映射由离线测试覆盖，同一 family 的路线不等于在每题都实测过。
3. `prior_for()` 返回同 family 的路线、workload 特征、目标硬件、结构经验、适用/避用条件、entry cost 和 evidence。
4. 按证据类型、目标硬件匹配、复测次数、新鲜度和 confidence 计算 `advisory_weight` 并排序；附加 `verification_obligations` 与探索提示。
5. Architector 在首次生成及有限修复时检查相关义务；Harness 最终决定正确性、资源、计时及接纳。

当前代码已隔离下游上下文，Supervisor/P3/P1/P2/Coder 不直接接收原始 Opening Book prior；选出的起点代码和路线会自然影响后续搜索。L1/02、03、06、07 的旧运行曾发生嵌套上下文泄漏，因此图表达当前实现，历史成绩保留该差异说明。

## 目录里具体有什么

当前 `schema_version=2`，共 **10 个 family、28 条路线**；其中 `real_arm` 来源标签 8 条、`engineering_prior` 20 条。支持第三类 `synthetic_landscape` 的降权逻辑，但当前目录没有这一类条目。

| family | 条目数 | 路线 ID |
|---|---:|---|
| GEMM | 3 | `blocked_ikj`、`packed_panel`、`split_k_partial` |
| 逐元素 / 激活 | 4 | `activation_fused_chain`、`activation_fused_vector`、`activation_polynomial_vector`、`fused_row_stream` |
| Normalization | 3 | `norm_fused_two_pass`、`norm_single_pass_fused`、`norm_transposed_layout` |
| Softmax | 2 | `softmax_cross_rows`、`softmax_rows` |
| Pooling | 2 | `pool_direct_window`、`pool_running_window` |
| Reduction | 2 | `reduce_contiguous_stream`、`reduce_strided_blocked` |
| SDPA Attention | 4 | `sdpa_gqa_compact`、`sdpa_online`、`sdpa_split_kv`、`sdpa_standard` |
| Scan | 2 | `scan_blocked_two_level`、`scan_serial_per_row` |
| Loss | 2 | `loss_ce_fused_logsumexp`、`loss_fused_single_pass` |
| Conv2D | 4 | `conv2d_direct`、`conv2d_im2col`、`conv2d_transpose_direct`、`conv2d_winograd` |

| 每条经验的字段 | 存储内容 |
|---|---|
| 标识 | `entry_id`、`family`、`route_id` |
| workload | 算子/布局/尺寸特征、适用场景与可能获益条件 |
| hardware | 目标环境、线程、ISA（如 NEON/SVE） |
| structure | 算法摘要、循环次序、向量化、数据复用、workspace、packing 等结构经验 |
| applicability | 适用条件、避免使用的条件 |
| entry_cost | 实现成本等级、probe/grace 轮数建议及说明 |
| evidence | 来源类型/路径、配对加速比、绝对候选耗时、PMU 摘要、复测次数、观测日期、有效期和 confidence |
| 请求时派生字段 | 建议权重及其各项因子、验证义务、探索提示 |

当前 28 条路线的 `paired_speedup` 与 `absolute_candidate_ns` 均为 `null`，复测次数均为 0。`real_arm` 标签来自既有 ARM 路线汇总，缺少逐条绑定的配对证据；这是一份结构经验目录，当前数值字段尚不能支持逐条性能排名。

权重计算主要是证据类型系数 × 硬件匹配系数 × 复测系数 × 新鲜度系数 × confidence。它为模型提供参考优先级，不是性能预测值，也不是 Harness 的选路或接纳阈值。当前还未接入自动更新目录、自动 top-2 探测或基于 `grace_rounds` 的 SCRS 搜索控制；这些字段目前只提供建议，实际两轮无提升换路逻辑保持原样。运行成绩也不会自动回写这份 JSON。

## 如何理解它的作用

它把已有结构经验提前给起点角色，帮助模型想到合适的数据组织和已知易错点，例如 packing 的基址映射、尾块、归约精度、online attention 的 max-rescale。实际是否改善起点或最终性能，要由同协议对照实验判断；本次九题是 Opening Book 单组结果，能展示该工作流跑出了什么，不能单独归因其性能收益。

## 实现依据与本次验证

- `bench/opening_book.json`：目录实体与字段。
- `bench/opening_book.py`：family 识别、权重、验证义务和 prior 组装。
- `bench/kernelbench_architector.py`：请求注入、起点输出 schema、有限修复与冻结交接。
- `bench/kernelbench_workflow.py`：隔离元数据、Supervisor/P3/Planner/Coder 调用、结果与最优状态。
- 本次为文档与图表整理：核对 45 条 ARM 原始成绩、JSON 与图结构，并做渲染检查；未启动新模型调用或性能实验。
