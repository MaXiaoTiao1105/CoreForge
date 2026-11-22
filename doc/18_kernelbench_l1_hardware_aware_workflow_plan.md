# KernelBench L1 硬件感知 Workflow 计划

日期：2026-11-22
状态：PMU、硬件目标、有限修复、两轮无提升换路和 provider 重试/前缀复用已接入；Opening Book 和独立路线 A/B 仍待后续确认。

## 已对齐的边界

- `global_out` 负责联网、模型/API 调用和 workflow 协调。
- `armv8_sve_codex` 负责候选编译、ABI/正确性检查、正式计时和可选 PMU 诊断。
- Mac 只用于查看、核对和文档维护，不承担正式 KernelBench 测速。
- KernelBench 候选允许针对冻结题目的 shape、stride、dtype 和布局做专门化；不要求写成通用算子库。
- 专门化必须满足该题目的语义、ABI、输入/输出合同和评测边界。只有需要跨 workload 复用时，才要求额外的 fallback。
- 有限轮次内的首要性能目标是严格超过 PyTorch CPU；同时尽可能提高已知硬件资源的有效利用率。
- PMU 是诊断证据，不能替代正确性、计时接纳或 best 保护；事件不可用时记录 `unknown`。
- 只有 candidate/reference 的 timing median 能支持“更快”或 `confirmed_improvement`；PMU cycles 不是墙钟时间，不能单独支撑超过 PyTorch 的表述。
- 跨轮次排序以同轮配对的 `speedup = reference_median / candidate_median` 为主；候选绝对耗时另行记录。两者冲突时标记冲突并需要并排复测，不直接把单一指标写成全局最优。

## 待办清单

状态取值：`TODO`、`IN_PROGRESS`、`DONE`、`BLOCKED`。

### 1. KernelBench 通用 PMU 诊断（DONE）

目标：把旧驱动中已经验证过的 region-controlled perf 诊断接入 KernelBench 通用 driver。

工作项：

- 在 ARM 评测阶段增加可选诊断模式，覆盖 cycles、instructions、L1/L2/cache 事件。
- 候选与 PyTorch reference 使用相同 CPU、线程、region、warmup 和计时上下文。
- 保存原始计数、调度质量、事件可用性、协议版本和 source SHA。
- 将诊断结果以受限结构传给 Supervisor/P1/P2/P3，不把完整 perf 日志塞入模型上下文。
- 缺少权限、事件或 `perf` 时返回 `unknown`，不得改变正确性或接纳结论。

验收：

- L1/10 完成一次无模型调用的 candidate/reference 对照诊断。
- 能区分“计时更快”和“计数器方向支持某个假设”；不把计数变化直接解释为因果证明。
- 独立命令满足项目的 10 秒实验上限，正式评测预算仍由 Harness 管理。

证据：`experiments/perf_decision_feedback_01/`、KernelBench L1 远程运行目录。

当前实现：`kernelbench_driver.cpp` 已增加独立 `profile` 模式，KernelBench
评测路径已保存 candidate/reference 的 PMU 记录和可比性结果；workflow 已把
压缩后的诊断传给 Supervisor/P3/P1/P2/Coder，并按 parent/candidate SHA 绑定。
事件包括 cycles、
instructions、generic cache、L1-dcache-load-misses 和目标机可用的
`l2d_cache_refill`。本地 18 项协议/降级测试通过；ARM 已完成 driver 编译，
L1/12 原尺寸 candidate/reference profile，以及 L1/10 semantic smoke 的正确性
和 profile 验证。KernelBench 完整 evaluate 生命周期和 L1/10 原尺寸 profile 仍需
在明确的远程预算下继续验证。

### 2. 角色硬件目标（DONE）

目标：把硬件利用目标写入每一个相关角色 Prompt。

- P3：依据算术强度、复用轴、L1/L2/LLC 容量、向量宽度、workspace、线程和 NUMA 条件选择路线。
- P1：探索循环顺序、分块、packing、寄存器复用和算法组织。
- P2：探索布局、panel、tile、stride、访存路径和带宽利用。
- Supervisor：使用计时、PMU 和源码证据区分路线错误、路线内参数错误、测量噪声和实现失败。
- Coder：落实已选硬件假设，并保持题目合同、ABI 和数值容差。

验收：每个角色请求都包含“超过 PyTorch CPU + 提高有效硬件利用率”的目标，且上下文只包含该角色所需的硬件切片。

### 3. Opening Book 与搜索控制（TODO）

目标：给 Architector 提供中等约束强度的路线先验，减少盲目探索，同时保留目录外路线自由度。

- 目录记录 workload/硬件条件、路线适用性、entry cost、measured evidence 和证据新鲜度。
- Opening Book 作为 advisory prior，不是有限路线白名单。
- 新路线使用自适应 grace，避免一次入场失败就过早淘汰。
- 不自动盲探 top-2；只有先验弱、证据过期、硬件画像不匹配或当前路线有明确失败证据时才探索 sibling。
- GEMM 条目记录 B-panel 复用、循环顺序、L2 tile 拟合和 packing 成本等结构经验。

验收：先完成离线契约/模拟验证，再做小规模真实 A/B；Opening Book 只在 Architector 起点阶段接入，P3 换路保持独立探索，除非后续实验证明需要改变。

证据：`proposal_A/report.md`、`proposal_A/merged_ablation_report.md`、`outputs/search_study_report.md`、`outputs/combined_study_report.md`。

### 4. L1/10 诊断验证（IN_PROGRESS）

目标：验证当前候选的 B-panel 复用假设和循环顺序是否是主要瓶颈。

- 临时构造当前 `row-block -> column-tile` 与 `column-tile -> row-block` 两个版本。
- 不调用模型、不修改正式候选、不写入正式 `runs/`。
- 在 `armv8_sve_codex` 使用相同原尺寸 Harness、CPU、线程和输入，比较计时及可用 PMU。
- 只有证据支持后，才决定是否修改 workflow 或路线先验。

验收：实验报告说明计时差异、计数器可用性、证据边界和下一步选择；不能把一次短测直接写成正式性能结论。

当前证据：`run_10` 已完成原尺寸四轮 workflow。PMU 证据支持“候选存在明显缓存/访存压力”这一诊断方向，且后续角色据此调整了 tile、packing 和 unroll；尚未完成只改变循环顺序的独立 A/B 因果实验。

### 5. KernelBench 有效性修复与路线状态（DONE）

- 每轮初始 Coder 候选失败时，允许一次 Coder repair，覆盖编译、ABI/符号、正确性、超时和候选运行失败；修复仍失败不再追加第三次调用。
- 正确性接纳与性能改善分开记录：`confirmed_candidate` 只表示候选有效，`performance` 才表示是否刷新 best。
- 连续两轮没有 `confirmed_improvement` 后，下一轮 Supervisor 必须 switch；换路由 P3 选新路线并由 post-route Supervisor 调度 P1/P2。
- 参考端、驱动、资源预算和远程基础设施失败不交给 Coder repair。

证据：`tests/test_kernelbench_workflow.py` 的修复和强制换路回归；ARM 上 KernelBench、PMU、workflow 和 route-state 联合回归通过。

### 6. KernelBench provider 重试与调用记录（DONE）

- 每轮角色调用保存到 `loop/requests_round_NN/attempt_MM/`，包括 request、response、`calls.jsonl` 和 request/response SHA。
- provider 异常或结构化/阶段契约校验失败时，最多使用三次 attempt；已验证的 Supervisor/P3/Planner 前缀在后续 attempt 中标记复用，不重复调用模型。
- Coder 和 Coder repair 不复用响应；每轮候选修复额度仍独立保持一次。
- 这套记录用于审计和成本核对，不改变候选轮数、性能接纳或路线状态。

### 7. KernelBench 尝试历史摘要（DONE）

- 每轮状态保留路线、Planner、focus、具体 changes、Supervisor diagnosis、结果、性能结果、PMU 对比、失败摘要和调用成本。
- 角色收到按旧 GEMM `history_view` 思路生成的 `optimization_history`：最近三轮保留细节，更早轮次按尝试签名分组，同时保留全部已尝试签名用于去重。
- Coder 仍只获得当前父版本全文；历史候选源码不塞入 prompt，失败源码保留在运行目录和 repair 请求中。
- 角色 Prompt 明确要求：除非有新的证据和明确差异，不重复之前的 route/focus/change 组合。

### 8. 文档与交付治理（TODO）

- 每个阶段记录状态、命令、输入、预期判据、结果和证据路径。
- 代码修改进入独立 `codex/<功能名>` 分支；实验代码放 `experiments/local/<实验名>/`，不提交临时产物。
- Desktop、开发 worktree 和远程分支在功能验收后核对同一提交。
- 付费模型运行、正式 KernelBench run 和 main 合并分别等待对应确认。

## 当前未完成项

- KernelBench 通用 driver 已接入 PMU 诊断，事件不可用时降级为 `unknown`。
- 角色 Prompt 已写入新的硬件目标，并通过 KernelBench workflow mock/远程测试。
- KernelBench workflow 已接入每轮一次候选修复和两轮无提升强制换路。
- Opening Book/grace 尚未接入生产 workflow。
- L1/10 循环顺序的独立 ARM 对照实验尚未执行；`run_10` 是闭环验证，不是单变量因果实验。
