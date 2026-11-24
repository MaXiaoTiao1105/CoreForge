# KernelBench L1 硬件感知 Workflow 计划

日期：2026-11-22
状态：PMU、硬件目标、有限修复、两轮无提升换路、provider 重试/前缀复用和 Opening Book 离线 taxonomy/Architector 注入已接入 feature branch；真实 ARM A/B 仍待确认；SCRS 未接入。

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
`l2d_cache_refill`。本地协议/降级测试和 ARM workflow 联合回归通过；L1/10
原尺寸八轮 evaluate、candidate/reference profile 和角色反馈闭环已在 `run_11`
完成。后续仍需用独立单变量实验验证具体循环路线的因果收益。

### 2. 角色硬件目标（DONE）

目标：把硬件利用目标写入每一个相关角色 Prompt。

- P3：依据算术强度、复用轴、L1/L2/LLC 容量、向量宽度、workspace、线程和 NUMA 条件选择路线。
- P1：探索循环顺序、分块、packing、寄存器复用和算法组织。
- P2：探索布局、panel、tile、stride、访存路径和带宽利用。
- Supervisor：使用计时、PMU 和源码证据区分路线错误、路线内参数错误、测量噪声和实现失败。
- Coder：落实已选硬件假设，并保持题目合同、ABI 和数值容差。

验收：每个角色请求都包含“超过 PyTorch CPU + 提高有效硬件利用率”的目标，且上下文只包含该角色所需的硬件切片。

### 3. Opening Book 与搜索控制（IN_PROGRESS）

目标：给 Architector 提供中等约束强度的路线先验，减少盲目探索，同时保留目录外路线自由度。

- 目录记录 workload/硬件条件、路线适用性、entry cost、measured evidence 和证据新鲜度。
- Opening Book 作为 advisory prior，不是有限路线白名单。
- 新路线使用自适应 grace，避免一次入场失败就过早淘汰。
- 不自动盲探 top-2；只有先验弱、证据过期、硬件画像不匹配或当前路线有明确失败证据时才探索 sibling。
- GEMM 条目记录 B-panel 复用、循环顺序、L2 tile 拟合和 packing 成本等结构经验。
- v2 taxonomy 已扩展为 10 个 family、28 条 advisory route，覆盖 100 道 L1 的 GEMM、elementwise/activation、normalization、softmax、pooling、reduction、Conv1D/2D/3D/Transpose、SDPA、scan 和 loss 分组。
- 当前只把目录切片注入 Architector 起点；P3 仍独立开放选路，目录外路线仍可提出。SCRS 的 frontier、sibling/reopen 和自动 probe budget 不在本阶段。

验收：离线契约、典型路线存在性和 100/100 family 映射已通过；下一步做小规模真实 A/B。Opening Book 只在 Architector 起点阶段接入，P3 换路保持独立探索。

证据：`proposal_A/report.md`、`proposal_A/merged_ablation_report.md`、`outputs/search_study_report.md`、`outputs/combined_study_report.md`。

### 4. L1/10 诊断验证（IN_PROGRESS）

目标：验证当前候选的 B-panel 复用假设和循环顺序是否是主要瓶颈。

- 临时构造当前 `row-block -> column-tile` 与 `column-tile -> row-block` 两个版本。
- 不调用模型、不修改正式候选、不写入正式 `runs/`。
- 在 `armv8_sve_codex` 使用相同原尺寸 Harness、CPU、线程和输入，比较计时及可用 PMU。
- 只有证据支持后，才决定是否修改 workflow 或路线先验。

验收：实验报告说明计时差异、计数器可用性、证据边界和下一步选择；不能把一次短测直接写成正式性能结论。

当前证据：`run_10` 已完成原尺寸四轮 workflow。PMU 证据支持“候选存在明显缓存/访存压力”这一诊断方向，且后续角色据此调整了 tile、packing 和 unroll；尚未完成只改变循环顺序的独立 A/B 因果实验。

#### L1/10 八轮闭环记录（2026-11-22，DONE）

- 运行目录：`/home/cnndev/coreforge-coordinator/runs/armv8_sve_codex/KERNELBENCH_L1_010/run_11/`。
- 拓扑：`global_out` 调用 `gpt-6.1-terra/high`；`armv8_sve_codex` 完成编译、正确性、计时和 PMU；没有使用 Mac 正式测速。
- Start 候选为 1428.315 ms，PyTorch 为 1177.418 ms，speedup 为 0.8243×。
- 八轮候选 speedup 依次为：0.9397×、0.9627×、0.7524×、0.5052×、0.9220×、0.9191×、0.7392×、0.9301×。
- 原始运行的相对最好是第 2 轮（0.9627×）；绝对候选耗时最好是第 6 轮（1170.915 ms）。第 2/6 轮的排名冲突促成了配对复测逻辑。
- 第 2、6 轮候选在新 ARM 评测中的 speedup 分别为 0.9204× 和 0.9291×，排序发生翻转，证明单次 reference 波动不能直接确定全局最优。
- 第 6 轮候选第一次复测遇到自适应 timeout，放宽候选慢速 allowance 后通过；这是测量阻断证据，不是正确性失败。
- 所有八轮 PMU comparison 均为 `comparable`；最佳路线相对 PyTorch 仍有约 31% instruction、约 155% L1 miss 和约 191% L2 refill 增量。PMU 只用于诊断，不能替代 timing。
- 本次共 28 次模型调用，无 provider retry、Coder repair 或 Opening Book；每轮请求已保存 `optimization_history`、PMU 和 timing 摘要。
- 配对复测实验目录：`/home/cnndev/coreforge-coordinator/experiments/local/l1_10_pairwise_replay_01/`；该实验不进入正式 `runs/`，不提交临时产物。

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
- Opening Book advisory 已在 `codex/opening-book` feature branch 接入 Architector；Architector 起点已加入按原尺寸资源分级的预算和一次有限 repair attempt；自适应 grace 尚未接入 route_state，SCRS 暂不实现。
- L1/10 循环顺序的独立 ARM 对照实验尚未执行；`run_10` 是闭环验证，不是单变量因果实验。

## 2026-11-23：实际门禁规则进入生成/修复上下文

Architector 与 Coder 的首次生成及 repair 请求已携带从实际 candidate policy 生成的头文件、外部符号和动态执行约束；允许头文件不代表允许其中所有函数，`strcmp` 等当前未允许符号被明确提示。规则共用同一份常量，未放宽门禁。Opening Book 起点边界、P3 开放探索及 paired timing 排序保持原实现。

三端离线回归和五题历史候选的 ARM 编译预检已完成，无新增 API 调用；这只验证约束传递，不构成新模型生成效果或 Opening Book 收益证据。详见 [门禁上下文验证](../experiments/candidate_policy_context_01/report.md)；下一批五题付费对照的轮数、预算仍需另行对齐。

## 2026-11-24：模型连接故障后的轮次断点恢复

`kernelbench_workflow.resume(problem, args, provider, reserve_run, base)` 可在候选评测前的角色调用故障后，从已有 `loop/state.json` 继续剩余轮次。它保留已完成轮次、路线计数、配对加速比最优和源码，不重新生成或测量起点，不增加总轮数。失败请求保留原位，恢复调用写入独立 `loop/resume_NN/`。这是 Python 协调接口，尚无 CLI resume 参数；调用者须先确认旧协调进程和评测已停止。

恢复会核对任务、显式总轮数、完整轮次历史、原始硬件画像/CPU、起点和最优源码身份，以及已保存的采样配置。若未完成轮次已有评测结果，则拒绝自动续跑，要求先核对该候选，防止覆盖历史评测。已用完预算的运行不新增调用。现有角色阶段内的有限重试和前缀复用保持原样；跨进程恢复不会假称复用了尚未验证的响应。

离线回归覆盖：完成一轮后网络阶段三次失败、保留失败调用记录并继续第二轮、连续无提升计数不清零、已完成运行无新增调用，以及变更任务/预算/硬件/计时配置/源码或存在未核对评测时拒绝恢复。测试不调用付费 API、不启动原尺寸候选；不能据此声称真实运行已使用断点恢复。

## 2026-11-24：选路与规划角色共享手写实现边界

L1/16 第四轮 P3 提议调用 vendor BLAS，Supervisor 与 P2 继续分派该路线，最终 Coder 根据实际候选约束返回 blocked。该轮消耗原预算，没有有效候选或测速，不能以外部库结果替代。检查发现前三个决策阶段未显式携带手写实现政策。

Supervisor（含换路后分派）、P3、P1/P2 现统一收到来自 `candidate_policy.POLICY` 的简短 `implementation_constraints`，明确候选必须手写，禁止 BLAS/CBLAS、外部优化算子/向量数学、动态加载及外部执行。头文件和符号完整清单仍只提供给源码生成/修复角色，避免扩大决策上下文。P3 保留在实现边界内开放提出目录外路线的能力；Opening Book、排序、计时和轮数规则均不变。

离线回归检查五类决策请求均获得同源政策、无 Opening Book 泄漏、不注入完整源码门禁清单，并保持开放选路；同时保留 Coder 首次生成及 repair 的完整门禁测试。测试证明约束传递，不保证模型永不提出违规路线；Harness 的源码/符号检查仍是最终门禁。
