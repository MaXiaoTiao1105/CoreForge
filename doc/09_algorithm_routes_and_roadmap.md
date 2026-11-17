# 算法路线层与后续开发计划

## 当前已有基础与缺口

任务结构与候选算法家族、路线、适用条件由 `bench/algorithm_routes.py` 统一描述，进入 `role_context.task_view()` 任务契约。当前保留 GEMM_01 的历史多 workload 及 GEMM_02–05、SOFTMAX_01–04 的独立任务契约、ABI、容差与评测协议。

当前调用顺序：首次/换路时 Supervisor(before_route) → P3 → Harness 校验绑定 → Supervisor(after_route) → P1/P2 → Coder；继续路线时 Supervisor(before_route) → P1/P2 → Coder。两个 Supervisor 是同一角色。

第一步重组已接入代码，请求/恢复契约见 [05](05_role_context.md)，测试及真实调用状态见 [本轮报告](../experiments/supervisor_post_route_01/report.md)。旧路线实验仅验证旧顺序，不代替新验收。

P3 选择不额外消耗候选轮数；同路线连续两轮无确认提升仍要求下一轮换路。

- P3：算法家族/路线与适用性。独立 Selection 输出，不包含微优化参数或源码；接收任务结构、候选路线、硬件、父版本和绑定 perf，不接收全局最优计时/正确性裁决或换路计数。
- P1：固定路线内计算量、归约、数值方法、计算重排与相关向量化。
- P2：固定路线内访存、布局、分块、缓存、workspace。
- P4：后续多线程阶段，当前不可调用。

固定单候选 Plan 必须输出 `algorithm_family`、`route_id`，与 Harness 绑定一致；P1/P2 不能通过修改这些字段换路。源码是否遵守算法意图仍需读代码和实测，字段检查不等同于源码语义证明。历史手写 round-input/sweep 样例保留原接口供回归；新 mock/真实角色流程均经过 P3 选路，旧 sweep 参数网格不用于真实模型搜索。

## 路线与可行性

GEMM：`direct`（classical_gemm 点积）、`blocked_ikj`（classical_gemm 连续 N 访问）、`packed_gemm`（计入 packing/workspace 成本）。

Softmax：`softmax_rows` 与 `softmax_cross_rows` 均属 standard_softmax；row-major、dim=1 优先连续 cols 访问。跨行访问必须提供非空 `cross_row_reason`，这是最小结构检查，理由质量通过后续实测核实。online_softmax 作为 unavailable 候选展示，当前禁止选择且没有实现 kernel。

Harness 拒绝未知路线、不可用路线、家族与路线不匹配、任务编号不一致、无明确理由的跨行 Softmax、继续时改路线、强制换路时保留原路线。任务编号只接受完全相同的编号，缺省仍可由 Harness 补入；包含错误编号的自然语言不再被静默改写。

## 决策与证据

`state.json`、`results.jsonl`、`report.md` 保存任务结构、候选家族/路线、选择、理由和父源码 SHA；workload 状态保存当前 `algorithm_route`，续跑不重复调用 P3。结果、父版本、best/exploration/start 引用与接纳仍由 Harness 管理。P3 不提交结果或父版本裁决。

perf 保持结构化诊断证据，与父源码 SHA 绑定，缺失为 unknown；本步未实现完整离线假设审计。原始产物保留在目标 ARM 的独立实验目录，既有 Softmax 验收目录保持原样。

## 四步修改计划（2026-11-16 确认）

| 顺序 | 内容 | 状态 |
|---|---|---|
| 第一步 | 算法路线层和 P1/P2/P3 重组：任务结构到算法家族的选择、路线适用条件、路线切换入口、最小决策记录；P3 选路后返回 Supervisor 再安排 P1/P2 | 已接入两阶段流程，验证状态见本轮报告 |
| 第二步 | perf 诊断追踪：离线记录“问题 → Planner → 假设 → perf 前后 → 假设是否成立”，不改变主流程 | 待实现；已有 perf 采集不等于完成假设追踪 |
| 第三步 | C++ candidate 支持：Conv2D 和 Attention 以 C++ 为主，保留固定 `extern "C"` ABI，补充语言、编译、符号与原型预检 | 待实现；当前候选仍为 C11 |
| 第四步 | 更完整的路线预算和回退策略：路线层稳定后，再讨论多路线预算分配、三轮以上搜索与回退策略 | 待讨论和实现；现有两轮无提升换路规则继续有效 |

## 第一步流程与实现边界

简要流程图见 [README：整体流程](../README.md#整体流程当前确认的设计待逐步实现)。图中两个 Supervisor 框是同一角色的两个阶段。

首次选路或换路：

`Supervisor 决定出发版本与是否换路 → P3 选路 → Harness 校验并绑定 → Supervisor 根据路线安排 P1/P2 与重点 → Planner → Coder → Harness 评测与记账`

继续当前路线：

`Supervisor 根据已有路线一次决定出发版本、P1/P2 与重点 → Planner → Coder → Harness 评测与记账`

大白话：Supervisor 先决定“从哪里重新出发，要不要换方向”；需要选路时，让 P3 选择具体算法路线，再由 Supervisor 看着选路结果安排“找谁优化、重点改哪里”。方向没变时，Supervisor 已经知道路线，一次决策即可。

| 阶段 | 输入 | 输出与实现边界 |
|---|---|---|
| Harness 准备 | 任务、容差、线程/CPU/种子/轮数配置、指定起点源码、目标硬件 | 正确起点、PyTorch 基线、独立运行状态；准备不消耗优化轮数 |
| Supervisor 选路前决策 | 任务与平台摘要、版本和测量摘要、历史、无提升次数、预算 | 决定出发版本与继续/换路；首次/换路时不提前选 P1/P2；继续时一次给出 Planner 和重点 |
| P3 算法家族/路线选择 | 任务结构、候选家族/路线及适用条件、相关硬件、已定出发版本及对应 perf、排除路线 | 输出路线、理由与适用性；Harness 校验任务、家族和路线后绑定，不可用路线仍拒绝 |
| Supervisor 选路后调度 | 原有诊断摘要、已定出发版本、绑定路线、P3 理由与适用性 | 选择 P1/P2 并确定本轮重点；不得再次改父版本、改路线或发起选路循环 |
| P1 或 P2 | 任务/容差、绑定路线、相关硬件、出发代码片段及对应 perf、重点、简短尝试摘要 | P1 负责计算，P2 负责访存/布局；每轮只选一个，输出一个固定计划和整数参数或退卡 |
| Coder | 固定计划、任务/接口/容差、完整出发源码、硬件与工具链 | 一份 C11 候选或受阻原因；沿用两阶段修复及每轮最多三次 Coder 调用的规则 |
| Harness 评测与记账 | 候选、任务和评测配置、最优状态、各阶段决策 | 预检、正式正确性/计时、提升复测与接纳；失败/退卡仍计一轮，预算用完输出历史最优 |

具体实现复用 `role_context.py` 的请求组装与 `RoleRound` 编排、`algorithm_routes.py` 的路线校验、`round_loop.py` 的预算和状态约束。将 Supervisor 的输出按选路前/选路后阶段区分；选路前只在继续时包含 Planner 决定，首次/换路则在选路后补齐，再交给现有执行链路。阶段输出、Prompt、schema 与恢复状态需要一起调整，现已同步运行 Prompt、阶段 schema 和调用编排。

最小决策记录保存在所属轮次的现有记录中：任务结构、候选家族/路线与适用条件、出发源码 SHA、选路前决定、P3 选择及理由、选路后 Planner/重点、最终评测与接纳结论。继续原路线时明确记录未调用 P3/选路后 Supervisor；各次实际模型调用计入成本，不扩大候选轮数或重置修复次数。中断恢复须校验已定父版本和绑定路线，避免把不同时点的决策混用。

起点允许由实验配置指定已有优化源码，仍须重新验证并建立本次独立状态；当前没有自动跨任务检索源码的机制。GEMM_02–05 的首次独立运行复用了旧 GEMM_01 中同一 workload 的 best，因此其最终对 PyTorch 的成绩包含前期优化积累，不能全部归于新增三轮。该历史事实不因调度重组而改变。

第一步验收样例：

| 场景 | 必须验证的行为 |
|---|---|
| 首次选路 | 顺序为 Supervisor → P3 → Supervisor → P1/P2 → Coder；第二次 Supervisor 确实接收绑定路线和理由 |
| 继续路线 | 只调用一次 Supervisor，不重复调用 P3 或选路后 Supervisor；Planner 使用既有绑定路线 |
| 主动/强制换路 | 从允许的起点/最优出发；P3 排除不允许的路线；Supervisor 在新路线确定后才安排 Planner |
| 非法输出与恢复 | 错误任务/路线、选路后改父版本或路线均拒绝；恢复保持阶段与源码引用一致 |
| 预算与失败 | 新增决策不额外消耗候选轮数；失败/退卡仍计一轮，修复计数、最优保护与双次确认规则继续有效 |

## 历史验证与后续算子

已有路线基础验收见 `experiments/algorithm_route_layer_01/report.md`，两题完整运行见 10；这些结果不作为新 Supervisor 两阶段流程的验收。

Conv2D、Attention 的任务、参考、容差、适用路线及 kernel 后续逐项验收；C++ 支持是第三步，不能据此标记新算子已实现。普通/online Softmax、普通/FlashAttention、直接卷积/im2col/Winograd/FFT 的家族比较属于 P3 职责，目前未实现的 kernel 仍不能选择。

## 两阶段新流程真实验收

GEMM_02/run_04 在 ARM 完成三轮：blocked_ikj/P1 未更快 → 主动换为 packed_gemm/P2 并确认提升 → 继续 packed_gemm/P1 未更快。前两轮均在 P3 绑定后返回同一 Supervisor 安排 Planner，第三轮只有一次 Supervisor。最终 0.663439 ms，对本次起点 1.036957×，对同期 PyTorch 1.045072×；历史最优未被第三轮覆盖。125 项自动测试和真实记录见 [验收报告](../experiments/supervisor_post_route_01/report.md)。
