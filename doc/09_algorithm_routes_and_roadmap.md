# 算法路线层与后续开发计划

## 最新状态（2026-11-18）

已完成 P1/P2 上下文、最小 perf/决策反馈、GEMM/Softmax 的 C11/C++17、有限轮数目标及手写候选检查。基于 ab8d8fe，从用户确认的仓库 naive .cpp 出发完成八题各四轮：8/8 相对 naive 有确认提升，6/8 最终测得超过 PyTorch CPU；GEMM 后两轮均未再确认，不能把增加轮数等同于持续收益。

正式 naive→best 表、SOFTMAX_04 漂移说明、128 次调用/1,117,290 tokens 及源码归档见 [最新实测](../experiments/naive_cpp_four_round_01/report.md)。诊断代码仍单独保存且不提交；归档包含正式结果和最终 best，不覆盖旧 run 或预算。本文旧日期小节是历史计划/验收，以下最新状态优先。

下一步建议先 Conv2D 单题，再 Attention 单题；先核实场景来源并与用户对齐，再实现任务、参考、容差、naive C++、ABI、预检和闭环。官方场景候选与新会话入口见 [11](11_conv2d_attention_handoff.md)。目前两类算子尚未实现，不能将目录中的路线描述当成可执行支持。

## 当前已有基础与缺口

任务结构与候选算法家族、路线、适用条件由 `bench/algorithm_routes.py` 统一描述，进入 `role_context.task_view()` 任务契约。当前保留 GEMM_01 的历史多 workload 及 GEMM_02–05、SOFTMAX_01–04 的独立任务契约、ABI、容差与评测协议。

当前调用顺序：首次/换路时 Supervisor(before_route，声明先选路) → P3 → Harness 校验绑定 → Supervisor(after_route) → P1/P2 → Coder；继续路线时 Supervisor(before_route) → P1/P2 → Coder。两个 Supervisor 是同一角色。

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

## 原四步计划与已完成范围（2026-11-16）

以下保留原顺序；当前执行顺序以本文末尾 2026-11-17 确认的计划为准。第一步已验收的是两阶段调度及已有 GEMM/Softmax 路线边界，成熟算法家族的广泛接入尚未完成。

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

## 当前执行计划（2026-11-17 确认，均按小步验收）

已验收基线为 6e96457，功能分支 codex/supervisor-post-route。125 项 ARM 自动测试及 GEMM_02/run_04 三轮真实调用已完成，包含主动换路和继续路线；本节为后续计划，不代表这些能力已实现。

| 顺序 | 范围 | 验收边界 |
|---|---|---|
| Completed 2026-11-17 | P1/P2 context completion and independent naive-baseline run | ARM 130 tests; GEMM_02/run_05 completed 3/3; [actual validation and limits](../experiments/planner_context_01/report.md) |
| Minimal step validated | Comparable perf and decision feedback | Fixed warmed region, event quality/context/SHA, confirmation magnitude and public hypotheses; [142 tests and run_06](../experiments/perf_decision_feedback_01/report.md). Full Top-down and causal attribution remain deferred. |
| 再后 | C++ candidate，并逐项接入 Conv2D、Attention | 先验收语言/工具链/固定 ABI/预检及上下文提取，再逐个验收任务语义、参考、容差和评测；不以 C++ 支持代替算子支持 |
| 之后 | 细化成熟算法路线选择 | 完善结构化路线目录、适用条件、候选筛选和必要参考实现；再议更完整路线预算及回退策略 |

### P1/P2 context completion: original scope (now validated)

> The following gap description records the pre-change state. Current implementation and results are linked above and recorded at the end of this document.

核查依据：`bench/role_context.py` 的 `code_view()` 正常解析成功时 P1 只获得 loop_headers，P2 获得 array_accesses/inner_fragments；`task_view()` 当前把 A/B/C 的 shape 都写成 workload 字段名（如 label/M/N/K），没有表达各张量形状。GEMM_02/run_04 的三个 Planner 请求均为 partial 回退，包含三段源码片段；不能据此断言它们完全看不到计算体，也不能把第三轮退化直接归因于上下文不足。

- P1：保留相关计算体、累加器初始化/更新/写回、必要外层循环、相关微内核与函数调用、宏和常量。正常解析与宏/辅助函数场景均需覆盖，不能只给循环头。
- P2：提供每个外部张量的 shape、stride（明确单位）、dtype、布局、读写及广播/转置信息；GEMM 中 A=[M,K]、B=[K,N]、C=[M,N]，连续布局元素 stride 分别为 [K,1]、[N,1]、[N,1]。保留相关 packing、转换、指针运算、intrinsic load/store 和 workspace 分配/释放逻辑，不能仅依赖数组下标提取。
- 外部张量事实由任务契约提供；中间结果、packed buffer 与 workspace 信息需由当前实现支撑。不能确定的别名、运行时 stride 或内部布局明确为 unknown，不生成无依据的数据流证明。优先复用现有工具，不建设通用编译分析框架。
- P1/P2 共享理解相关 kernel 必需的代码/数据事实，分析重点不同。只有 Coder 获取完整父源码；Planner 保留相关函数的完整局部上下文，限制无关函数、重复历史和长日志。记录实际输入估算及 provider token，不为压缩预算再次删掉必要计算逻辑。
- 继续按每轮一个固定整数参数计划、一份候选工作；不向 Planner 增加全局 best 计时、正确性裁决或换路计数。保持当前 Supervisor/P3 顺序、绑定路线、父源码 SHA、两轮无确认提升强制换路、双次确认、历史最优保护和每轮跨 attempt 最多三次 Coder 调用。

必要验收样例：

| 场景 | 必须验证 |
|---|---|
| 普通循环与独立微内核 | P1 请求实际含相关计算体、初始化/写回和必要被调函数，不只循环头；源码 SHA 与所选父版本一致 |
| 宏、intrinsic 和解析降级 | 宏定义/必要常量与调用上下文可追溯；P2 覆盖指针加 load/store；缺失明确标记，不把零散片段宣称为完整分析 |
| 非方阵 GEMM 和多 workload | A/B/C 各自 shape/stride 正确，广播/读写明确，不能将 workload 字段名用作 tensor shape；已有任务语义/容差不变 |
| 角色隔离与输入规模 | 必要事实不丢失，只有 Coder 获得全文；不额外泄露 Planner 禁收的全局裁决；记录修复前后请求与 token 用量 |
| 朴素起点真实运行 | 先在 ARM 验证仓库 candidates/gemm_naive.c，显式保存其 SHA；使用现有 GEMM_02、新编号 run、CPU 0 单线程，建议显式三轮，准备时再次核对配置；不使用旧 run 的 best/start 优化源码 |
| 原机制回归 | 首次/换路与继续调用顺序、预算/失败记轮、修复额度、接纳及 best 引用保持原规则；性能提升幅度如实报告，不作为上下文修复必须成功的门槛 |

“从朴素实现启动”仍须先验证并建立本 run 的 start/admission/loop；它与本 run 内后续 start/best/exploration 的选择相互独立。正式入口仍为 bench/run_task.py，运行编号递增；诊断定位仍放独立 experiments/，遵守 AGENTS.md 的短实验要求。模型凭据仅安全注入运行进程，不随迁移 Prompt、文档或 Git 保存。

### 后续 perf 与成熟算法路线讨论边界

perf 从少量基础量与可用的 Top-down 一级分类开始，按当前假设补充指标。retired instructions 是计数，Retiring 是分类，不能混用；具体事件与公式依赖目标 CPU/PMU，未核验或不可采集时为 unknown。当前整进程 perf 含启动、加载和预热且调用次数不同，不能直接用原始总量判断 kernel 改善。采集范围与必要数据可靠后再记录离线假设追踪，不先把解释文字当作证据。

算法路线优先沿用项目内的小型结构化目录，暂不建数据库、不向模型广播全部算法。目录保存算法含义、适用条件、实现状态和参考位置；Harness 依任务/硬件筛选，P3 仅接收相关候选简述，Supervisor 仅接收绑定结果与理由，选中后再按角色提供必要参考。先逐个提供可执行、可验证的路线，不把登记算法名字等同于支持该算法。NCHW/NHWC 等外部布局属于任务契约；内部布局转换属于实现策略，转换和 workspace 成本进入计时。

参考实现与父版本须分开：当前父版本在 P3 前由 Supervisor 冻结，选路后不能自动换成某路线模板。后续如使用静态路线参考，它提供实现依据；若希望模板直接成为新父版本，需另行明确修改绑定协议。跨任务/跨 run 自动检索最优源码仍不在已授权范围。FlashAttention、Winograd、FFT 等的具体接入与成熟算法目录字段留到对应阶段细化。

## P1/P2 context completion validation (2026-11-17)

The planned context step is implemented: complete relevant local functions and dependencies, explicit degradation, task-owned tensor shapes/element strides, role isolation and token accounting. ARM 130 tests passed. GEMM_02/run_05 completed three real rounds from candidates/gemm_naive.c; best 0.926136 ms, 14.191550x versus this naive start and 0.759148x versus contemporaneous PyTorch. Round 3 was not confirmed and did not replace best. All real rounds selected P1; P2 has automated/derived-request coverage. See [validation and limits](../experiments/planner_context_01/report.md). Subsequent perf/C++/algorithm-catalog stages remain pending.

## Minimal perf and decision-feedback validation (2026-11-17)

Implemented and validated the minimal evidence loop: warmed fixed-call region counts with event quality/context/SHA, actual confirmation magnitudes, concise public hypotheses/alternatives and feedback to the next existing role call. ARM 142 tests passed. GEMM_02/run_06 completed three naive-start rounds with confirmed candidates; final 1.149038 ms, 11.405x versus its naive start and 0.676x versus contemporaneous PyTorch. The third decision used contrary L1 evidence and actively switched route; this does not establish a performance improvement over run_05. Full Top-down metrics, automatic spill proof and causal attribution remain outside this step. [Actual results and limitations](../experiments/perf_decision_feedback_01/report.md).

## C++ candidate support (2026-11-18)

GEMM and Softmax now support C++17 candidates with a fixed extern "C" task ABI, while C11 remains the default for .c starts. The .cpp start selects g++/C++17 for that run; immutable source suffixes, admission/context validation, continuation, preflight/repair and Coder output language stay consistent. Tree-sitter C++ retains relevant namespace/template/linkage context with lexical-analysis limitations. This does not implement Conv2D or Attention. Validation logs and diagnostic scripts are target-local under experiments/local/cpp_candidate_01 and are not committed.

## Explicit finite-budget optimization objective (2026-11-18)

Every active role receives optimization_contract: total/current/remaining rounds and the objective to strictly exceed matched PyTorch CPU latency and maximize confirmed speedup in the given workload. Supervisor retains global measurements; P3/P1/P2 retain their existing isolation from global timing/adjudication. Coder only implements the chosen plan. This is an optimization objective, not a new admission threshold or a reason to extend the budget. The first validation used historical run_01 starts and gpt-6.1-terra/high. It is historical evidence only and does not establish naive-start gains; the corrected batch below supersedes that claim.

## Corrected naive C++ validation boundary (2026-11-18)

The prior eight-task C++ batch reused historical run_01 starts. GEMM starts already contained optimization, so that batch does not validate optimization from naive code. Preserve its raw results but do not label it naive-start evidence. The corrected batch is complete: it used explicit repository naive .cpp sources reviewed by the user, recorded SHA and independent state. Its eight four-round runs, immutable best sources and results are archived in [the accepted report](../experiments/naive_cpp_four_round_01/report.md). All candidate operator/vector kernels are handwritten; standard scalar math and memory utilities plus intrinsics are allowed, external optimized libraries are forbidden. PyTorch is reference only.
