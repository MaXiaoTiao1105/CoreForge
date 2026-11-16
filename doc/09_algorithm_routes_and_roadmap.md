# 算法路线层与后续开发计划

## 本步实现

任务结构与候选算法家族、路线、适用条件由 `bench/algorithm_routes.py` 统一描述，进入 `role_context.task_view()` 任务契约。当前保留 GEMM_01 的历史多 workload 及 GEMM_02–05、SOFTMAX_01–04 的独立任务契约、ABI、容差与评测协议。

调用顺序：Supervisor 决定父版本、继续/换路、P1 或 P2 → 起点/显式换路时调用 P3 → Harness 校验并绑定路线 → P1/P2 固定路线优化 → Coder → Harness 预检/评测/接纳。P3 选择不额外消耗候选轮数，不增加预算；同路线连续两轮无确认提升仍要求下一轮换路。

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

## 后续顺序（尚未实现）

1. perf 诊断追踪：离线记录“问题 → Planner → 假设 → perf 前后 → 假设是否成立”，不改变主流程和接纳规则。
2. C++ candidate：保留固定 `extern "C"` ABI，增加语言、编译及符号/原型预检；为 Conv2D/Attention 准备接口。
3. 路线预算与回退：路线层稳定后讨论多路线预算分配、三轮以上搜索和回退策略，当前不扩大预算。
4. 新题目：再扩展 Conv2D、Attention 的任务定义、参考、容差、路线适用条件与 kernel；逐项验收。普通/online Softmax、普通/FlashAttention、直接卷积/im2col/Winograd/FFT 的家族比较由 P3 负责，当前没有提前实现这些新 kernel。

验收与两题尝试记录见 `experiments/algorithm_route_layer_01/report.md`。
