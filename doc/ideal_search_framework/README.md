# CoreForge 理想搜索框架

本图描述用户确认的未来目标，日期 2026-11-25。它是设计示意，不表示自动 Top-2、grace/SCRS 和目录回写已经实现。

![理想搜索框架](coreforge_ideal_search.png)

[可编辑 draw.io](coreforge_ideal_search.drawio)

读图只需看三部分：

1. **用经验建立起点**：输入完整任务、目标硬件与预算，OpeningBook 按任务类别提供路线经验、权重和验证义务；按预算自动探测 Top-2，由 Architector 对两条路线分别生成起点候选，再由 Harness 验收。目录保持建议性质，允许目录外路线。Top-2 的触发条件和具体探测预算留待实现时确定，不表示必须并发执行。
2. **在预算内反复优化**：Supervisor 维护历史最优和剩余预算，决定继续、换路或重开备选；需要新路线时调用 P3，路线内由 P1/P2 制定计划、Coder 实现、Harness 评测。grace 让高成本路线获得有限试错机会，SCRS 管理候选路线、备选重开与探测预算。grace 只影响是否继续探索，不放宽正确性、资源或最终接纳要求；所有尝试均受总预算约束。
3. **输出成果，积累经验**：预算用完后输出历史最优代码和成绩；同时将经过复核、能绑定 workload、硬件和 source SHA 的证据回写 OpeningBook，供后续任务参考。复测次数只根据有效测量更新；失败信息另记，不伪装成成功计时证据。confidence 的具体自动更新规则留待实现时确定。

| 要补齐的自动机制 | 图中位置 | 预期作用 |
|---|---|---|
| Top-2 探测 | Architector 起点构造 | 比较两条有希望的路线，减少单一起点选错的影响 |
| grace / SCRS | Supervisor / 搜索控制 | 根据路线成本给有限耐心，维护备选并在需要时重开探索 |
| 验证后回写 | 下方灰色模块 → OpeningBook | 把可追溯的实测经验用于后续任务，逐步维护目录 |

实线表示生成、评测和搜索主流程；虚线表示新路线调度或经验回写。灰色更新模块及标注“拟补齐”的部分是规划能力。图省略工具链细节、每种异常分支和精确预算公式，突出闭环关系。

当前实现依据为 `bench/kernelbench/opening_book.py`、`bench/kernelbench/kernelbench_architector.py` 和 `bench/kernelbench/kernelbench_workflow.py`。本次只生成图和说明，没有实现上述自动机制，也没有启动模型或算子实验。当前与目标边界见 [归档的 Opening Book 工作流](https://github.com/MaXiaoTiao1105/CoreForge/blob/dfcd4b4b1e73d4dedba41d495718dfc2cfd305fb/doc/22_architector_opening_book_workflow.md)。
