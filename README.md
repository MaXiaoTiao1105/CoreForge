# CPU 算子优化 Agent Workflow

免训练的多 agent 工作流：用 LLM 自动优化 CPU 算子，首版覆盖 Attention、Conv2D、GEMM，
以 PyTorch 底层 CPU 实现为参考，报告正确性、耗时和加速比。架构 = 确定性 Harness（纯代码）+ Supervisor（诊断路由）
+ 4 个 Planner（分职责出策略卡）+ Coder（实现）。

## 整体流程（当前确认的设计，待逐步实现）

Mac 负责开发和文档维护；实际编译、样例测试及性能运行全部在远程
`armv8_sve_codex` 上进行。两端代码以相同 Git 提交且无未提交代码差异为一致标准；
远程目录为 `/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge`。
运行日志、二进制和临时数据不属于两端代码同步范围。

```mermaid
flowchart TD
    MAC["Mac：开发与维护代码、文档"] --> SYNC["同步代码到 armv8_sve_codex"]
    SYNC --> TASK

    subgraph ARM["远程 ARM 服务器：实际编译、测试与运行"]
        TASK["选择任务：Attention / Conv2D / GEMM<br/>固定语义、workload、数据种子、容差和线程配置"]
        TASK --> INIT["建立 PyTorch CPU 参考与基线<br/>验证并测量可重新出发的正确起点版本"]
        INIT --> STATE["初始化：起点版本、历史最优、当前探索版本"]
        STATE --> BUDGET{"已完成 8 轮？"}
        BUDGET -->|是| REPORT["交付历史最优版本<br/>汇总正确性、耗时、加速比及路线记录"]
        BUDGET -->|否| SUP["Supervisor：根据实测结果诊断<br/>选择本轮 Planner 与探索方向"]
        SUP --> ROUTE{"继续当前路线<br/>还是回退换路？"}
        ROUTE -->|继续| CURRENT["从当前有效探索版本出发"]
        ROUTE -->|回退换路| RESET["恢复起点、历史最优或已有正确版本<br/>重新选择算法或布局路线"]
        CURRENT --> PLAN
        RESET --> PLAN
        PLAN["本轮只调用一个 Planner<br/>一张策略卡，可包含多个耦合改动"]
        PLAN --> CARD{"提出有效策略？"}
        CARD -->|退卡| LOG
        CARD -->|是| CODER["Coder：自由选择算法实现<br/>生成一个候选版本与可扫描参数"]
        CODER --> SWEEP["Harness：展开参数网格<br/>编译并检查各配置的正确性"]
        SWEEP --> VALID{"有正确的候选配置？"}
        VALID -->|否| FAIL["记录失败，保留历史最优<br/>无效候选不作为后续出发版本"]
        VALID -->|是| BENCH["Harness：与 PyTorch 匹配线程配置计时<br/>单线程对单线程，N 线程对 N 线程<br/>计入候选所需的布局转换与 packing 成本"]
        BENCH --> MEASURED{"评测成功？"}
        MEASURED -->|否| FAIL
        MEASURED -->|是| KEEP["保存当前有效探索版本及实测结果<br/>改善时更新历史最优；较慢分支仍可继续探索"]
        KEEP --> LOG["Ledger：记录出发版本、策略、算法、布局与结果<br/>输出易读摘要，本轮计入预算"]
        FAIL --> LOG
        LOG --> BUDGET
    end
```

- **算法路线开放**：Attention 可选择标准实现或 FlashAttention 思路；Conv2D 可探索
  直接卷积、im2col、Winograd、FFT 及内部布局转换。任务语义、数值容差与评测条件保持固定。
- **选路与回退从首版保留**：存在合理替代路线时，在预算内保留比较机会；
  不把全部轮次默认投入第一条路线。具体继续还是换路由 Supervisor 根据证据决定。
- **组合优化从首版允许**：例如布局转换与分块可放进一张卡，说明耦合原因后整体实现、整体评测。
  多样性候选池及组合收益统计后续逐步增加。
- **停止条件只有迭代预算**：每题 8 轮；退卡、编译失败、正确性或计时失败也计入轮次。
  不按性能达标提前停止；结束时交付历史最优，而非最后一次尝试。
- **评测从简**：先单线程、单个 GEMM 样例，再逐步补充 workload、Conv2D、Attention 和多线程。
  报告正确性、最大误差、双方耗时中位数和加速比（PyTorch 耗时 / 候选耗时）。
  roofline 目标、roofline 多线程门槛及 2σ 接受规则暂不启用。
- **状态分开保留**：当前探索版本允许暂时较慢，但不能覆盖历史最优。
  起点或候选无有效测量时，先补齐评测，不把它当作已验证的性能最优。

开发也按小步闭环推进；上图是目标流程，不代表当前已经实现：

```mermaid
flowchart LR
    ALIGN["对齐一个小功能与验收样例"] --> EDIT["Mac 修改代码"]
    EDIT --> TRANSFER["同步远程测试版本"]
    TRANSFER --> TEST["ARM 服务器运行样例与相关回归"]
    TEST --> PASS{"通过？"}
    PASS -->|否| EDIT
    PASS -->|是| COMMIT["提交 Git，记录验证结果"]
    COMMIT --> VERIFY["两端同步同一提交并核对代码一致"]
    VERIFY --> NEXT["进入下一个小功能"]
```

## 文档地图

| 文件 | 内容 | 什么时候看 |
|---|---|---|
| **01_architecture_and_prompts.md** | 总架构、分工、6 份 system prompt（Coder/Supervisor/P1-P4）、上下文预算、Ledger 设计、落地路线 | 动手前通读；prompt 按当前确认的规则修订后使用 |
| **02_info_layers_and_tools.md** | 静态/任务/动态三层信息模型、硬件画像切片分发表、8 个工具的 I/O 契约、六条铁规矩 | 写 harness 脚本前 |
| **03_search_and_test_rules.md** | 全局搜索五机制（组合卡/联合扫参/候选池/卡壳重启/协同记账）、正确性协议、反作弊、计时规矩 | 实现评测与搜索逻辑前 |
| **04_dev_stack.md** | 开发栈选型（LangGraph/Pydantic/Langfuse/KernelBench 格式）、必须自研的 7 个脚本清单、代码规矩 | **最先看**，决定怎么写 |
| **hw_probe.py** | 硬件画像+性能标定初版（原记录曾实测跑通） | 目标 ARM 环境待复现；峰值标定本阶段不作为必需项 |
| **example_hw_profile.json**（待补） | README 原记载的硬件画像样例，当前仓库未包含 | 后续按目标 ARM 服务器环境补齐 |

架构以 `01_architecture_and_prompts.md` 为基础；本 README 的流程包含最新对齐的阶段调整，
其他设计文档尚待同步修订。

## 已定死的核心决策（不改，除非翻案）

1. **评测归 harness，不归模型**：计时、正确性、历史最优维护、Ledger 全是代码；暂不启用 2σ 规则。
2. **诊断与路由归模型**：Supervisor 只看归一化摘要+旗标，病因必须引用具体数字；
   阈值只做旗标不做裁决。
3. **静态/动态分离**：硬件画像采集一次落盘，按角色切片注入；动态层只传增量。
4. **跨 agent 只走 JSON**（策略卡/指标表/骨架），禁止自然语言转述。
5. **参数只扫不猜**：planner 出网格，程序扫描。
6. **允许组合卡与回退换路**：首版保留起点、历史最优和当前探索版本；
   耦合改动打包验证，历史最优不被较慢或无效候选覆盖。复杂候选池和观察期机制后续增加。
7. **框架开发用开源**（LangGraph/Pydantic/Langfuse/KernelBench 格式），
   按当前小功能需要逐步引入依赖；脚本职责清楚、避免多余抽象、禁吞异常，不以行数代替正确性。
8. **迭代预算固定为 8 轮**：一道题 = 8 次完整流程（诊断→路由→规划→编码→
   扫参→评测→记账），不以性能是否达标决定停不停；退卡或失败仍计入预算。
   算法方向选错时允许回退换路，存在合理替代路线时保留比较机会。

## 当前状态

**已完成**
- [x] 架构与全部 prompt（01）
- [x] 信息分层与工具契约（02）
- [x] 搜索机制与测试规矩（03）
- [x] 开发栈选型（04）
- [x] `hw_probe.py` 初版代码（原记录曾实测跑通；目标 ARM 服务器待复现验收）
- [x] `bench.py` 初版代码（原记录曾实测跑通；当前缺少可复现样例，待修订验收）
- [x] 本 README 中的整体流程与小步开发流程图

上述设计文档已有初稿，尚需同步本次确认的范围。当前 Git 尚无首次提交，
尚未建立两端代码同步；两个脚本的历史实测记录不等于目标服务器验收通过。

**待办（按序）**
- [ ] 项目规矩落盘到 `AGENTS.md`、同步设计文档、删除旧架构文档并建立首次 Git 基线
- [ ] 建立 Mac 与远程 `CoreForge` 代码同步，确认 ARM 编译和运行环境
- [ ] GEMM 单个 workload 的正确性与 PyTorch 单线程对比，补齐可复现样例
- [ ] 逐步补充常用 workload、Conv2D 与 Attention，每步样例通过后提交
- [ ] 按闭环需要逐步实现策略卡、参数扫描、记账及历史最优/探索版本维护
- [ ] 接入 Supervisor、Planner 与 Coder，验证算法选择、组合卡和回退换路
- [ ] 跑通单题 8 轮闭环，再增加多线程匹配评测
- [ ] 后续再讨论复杂候选池、组合收益统计、roofline 诊断与批量任务

## Vibe coding 约定

1. **先读 04 再写代码**；架构以 01 为基础，结合本 README 已确认的阶段调整，
   逐项同步 02 的接口约定与 03 的测试协议，不直接沿用已暂缓的门槛和复杂机制。
2. 目录规划：
   ```
   src/harness/    bench.py perf_parse.py skeleton.py accept.py ledger.py sweep.py taskgen.py
   src/graph/      state.py nodes.py prompts/（按当前约定修订的 6 份 prompt）
   profiles/       hw_profile.json（每台机器生成一次）
   tasks/          先保存三个算子的任务与 workload，后续再扩展
   runs/<task>/round_<k>/   每轮产物（candidate_*.c, result.json）
   ```
3. **不变量**（任何改动不得违反）：harness 独占评测权；coder 不可触碰
   wrapper/编译选项/计时协议；静态层只采集一次；评测路径禁 try-except 吞异常。
4. 每次只完成一个小功能，在 ARM 服务器运行样例及相关回归，通过后提交 Git，
   核对两端代码一致，并更新本文件进度；运行摘要简短易读，临时产物按需保留。
