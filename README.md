# CPU 算子优化 Agent Workflow

免训练的多 agent 工作流：用 LLM 自动优化 CPU 算子，当前支持 GEMM、Softmax、Conv2D 和纯 SDPA Attention，
以 PyTorch 底层 CPU 实现为参考，报告正确性、耗时和加速比。架构 = 确定性 Harness（纯代码）+ Supervisor（诊断路由）
+ 4 个 Planner（分职责出策略卡）+ Coder（实现）。

代码托管到私有仓库 [MaXiaoTiao1105/CoreForge](https://github.com/MaXiaoTiao1105/CoreForge)，
本项目的 `origin` 指向该仓库，可使用 HTTPS 或同仓库的 SSH 地址认证。检查通过后推送当前功能分支的完整代码与历史，项目最终完成前不合并 main。

## 运行入口与部署目录

| 环境 | 正式源码目录 | 职责 |
|---|---|---|
| Mac | `/Users/fzy/Desktop/CoreForge` 与指定开发 worktree | 维护 Git 源码和文档 |
| `global_out` | `/home/cnndev/coreforge-coordinator/source` | 协调远程任务与发起模型调用 |
| `armv8_sve_codex` | `/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge` | 编译候选、验证正确性和测量性能 |

- **单题**使用 [bench/run_task.py](bench/run_task.py)。`--task` 选择 CoreForge 自定义任务，`--kernelbench-problem N` 选择 KernelBench L1 题号。KernelBench 的 `--stage inspect` 可直接核对任务契约，`--stage workflow --remote-harness` 从协调端调用 ARM worker。
- **批量**使用对应实验批次的 `controller.py`。新批次从正式源码目录冻结同一 Git 版本的协调端与 ARM 源码。控制器从批次的 `source/` 加载工作流，按所配题单和轮数逐题运行，并使用该批次独立的 ARM 评测目录。

正式源码按同一 Git 提交对齐。目标环境各自保存硬件画像、driver、运行记录与临时数据。历史批次的源码身份和运行记录可从各批次目录追溯。

| 目录 | 内容 |
|---|---|
| `bench/` | 单题入口、工作流、评测和原生 driver 源码 |
| `tasks/`、`candidates/` | 任务与参考实现、起点和示例候选 |
| `tests/`、`scripts/` | 回归测试、硬件画像与维护工具 |
| `doc/` | 项目文档、运行使用的角色 Prompt 和题目清单、图表 |
| `runs/`、`experiments/` | 各环境的运行证据与实验批次，旧部署及诊断产物归档在 `experiments/local/archive/` |

## 整体流程（已实现的单线程闭环）

下图的单线程流程已接入代码：首次或换路由 P3 选路，经 Harness 绑定后返回同一个 Supervisor 再安排 P1/P2；继续当前路线只调用一次 Supervisor。验收证据见 `experiments/supervisor_post_route_01/report.md`。

```mermaid
flowchart TD
    A["任务与运行配置<br/>算子、尺寸、容差、线程、种子、轮数"]
    A --> H["Harness：准备<br/>硬件画像、正确起点、PyTorch 基线"]
    H --> S["Supervisor：决定出发版本、继续或换路<br/>输入：任务、已有结果、版本与尝试历史<br/>继续时同时选择 P1/P2 和优化重点"]
    S -->|首次或换路| P3["P3：选择算法家族与路线<br/>输入：任务结构、硬件、可用路线及适用条件<br/>输出：路线、理由、适用性"]
    P3 -->|Harness 校验并绑定路线| S2["Supervisor：根据选路结果安排优化<br/>输入：绑定路线、选择理由及原有诊断<br/>输出：P1 或 P2、本轮优化重点"]
    S -->|继续当前路线| D{"本轮选定的 Planner"}
    S2 --> D
    D --> P1["P1：计算优化<br/>输入：固定路线、计算硬件、代码片段与 perf<br/>输出：一个固定计划和参数，或退卡"]
    D --> P2["P2：访存优化<br/>输入：固定路线、缓存、访问模式与 perf<br/>输出：一个固定计划和参数，或退卡"]
    P1 --> C["Coder：实现计划<br/>输入：计划、完整出发源码、接口与工具链<br/>输出：一份 C11/C++17 候选代码，或受阻"]
    P2 --> C
    C --> T["Harness：执行并记账<br/>预检、正确性、计时、限额修复、提升复测<br/>确认提升才更新最优；退卡或失败也计一轮"]
    P1 -->|退卡| T
    P2 -->|退卡| T
    T -->|还有预算：反馈结果| S
    T -->|轮数用完| O["输出历史最优代码与成绩"]
    P4["P4：多线程优化，当前未启用<br/>预定输入：核数、NUMA、线程与读写关系<br/>预定输出：并行策略"]
    style S fill:#fff0c2,stroke:#cc9000,stroke-width:3px
    style S2 fill:#fff0c2,stroke:#cc9000,stroke-width:3px
    style P4 fill:#eeeeee,stroke:#999,color:#777
```

- **任务输入明确**：算子类型、完整 workload（shape/dtype/布局及算子参数）、允许误差 rtol/atol；
  种子、线程和轮数是运行配置，测试数据由程序生成。
- **任务命名稳定**：使用 `GEMM_01`、`CONV2D_01`、`ATTENTION_01`；跨平台保持同名，
  重跑使用 `run_01`、`run_02`，不用时间或随机串作任务名或运行目录名。
- **硬件信息交给模型**：每个目标独立采集画像，Harness 按角色注入；Supervisor 获得平台摘要，
  Planner 获得相关优化能力，Coder 获得目标 ISA 和 C/C++ 工具链约束。
  跨平台重新采集、编译与评测，结果关联画像标识，不沿用其他平台的二进制或成绩。
- **控制 prompt 膨胀**：每次按角色重新组装上下文，只有 Coder 获取出发版本全文；
  最近相关卡有界保留，旧卡压缩、同类聚合，发送前检查 token。具体预算与压缩规则统一见 02。
- **角色 Prompt 独立**：Supervisor、P1–P4、Coder 各用自己的模板；每次调用只加载该角色；目标流程在起点/换路时由 P3 选路，再交回 Supervisor 安排 P1/P2。
  决策和策略用 JSON 交接，不转发其他角色指令；各角色必要输入清单见 02，模板来源见 01。
- **算法路线开放**：Attention 可选择标准实现或 FlashAttention 思路；Conv2D 可探索
  直接卷积、im2col、Winograd、FFT 及内部布局转换。任务语义、数值容差与评测条件保持固定。
- **选路与回退从首版保留**：存在合理替代路线时，在预算内保留比较机会；
  不把全部轮次默认投入第一条路线。无效候选不接纳；同一路线连续两轮无确认提升时，下一轮必须回退换路，
  Supervisor 可凭证据提前换路。参数微调或更名不算新路线；达到本次输入的轮数预算后直接收工，不再增加轮次。
- **组合优化从首版允许**：例如布局转换与分块可放进一张卡，说明耦合原因后整体实现、整体评测。
  多样性候选池及组合收益统计后续逐步增加。
- **停止条件只有迭代预算**：每次运行显式输入正整数轮数，8 轮可作实验配置；退卡、编译失败、正确性或计时失败也计入轮次。
  不按性能达标提前停止；结束时交付历史最优，而非最后一次尝试。
- **评测从简**：先单线程、单个 GEMM 样例，再逐步补充 workload、Conv2D、Attention 和多线程。
  报告正确性、最大误差、双方耗时中位数和加速比（PyTorch 耗时 / 候选耗时）。
  roofline 目标、roofline 多线程门槛及 2σ 接受规则暂不启用。
- **状态分开保留**：当前探索版本允许暂时较慢，但不能覆盖历史最优。
  起点或候选无有效测量时，先补齐评测，不把它当作已验证的性能最优。

默认产物为易读的 `report.md`、机器记录 `results.jsonl` 和按轮次保存的候选 C/C++ 源码。
报告只展示任务、目标平台与画像、容差、线程配置、正确性/误差、双方耗时/加速比、每轮简述和最终源码链接。
测试数据、driver 和二进制使用临时目录，完整调试日志按需保留。具体规范见 03。

开发也按小步闭环推进；实现、自动测试与真实运行的验证状态分别记录：

```mermaid
flowchart LR
    ALIGN["对齐一个小功能与验收样例"] --> BRANCH["从最新已验收开发成果创建独立功能分支"]
    BRANCH --> EDIT["Mac 修改代码"]
    EDIT --> TRANSFER["同步远程测试版本"]
    TRANSFER --> TEST["ARM 服务器运行样例与相关回归"]
    TEST --> PASS{"通过？"}
    PASS -->|否| EDIT
    PASS -->|是| COMMIT["提交当前功能分支，记录验证结果"]
    COMMIT --> PUSH["推送当前功能分支到私有 GitHub 仓库"]
    PUSH --> VERIFY["两端同步完整代码、分支和提交，核对一致"]
    VERIFY --> NEXT["保留开发分支，下一功能另开分支"]
```

每个功能先开 `codex/<功能名>` 分支，包含前序已验收的完整代码；不直接在 main 提交，
小功能完成也不合并 main。整个项目完成并由用户最终确认后才做最后合并，具体规矩见 AGENTS.md。

## KernelBench 三道原题参考适配

已新增 `ROW_SCALE_01`（L1/12）、`CONV2D_06`（L1/82）、`LAYERNORM_01`（L1/40）的固定原尺寸任务与官方 PyTorch 参考，均通过 ARM 单线程参考可行性检查。L1/12 已进一步实现 Architector 起点构造接口及 mock 验收，见 [起点构造试点](doc/16_architector_row_scale_start.md)；其余两题仍为参考层适配。尚未生成真实模型起点；规格与参考资源见 [适配说明](doc/15_kernelbench_pilot_task_adaptation.md)。

## KernelBench L1 全题 CPU 评测接入

固定版本 L1 的 100 道题已接入统一 typed CPU ABI、官方参考准备、原生 driver、精确比较、资源/时间边界和分阶段验收入口；尚未生成候选或完成 100 题正式性能运行。详见 [全题评测说明](doc/17_kernelbench_l1_cpu_evaluation.md)。

Architector 起点请求也已泛化到全部 100 题：可用 `--stage architector-request` 查看单题请求，`--stage architector-evaluate` 将模型返回的唯一候选交给统一评测并在通过后冻结 start；真实模型入口尚未启动。

连续入口使用 `--stage workflow`：Architector 冻结 start 后，在同一 run 中继续 Supervisor、P1/P2、Coder 和 Harness，轮数由 `--round-budget` 显式控制。

## 文档地图

| 文件 | 内容 | 什么时候看 |
|---|---|---|
| [01_architecture_and_prompts.md](doc/01_architecture_and_prompts.md) | 架构、输入、角色 Prompt、可配置轮数闭环和版本状态 | 动手前通读 |
| [02_info_layers_and_tools.md](doc/02_info_layers_and_tools.md) | 目标画像、角色信息分发、跨平台边界及工具职责 | 实现硬件采集和模型输入前 |
| [03_search_and_test_rules.md](doc/03_search_and_test_rules.md) | 算法探索、回退标准、测试计时和简洁产物 | 实现评测与搜索前 |
| [04_dev_stack.md](doc/04_dev_stack.md) | 工具选型、按需引入顺序和代码组织 | **最先看**，决定怎么写 |
| [05_role_context.md](doc/05_role_context.md) | 独立角色请求、输出契约、本地 mock 与验收样例审核 | 接入模型边界前 |
| [role_context.py](bench/role_context.py) | 角色上下文组装与可替换本地调用入口 | mock 用法与验收见 05 |
| [round_loop.py](bench/round_loop.py) | 手写 JSON 单轮/序列编排、可配置预算、接纳与路线状态联动 | 用法与验收见 03 第十节 |
| [sweep.py](bench/sweep.py) | 策略卡校验、GEMM 参数扫描与获选配置接纳 | 用法与验收见 03 第八节 |
| [accept.py](bench/accept.py) | GEMM_01 候选接纳、版本状态与提升复测 | 用法与验收见 03 |
| [route_state.py](bench/route_state.py) | 按 workload 维护路线计数与强制换路状态 | 用法与验收见 03 第九节 |
| [hw_probe.py](scripts/hw_probe.py) | Linux ARM 硬件画像、工具链探测与角色切片 | 在目标服务器采集；用法与验收见 02 |
| [四轮 naive C++ 实测](experiments/naive_cpp_four_round_01/report.md) | 八题结果、成本、证据与计时漂移；机器数据见同目录 results.json | 查看最新验收 |
| [Conv2D 与 SDPA 四轮结果](experiments/conv2d_attention_four_round_01/report.md) | 十题的正确性、耗时、成本、best 源码与完整运行入口 | 查看本批结果 |
| [13_conv2d_attention_results_and_search_review.md](doc/13_conv2d_attention_results_and_search_review.md) | 四十轮选路、online 实现、算法覆盖与测量波动评估 | 讨论下一阶段搜索优化前 |
| [KernelBench L1 题单与试点](doc/14_kernelbench_l1_inventory_and_pilots.md) | 固定版本100题的语义、兼容性和静态资源清单；机器数据见 [JSON](doc/kernelbench_l1_inventory.json) | 查看固定静态清单；三题参考验收见适配说明 |
| [KernelBench L1 图表与冻结数据](doc/figures/kernelbench_l1/README.md) | 100题与34题优化图、PDF/PNG、来源记录和 ARM 校验清单 | 查看或复现已保留图表 |
| [11_conv2d_attention_handoff.md](doc/11_conv2d_attention_handoff.md) | 官方场景候选、待确认边界和新会话 prompt | 下一阶段开始前 |
| [12_benchmark_task_list.md](doc/12_benchmark_task_list.md) | 统一18题：GEMM/Softmax八题与已验收Conv2D/Attention各五题，逐题规格、来源、选题理由及改编 | 确认扩展题单与逐题实施前 |
| [AGENTS.md](AGENTS.md) | 项目协作、测试、版本管理和简洁输出规则 | 每次任务遵循 |

架构以 01 为准；01–04 已同步本次确认的阶段范围。旧架构文档已删除，其内容可从初始 Git 快照追溯。

## 已定死的核心决策（不改，除非翻案）

1. **评测归 harness，不归模型**：计时、正确性、历史最优维护、Ledger 全是代码；暂不启用 2σ 规则。
2. **诊断与路由归模型**：Supervisor 只看归一化摘要+旗标，病因必须引用具体数字；
   阈值只做旗标不做裁决。
3. **静态/动态分离**：硬件画像采集一次落盘，按角色切片注入；动态层只传增量。
4. **跨 agent 只走 JSON**（策略卡/指标表/骨架），禁止自然语言转述。
5. **每轮单候选**：Planner 提供一个固定计划，参数为具体整数；历史网格工具只用于旧样例回归。
6. **允许组合卡与回退换路**：首版保留起点、历史最优和当前探索版本；
   耦合改动打包验证，历史最优不被较慢或无效候选覆盖。复杂候选池和观察期机制后续增加。
7. **框架开发用开源**（LangGraph/Pydantic/Langfuse/KernelBench 格式），
   按当前小功能需要逐步引入依赖；脚本职责清楚、避免多余抽象、禁吞异常，不以行数代替正确性。
8. **迭代预算每次显式输入**：每轮完整流程（诊断→路由→规划→编码→
   单候选评测→记账），不以性能是否达标决定停不停；退卡或失败仍计入预算。
   算法方向选错时允许回退换路，存在合理替代路线时保留比较机会。

## 当前状态

**已完成**
- [x] Conv2D 与纯 SDPA 各五题 ARM 原尺寸验收，并完成每题四轮真实模型评测；结果与选路评估见上表
- [x] 架构与全部 prompt（01）
- [x] 信息分层与工具契约（02）
- [x] 搜索机制与测试规矩（03）
- [x] 开发栈选型（04）
- [x] `hw_probe.py` ARM 画像、C/C++ 与 NEON/SVE/OpenMP 编译运行探测，以及角色硬件切片，已在目标服务器验收
- [x] `bench.py` 初版代码，并补齐 GEMM_01 四形状可复现样例与 ARM 验收
- [x] 单候选统一 Harness：编译、四形状正确性、画像/源码关联及 JSONL/报告记录
- [x] 原生公平计时：同一 C++ 驱动调用 PyTorch `at::mm_out` 与 C 候选，统一预热/计时边界并校验实际线程数
- [x] 手写策略卡校验、GEMM 小网格扫描与按 workload 获选配置接纳
- [x] 手写 JSON 单轮/序列编排、显式轮数预算、真实接纳与路线版本联动，已在 ARM 验收
- [x] GEMM_01 候选接纳与历史最优维护：按形状保留起点/探索/最优版本，重新同条件比较并确认提升
- [x] 角色请求组装与本地 mock 输出校验，复用既有单轮执行（用法、验收见 05）
- [x] 本 README 中的整体流程与小步开发流程图
- [x] 补齐 prompt 预算/历史压缩规则、稳定任务命名及独立开发分支规范（文档约定）
- [x] 明确私有代码仓库及六个角色各自的 Prompt/必要输入边界（文档约定）
- [x] 将四个 GEMM workload 拆为 `GEMM_02`–`GEMM_05` 独立任务；每题独立接纳、路线状态、轮数预算和历史最优，保留旧 `GEMM_01` 四形状任务

已保存修改前的初始 Git 快照；后续工作改为每个小功能在独立开发分支推进，暂不合并 main。
已建立两端代码同步，GEMM 最小评测与 ARM 画像/角色硬件切片已在目标服务器验收。
正式 GEMM 性能比较使用原生计时协议；先前 Python 基线计时的加速比保留作历史记录，需重测后再比较。
已实现按 workload 的候选接纳与三类版本状态，以及手写策略卡与参数扫描。
画像切片已接入独立角色请求的本地 mock 链路；已实现路线计数与强制回退状态。
单轮编排已将单候选评测、真实接纳、路线状态与记账串联；轮数每次显式传入，支持手写序列与单轮续跑。
历史阶段（Supervisor 重组验收）已接入 Supervisor →（起点/换路时 P3 → Harness 绑定 → Supervisor）→ P1/P2 → Coder 的独立请求及严格输出校验；继续路线跳过括号内步骤。125 项 ARM 自动测试通过；新流程的 GEMM_02/run_04 三轮真实调用已完成，覆盖 blocked_ikj→packed_gemm 主动换路与继续路线；最终 best 0.663439 ms，相对本次起点耗时降低约 3.56%，对同期 PyTorch 为 1.045×。本轮证据见 [验收报告](experiments/supervisor_post_route_01/report.md)，旧两题结果仍作为旧顺序的历史证据。

**待办（按序）**
- [x] 项目规矩落盘到 `AGENTS.md`、同步设计文档、删除旧架构文档并建立初始 Git 快照
- [x] 建立 Mac 与远程 `CoreForge` 代码同步，确认 ARM 编译和运行环境
- [x] 修订硬件脚本的 ARM/C/C++ 能力检测并验证角色硬件切片（本地 mock 请求组装见 05）
- [x] GEMM_01 四个固定 workload 的正确性与 PyTorch 单线程对比，补齐可复现样例
- [x] 十道 Conv2D 和纯 SDPA Attention 题目通过 ARM 离线验收
- [x] GEMM_01 候选接纳、历史最优/探索版本维护与同条件提升确认
- [x] 手写策略卡、单线程 GEMM 参数扫描与获选配置接纳
- [x] 在 ARM 上验收路线计数与强制回退状态
- [x] 手写 JSON 驱动单轮闭环与可配置轮数预算，ARM 固定序列及 1/3/8 轮验收通过
- [x] 独立角色上下文组装、输出契约和本地 mock 驱动单轮闭环
- [x] 接入真实 Supervisor、Planner 与 Coder 服务，完成旧调用顺序下的算法选择、组合卡和回退换路尝试；新重组的验收见本轮报告
- [x] 跑通 `GEMM_02`–`GEMM_05` 及 `SOFTMAX_01`–`SOFTMAX_04` 每题三轮的真实模型闭环，结果见 06、08、10
- [ ] 后续再讨论复杂候选池、组合收益统计、roofline 诊断与批量任务

## 最新验收：naive C++ 八题各四轮（2026-11-18）

生产代码基于 `ab8d8fe`：C11/C++17、有限轮数与超越 PyTorch CPU 的目标、显式 naive 起点、手写候选约束及接纳记录修复均已实现。以下是冻结配置 `gpt-6.1-terra/high` 在 ARM CPU 0 单线程的正式结果，耗时单位 ms；最终 best 来自确认提升，不一定是第四轮源码。

| 任务 / run | naive ms | best ms | PyTorch ms | naive/best | PyTorch/best | 确认轮数 |
|---|---:|---:|---:|---:|---:|---:|
| GEMM_02 / run_10 | 12.698106 | 0.712583 | 0.698145 | 17.820× | 0.980× | 2/4 |
| GEMM_03 / run_04 | 64.359941 | 2.328061 | 2.133589 | 27.645× | 0.916× | 2/4 |
| GEMM_04 / run_04 | 51.195612 | 2.706390 | 2.969106 | 18.917× | 1.097× | 1/4 |
| GEMM_05 / run_04 | 5.930720 | 0.435849 | 0.449931 | 13.607× | 1.032× | 2/4 |
| SOFTMAX_01 / run_04 | 0.063338 | 0.020238 | 0.037932 | 3.130× | 1.874× | 3/4 |
| SOFTMAX_02 / run_03 | 0.124234 | 0.034475 | 0.071431 | 3.604× | 2.072× | 4/4 |
| SOFTMAX_03 / run_03 | 0.949490 | 0.272794 | 0.578843 | 3.481× | 2.122× | 3/4 |
| SOFTMAX_04† / run_03 | 63.881854 | 35.057405 | 72.310536 | 1.822× | 2.063× | 3/4 |

† SOFTMAX_04 正式运行中 PyTorch 从约 37 ms 漂移至约 72 ms，故 1.822× 是跨时段记录比值。保持正式状态不变后的九组交替补测：naive 61.751005、best 18.328798、PyTorch 36.876446 ms，即 3.369× naive、2.012× PyTorch；补测独立标注，不替换正式确认。

八题均有确认提升，六题最终测得超过 PyTorch；32 轮为 20 次确认提升、11 次未更快、1 次提升未确认。GEMM 后两轮均未再确认，Softmax 四题末轮仍有确认收益，因此不能预设增加轮数一定继续提升。实际调用 128 次，共 1,117,290 tokens；接口重试、额外 attempt 和重复阶段调用均为 0，包含两次成功的 Coder 预检修复。

参考确实是 PyTorch 2.8.0 CPU：原生驱动中的 `at::mm_out` 与 `at::softmax_out(dim=1)`；双方输出缓冲提前准备，候选内部 packing/分配计入完整调用，排除 Python 调度。候选禁止外部优化库，PyTorch 参考保留其正常 CPU 后端。详细配置、证据边界、各轮失败、调用成本、八份 best 源码及校验值见 [实测归档](experiments/naive_cpp_four_round_01/report.md) 和 [机器结果](experiments/naive_cpp_four_round_01/results.json)。

## Conv2D 与纯 SDPA Attention 的离线验收

十题均通过 ARM 原尺寸预检、五种子正确性和九组完整调用计时。两类首题用本地 mock 跑通正式闭环入口。题目规格、手写 naive 源码、复现命令和实测见 [统一评测题单](doc/12_benchmark_task_list.md#8-arm-离线验收)。

正式模型实验的 API、轮数及 task/source SHA 需要单独确认。

## Vibe coding 约定

1. **先读 04 再写代码**；架构以 01 为基础，结合本 README 已确认的阶段调整，
   逐项同步 02 的接口约定与 03 的测试协议，不直接沿用已暂缓的门槛和复杂机制。
2. 目录规划：
   ```
   src/harness/    bench.py perf_parse.py skeleton.py accept.py ledger.py sweep.py taskgen.py
   src/graph/      state.py nodes.py prompts/（按当前约定修订的 6 份 prompt）
   profiles/<target>/hw_profile.json    每个目标独立采集，环境变化后更新
   tasks/GEMM_01.json                   稳定任务名，任务文件按实现进度加入
   runs/<target>/GEMM_01/run_01/         report.md、results.jsonl、candidates/round_01.c 或 .cpp
   ```
3. **不变量**（任何改动不得违反）：harness 独占评测权；coder 不可触碰
   wrapper/编译选项/计时协议；静态画像按目标环境复用，环境变化后更新；评测路径禁 try-except 吞异常。
4. 每次只完成一个小功能，先建独立分支，在 ARM 服务器运行样例及相关回归，通过后提交当前分支，
   核对两端完整代码与分支/提交一致，并更新本文件进度；运行摘要简短易读，临时产物按需保留。

算法路线层、P1/P2/P3 新职责及后续开发顺序见 [09](doc/09_algorithm_routes_and_roadmap.md)。

单题真实模型运行与历史目录组织见 [10](doc/10_run_layout_and_route_validation.md)。KernelBench 批量实验从各批次的 `controller.py` 启动。

P1/P2 local context completion and fresh naive GEMM_02/run_05 validation: [report](experiments/planner_context_01/report.md). ARM: 130 tests passed; three real rounds completed, final best 0.926136 ms. This is a historical stage; the latest accepted state is the naive C++ batch above.

Minimal comparable perf and decision feedback: [validation](experiments/perf_decision_feedback_01/report.md). ARM 142 tests passed; naive GEMM_02/run_06 completed 3/3, final best 1.149038 ms, still slower than PyTorch and run_05. Counter evidence and confirmation magnitudes reached actual decisions, including an active third-round route switch; causal and general performance claims remain unproven.
