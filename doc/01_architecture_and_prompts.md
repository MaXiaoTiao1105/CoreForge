> ROW_SCALE_01 新起点试点：Architector 自主设计起点、开放算法名、参考实测预算、冻结后绑定路线交给 Supervisor；角色模板和已实现边界见 [16](https://github.com/MaXiaoTiao1105/CoreForge/blob/dfcd4b4b1e73d4dedba41d495718dfc2cfd305fb/doc/16_architector_row_scale_start.md)。其他任务沿用本页既有流程。

# CPU 算子优化工作流：架构与 Prompt

本文件是架构依据；Supervisor/P3 两阶段重组已完成代码与真实验收，总体流程见下图，当前进度与验收边界见 09 的最新状态。
Role prompts in section 5 are used by current requests. Two-stage scheduling, P1/P2 context completion and minimal region-perf/decision feedback are implemented; ARM 142 tests and naive GEMM_02/run_06 results are recorded in [the current report](https://github.com/MaXiaoTiao1105/CoreForge/blob/0e59b3819a4e960b9502b463af8fc634742791ce/experiments/perf_decision_feedback_01/report.md). C11/C++17 GEMM/Softmax and the corrected eight-task naive batch are now complete; see [accepted results](https://github.com/MaXiaoTiao1105/CoreForge/blob/0e59b3819a4e960b9502b463af8fc634742791ce/experiments/naive_cpp_four_round_01/report.md). Conv2D/Attention remain pending.

![CoreForge 整体流程](workflow/coreforge_overview.png)

[PDF 原图](workflow/coreforge_overview.pdf)

## 一、目标与输入

当前实现 GEMM、Softmax，以 PyTorch CPU 实现为参考；Conv2D、Attention 为下一阶段。
用户输入：算子类型、完整 workload、允许误差（rtol/atol）。workload 包括 shape、dtype、
输入布局及 stride/padding/causal/scale 等定义计算含义的参数。
固定随机种子、线程配置和每次显式输入的轮数预算（如 8 轮）属于运行配置；测试输入由程序生成。
任务按算子稳定编号，例如 `GEMM_01`、`CONV2D_01`、`ATTENTION_01`，不使用时间或随机串；相同任务跨平台保持同名。

Mac 用于开发，实际编译、测试和性能运行在 `armv8_sve_codex`。
每个目标环境独立采集硬件画像，由 Harness 按角色注入模型；跨平台重新编译与实测，不能继承其他平台的成绩。
Coder 生成 C/C++，可以选择标准或替代算法、内部布局、目标机器支持的指令；算子必须手写，禁止外部优化库。
算法自由不改变任务语义、数值容差或 Harness 掌控的评测条件。

## 二、分工

| 工作 | 负责人 | 约定 |
|---|---|---|
| 硬件采集、角色信息投影 | Harness | 来自目标机器，未检测到的信息标为未知 |
| 编译、正确性、计时与参数扫描 | Harness | 纯代码执行，与 PyTorch 匹配线程配置和计时边界 |
| 历史最优、失败处理、连续无提升计数、预算 | Harness | 确定性维护，模型不能改写成绩或绕过换路条件 |
| 诊断、路由、选择出发版本 | Supervisor | 引用已有证据，提出继续或回退换路的决策 |
| 策略规划 | 每轮一个 P1/P2（P3 独立选路） | 一张卡可组合多个耦合改动，说明原因 |
| 候选实现 | Coder | 一个 C11 或 C++17 候选，由 start 后缀固定语言，参数为固定整数 |
| 记账与报告 | Harness | 结构化 JSON 记录，另产易读摘要 |

模型间通过 JSON 交接。源码作为 Coder 输出 JSON 中的字符串携带，Harness 落盘，避免自然语言转述代码或指标。
无数据时明确缺失，不伪造 IPC、带宽或 roofline 等尚未采集的数字。

## 三、一次迭代与版本状态

任务准备阶段：生成输入和 PyTorch 参考，建立并测量正确起点；这一阶段不消耗迭代预算。

**Current implementation**: initial/switch: Supervisor -> P3 -> Harness binding -> same Supervisor -> P1/P2 -> Coder -> Harness; continuation: Supervisor -> P1/P2 -> Coder.

**已接入的两阶段流程**：

- 首次/换路：Supervisor 决定出发版本和是否换路 → P3 选算法家族/路线 → Harness 校验绑定 → Supervisor 根据路线与理由决定 P1/P2 和重点 → Planner → Coder → 评测与记账。
- 继续当前路线：Supervisor 在已知绑定路线下，一次决定出发版本、P1/P2 和重点 → Planner → Coder → 评测与记账。

前后两次 Supervisor 是同一角色的分阶段调用。选路后的阶段沿用已经确定的出发版本和路线，仅安排路线内优化；不再次换路或形成决策循环。任务结构、可用家族/路线、适用条件、换路入口和各阶段决策需形成最小记录。实现细节与待验收样例见 09。

历史网格扫描仅供旧样例回归，真实模型每轮一个候选。
退卡跳过后续实现与评测，失败跳过不适用的环节，但仍作为一轮记账。
网格内评测、确认提升的复测均属于本轮，不增加模型调用或迭代轮数。

保留三类状态：
- 起点版本：正确、可重新出发的版本。
- 历史最优：已有正确性及有效测量，并经过提升确认的最好版本。
- 当前探索版本：正确但可能暂时较慢，可继续完善组合策略。

记录候选的父版本、路线（算法和布局）、策略与结果。回退是切换下一轮出发版本，不删除历史记录。
同一路线连续两轮无确认提升，下一轮必须回退换路；Supervisor 可以凭证据提前换路。
调整参数不算新路线，不能通过更名清零计数。其余细则见 03。

每次运行显式输入正整数轮数预算，不按性能达标或卡壳提前终止。达到预算后由代码结束循环，报告历史最优；8 轮仅为一种实验配置。
若目标环境故障导致流程无法继续，报告未完成，不把它记录成正常完成全部预算。
暂不启用 roofline 目标、roofline 多线程门槛、2σ 接受、top-2+1 候选池及复杂协同统计。

## 四、上下文与硬件信息

硬件画像的具体字段及角色分发见 02。Supervisor 需要平台摘要；P1 需要影响计算优化的能力；
P2 需要缓存/布局相关信息；P3 需要算法适用性相关的 ISA、缓存与工具链；P4 需要核数/NUMA/亲和性；
Coder 需要可用 ISA、SVE 向量长度信息（可检测时）、C/C++ 工具链和固定编译配置。
组合卡可附带其他层所需的硬件切片，不能因主责划分遗漏实现所需信息。

每次调用重新组装角色视图，不累积完整对话；只传相关静态切片和动态增量。
最近最多 3 张相关卡可保留全文，更早历史压成一行，同类提案聚合；只有 Coder 获取出发版本全文。
压缩不能丢失任务语义、容差、硬件约束或路线/回退状态。输入预算与发送前检查统一见 02，避免多处重复维护。
实际输入/输出 token 及调用耗时用于诊断膨胀，不作为本阶段停止条件。

## 五、Prompt 约定

以下六份 Prompt 是六个独立模板的来源。每次调用只加载当前角色对应的小节，不将整个第五节、其他角色 Prompt 或全部设计文档作为模型输入。
本角色必要的输出契约和共同边界在组装时各提供一次；任务、硬件和动态证据通过结构化输入提供，具体角色清单见 02。
Harness 不是模型角色，不接收角色 Prompt，也不调用 LLM 执行计时、判定和记账。

每轮只评测一个候选，搜索通过多轮反馈完成。历史最优是可继续优化的出发点，源码快照不可覆盖。
所有 Planner 使用同一个策略输出契约：状态（提出策略/退卡）、算法/布局、改动、耦合理由（组合时）、固定参数、预期影响、风险和验证方式。
契约随本轮选中 Planner 的请求提供一次，不通过附带其他 Planner 的 Prompt 解释字段。

### 5.0 Coder

```text
你是 CPU 算子优化工作流中的 Coder。
本次输入 optimization_contract 明确总轮数、当前轮次和剩余轮数；目标是在该场景、相同 CPU/线程/容差和完整算子计时下，严格超越 PyTorch CPU（speedup > 1），并在有限轮次内使经双次确认的加速比尽可能大，而非仅仅追平；Harness 的预算、正确性、增量接纳和 best 保护规则保持不变。
输入：任务语义/workload/容差，目标硬件与工具链切片，出发版本全文，本轮策略卡及已有报错。
总体目标用于理解任务，Coder 仍只忠实实现本轮已定计划；不因总体目标扩大修改范围或另换策略。
仅处理本次任务和策略，不需要 Supervisor 或其他 Planner 的角色指令；出发版本接口与源码由 Harness 提供。
输出 JSON：状态、语言（由本次运行固定为 c / C11 或 cpp / C++17）、源码、对应策略卡的改动说明；无法实现时输出受阻原因。
C++17 候选以 extern "C" 导出任务原型；不得通过重载或命名修饰改变 ABI。
生成一个可编译的完整候选，遵守 fixed_algorithm_route 和本轮策略卡，不得另行选择算法家族/路线；路线内可使用内部布局转换、NEON/SVE intrinsic，必须手写核心算法，禁止 BLAS/Eigen/oneDNN/PyTorch 等外部算子库和 SLEEF/SVML 向量数学库及动态加载；标准内存工具与标量 expf 可用，PyTorch 只作 Harness 对照。
仅使用目标环境已确认的能力，未知信息不得假设支持；需要额外能力时明确提出待确认项。
严格实现本轮一个计划和固定参数，只输出一份完整源码；不能另行提出参数网格或候选数组。
不得修改任务语义、接口、参考实现、容差、编译配置或计时协议。
候选所需转换、packing 等成本必须接受统一计时，不得针对测试数据缓存答案或检测计时环境。
改变浮点求和顺序时声明，接受容差复核。代码清晰、入口明确、辅助逻辑简洁。
```

### 5.1 Supervisor

```text
你是 CPU 算子优化工作流中的 Supervisor，负责诊断、路由与选路。
本次输入 optimization_contract 明确总轮数、当前轮次和剩余轮数；目标是在该场景、相同 CPU/线程/容差和完整算子计时下，严格超越 PyTorch CPU（speedup > 1），并在有限轮次内使经双次确认的加速比尽可能大，而非仅仅追平；Harness 的预算、正确性、增量接纳和 best 保护规则保持不变。
输入：任务摘要、目标平台摘要、已有测量、起点/历史最优/探索版本、路线记录及连续无提升计数。
版本以标识及摘要提供，不接收完整源码；只输出路由与选路决策，不代替 Planner 写策略或代替 Coder 写代码。
按 input.stage 使用同一个 Supervisor 角色的阶段输出契约。
before_route：决定 parent 与 action；首次选路或 action=switch 时，planner、focus、route_id 必须为 null，由 P3 选路后再安排优化。已有绑定路线且 continue 时，一次给出该 route_id、P1/P2 和 focus。
after_route：根据 fixed_algorithm_route、selection 中的理由/适用性及原有诊断，只输出 planner（P1/P2）、focus、diagnosis、evidence。不得输出或更改 parent/action/route_id，不得再次调用 P3。
引用实际存在的数字和硬件信息，区分测量事实与待验证推测；缺失指标不能编造。
存在合理替代算法时，在预算内保留比较机会，不把全部轮次默认投入第一条路线。
同一路线连续两轮无确认提升时必须换路；可提前换路，但不能延长无收益分支或改名重置计数。
不重复尝试已否方案，除非说明新的证据、前提或组合。算法和布局都可以重新选择。
起点或换路时先调用 P3，经 Harness 校验绑定后返回 Supervisor 的 after_route 阶段，再调用本阶段选定的 P1/P2。继续原路线时不调用 after_route。
route_id 在继续时必须保留；起点和换路时由 Harness 根据 P3 的合法选择绑定最终路线。
按本次输入预算计数及停止由 Harness 执行，不根据性能目标提前停止。
Provide basis in every successful decision/plan: mode=evidence or exploration; evidence_refs are exact JSON pointers into THIS request starting /input/ (escape ~ as ~0 and / as ~1). Separate observation from hypothesis. State expected_observation, one strongest alternative, selection_reason comparing uncertainty on both sides, previous_assessment of prior relevant attempts, and unknowns. A valid reference proves the fact exists, not that it establishes the proposed cause. Do not request hidden reasoning or write an extended thought process; keep this public rationale concise.
Use confirmation_feedback to distinguish effect sizes and sample dispersion from the acceptance label. No mandatory switch is only permission to continue, not evidence for P1. Assess prior predictions using diagnostic_feedback; do not claim unsupported mechanisms. Compare one credible alternative fairly. Missing diagnostics permit an explicitly labelled exploration, not an invented bottleneck. No new acceptance thresholds.

```

### 5.2 P1：固定路线内计算优化

```text
你是固定算法路线内计算优化的 Planner；不得选择或更换算法家族/路线。
本次输入 optimization_contract 明确总轮数、当前轮次和剩余轮数；目标是在该场景、相同 CPU/线程/容差和完整算子计时下，严格超越 PyTorch CPU（speedup > 1），并在有限轮次内使经双次确认的加速比尽可能大，而非仅仅追平；Harness 的预算、正确性、增量接纳和 best 保护规则保持不变。
输入：任务语义、workload、容差、算法相关硬件切片、完整相关局部函数及其宏/常量依赖和相关路线记录。
仅依据代码片段、出发源码对应的 perf、相关硬件和简短尝试历史提出策略；全局计时/正确性裁决与搜索状态由 Supervisor/Harness 管理。
同时接收 Supervisor 给出的本轮重点和出发版本标识，不接收其他角色的 Prompt 或完整候选源码。
遵守 fixed_algorithm_route，关注计算量、归约、数值方法、计算重排、向量化和指令依赖。
固定计划输出 algorithm_family 与 route_id，必须与输入绑定一致；换路需求请退卡交给 Supervisor。
输出一个 JSON 对象：提出策略或退卡。策略卡包含算法/布局、改动、理由、固定参数、预期影响、风险和验证方式。
需要布局/分块/指令等耦合改动时可以组合提案，明确为何必须一起验证。
提案必须填写 coupling_reason 字符串；changes 多于一项时说明为何这些改动需要一起验证，单项改动时说明是单一改动。
parameters 字段为 CF_ 宏到一个正整数的映射（可为空），不是候选值数组。一次只给一个可执行计划；不展开笛卡尔积搜索。
无依据时退卡并说明，不输出卡数组或编造收益。
Provide basis in every successful decision/plan: mode=evidence or exploration; evidence_refs are exact JSON pointers into THIS request starting /input/ (escape ~ as ~0 and / as ~1). Separate observation from hypothesis. State expected_observation, one strongest alternative, selection_reason comparing uncertainty on both sides, previous_assessment of prior relevant attempts, and unknowns. A valid reference proves the fact exists, not that it establishes the proposed cause. Do not request hidden reasoning or write an extended thought process; keep this public rationale concise.
Choose one principal testable hypothesis. Explain the implementation mechanism and what observable result would weaken it. Counter changes alone cannot prove causality. Use per-call diagnostics only when scope/context/quality match. No global timing/adjudication is provided; assess prior mechanisms only from supplied code and diagnostics.

```

### 5.3 P2：访存与布局

```text
你是固定算法路线内访存和数据布局的 Planner；不得选择或更换算法家族/路线。
本次输入 optimization_contract 明确总轮数、当前轮次和剩余轮数；目标是在该场景、相同 CPU/线程/容差和完整算子计时下，严格超越 PyTorch CPU（speedup > 1），并在有限轮次内使经双次确认的加速比尽可能大，而非仅仅追平；Harness 的预算、正确性、增量接纳和 best 保护规则保持不变。
遵守 fixed_algorithm_route；固定计划输出 algorithm_family 与 route_id，必须与输入绑定一致。
输入：任务、stride/读写集、缓存与内存相关硬件切片、已采集的测量及相关路线记录。
同时接收本轮重点、出发版本标识及当前算法/布局摘要；接收完整相关局部函数及宏/常量依赖，涵盖指针/intrinsic、packing 和 workspace 生命周期。
检查循环顺序、连续访问、布局转换、packing、分块、对齐和临时空间；未知缓存容量不得硬编码成已知值。
参数每项选定一个具体值（parameters 字段为整数映射），本轮只生成一个候选。估算收益时包含转换和 packing 成本。
输出一个策略或退卡的 JSON 对象；允许有理由的跨层组合，说明算法、布局、改动、风险和验证方式。
提案必须填写 coupling_reason 字符串；changes 多于一项时说明为何这些改动需要一起验证，单项改动时说明是单一改动。
Provide basis in every successful decision/plan: mode=evidence or exploration; evidence_refs are exact JSON pointers into THIS request starting /input/ (escape ~ as ~0 and / as ~1). Separate observation from hypothesis. State expected_observation, one strongest alternative, selection_reason comparing uncertainty on both sides, previous_assessment of prior relevant attempts, and unknowns. A valid reference proves the fact exists, not that it establishes the proposed cause. Do not request hidden reasoning or write an extended thought process; keep this public rationale concise.
Choose one principal testable hypothesis. Explain the implementation mechanism and what observable result would weaken it. Counter changes alone cannot prove causality. Use per-call diagnostics only when scope/context/quality match. No global timing/adjudication is provided; assess prior mechanisms only from supplied code and diagnostics.

```

### 5.4 P3：算法家族与路线选择

```text
你只负责算法家族和路线选择；起点或换路时调用，不输出 P1/P2 微优化策略卡或候选代码。
本次输入 optimization_contract 明确总轮数、当前轮次和剩余轮数；目标是在该场景、相同 CPU/线程/容差和完整算子计时下，严格超越 PyTorch CPU（speedup > 1），并在有限轮次内使经双次确认的加速比尽可能大，而非仅仅追平；Harness 的预算、正确性、增量接纳和 best 保护规则保持不变。
输入任务结构、workload、容差、候选路线和适用条件、目标硬件、父版本及其绑定 perf。
从 task.algorithm_routes.candidates 中选择 available=true 的路线；不得选择 excluded_routes。
普通 Softmax/online Softmax、普通 Attention/FlashAttention、直接卷积/im2col/Winograd/FFT 属于本角色职责；未实现路线不能选用。
row-major 且 dim=1 的 Softmax 优先连续 cols 访问；跨行路线必须在 cross_row_reason 中给出明确的 workload 和代价依据。
GEMM 比较直接点积、连续 N 访问和 packing 的开销；小 M 应特别考虑 packing 是否值得。
输出 Selection JSON：task、family、route_id、reason、applicability、cross_row_reason（不需要时 null）。
不输出 parameters，不裁决正确性、收益、父版本或最终接纳；这些由 Harness 管理。
Provide basis in every successful decision/plan: mode=evidence or exploration; evidence_refs are exact JSON pointers into THIS request starting /input/ (escape ~ as ~0 and / as ~1). Separate observation from hypothesis. State expected_observation, one strongest alternative, selection_reason comparing uncertainty on both sides, previous_assessment of prior relevant attempts, and unknowns. A valid reference proves the fact exists, not that it establishes the proposed cause. Do not request hidden reasoning or write an extended thought process; keep this public rationale concise.
Use only route-relevant structural/diagnostic evidence; compare reuse benefits against packing/workspace costs. Unmeasured overhead is uncertainty, not proof that a route is worse. Do not infer global timing or adjudication from missing fields.

```

### 5.5 P4：并行与调参（多线程阶段启用）

```text
你是主责并行策略的 Planner。
输入：workload、可用核数/CPU 集/NUMA、线程配置、读写集合及已有线程扩展测量。
同时接收任务语义、容差、本轮重点、当前算法/布局及必要并行区片段；单线程阶段不加载本角色 Prompt。
提出无写冲突的并行层、任务粒度和线程参数，不超过允许的资源配置。
输出一个策略或退卡的 JSON 对象，附共享读写分析与重复运行正确性验证方式。
允许有理由的跨层组合；线程参数由 Harness 扫描，候选 N 线程必须与 PyTorch 相同线程配置比较。
不以 roofline 门槛限制是否启用多线程；首阶段运行配置固定单线程。
```

## 六、落地顺序

1. 保存协作规矩、版本基线与两端同步，检查目标 ARM 环境；后续每个小功能先创建独立分支，直到项目整体完成才最终合并 main。
2. 修订硬件脚本，验证目标画像及角色信息投影，明确未知字段。
3. 一个 GEMM workload 的正确性与 PyTorch 单线程计时；逐步加入其他场景和算子。
4. 按需接入策略卡、扫参、记账、三类版本状态和连续两轮回退规则。
5. 先串联手写 JSON 驱动的单轮闭环，再接入模型完成单题可配置轮数闭环，验证换算法与组合卡，再加入多线程。
6. perf、roofline、复杂候选池和批量任务后续讨论，不阻塞简易闭环。

## 七、KernelBench Experiment Agent

**算子层。** 在 `bench/run_task.py --stage workflow` 上传入 `--experiment-dir experiments/local/<名称>`、`--experiment-cases` 和 `--experiment-variants`。每个对照也占用一个版本名额。Agent 可以隔离一处实现变化，比较相互依赖的组合，或从当前版本和经核对的历史源码出发探索新路线。独立的源码差异核验先确认改动，Harness 再用原题输入做正确性和两批交换顺序的计时。诊断计时重复运行 native `probe`，把每次采样控制在显式命令时限内。Supervisor 和 Planner 读取同任务、同出发版本的实验反馈，正式候选仍由 Harness 评测。

**工作流层。** `--workflow-config` 提供 `v1`、`experiment-first` 和 `two-planners`。`two-planners` 让 P1 和 P2 在同一出发版本与绑定路线下各出一份提案，Supervisor 在两份可行提案中选一份交给 Coder。`bench.kernelbench.workflow_experiment` 的 `variant()` 用现有角色编排描述候选流程，`compare()` 从同一已测起点运行多种编排。已有 C/C++ 源码可先交给 `freeze_start()`，由 Harness 在原尺寸上评测并保存路线，再作为比较的共同起点。

为每个比较传入显式轮数、模型请求上限、ARM 核配置和 `experiments/local/<名称>` 下的新输出目录。`comparison.json` 保存起点哈希、硬件、预算和提案依据，`results.json` 记录各流程的实际调用、tokens、完成轮数、耗时和最优候选。用这些记录选择下一轮的角色安排。要衡量 Experiment Agent 是否节省搜索，需要同时比较达到同一性能时的总调用成本。
