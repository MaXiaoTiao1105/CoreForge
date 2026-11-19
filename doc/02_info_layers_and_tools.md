> ROW_SCALE_01 新起点试点：Architector 自主设计起点、开放算法名、参考实测预算、冻结后绑定路线交给 Supervisor；角色模板和已实现边界见 [16](16_architector_row_scale_start.md)。其他任务沿用本页既有流程。

> 当前真实模型入口已改为每轮一个固定计划（parameters 整数映射）、一个候选。
> Two-stage scheduling, P1/P2 context and minimal comparable perf / decision feedback are implemented. ARM 142 tests and GEMM_02/run_06 results: [validation](../experiments/perf_decision_feedback_01/report.md). Full causal diagnosis and later roadmap capabilities remain pending.
> 下文扫参网格描述保留早期实现背景；当前 Planner 不传全局计时/正确性/搜索状态，
> 只传任务/容差、相关硬件、出发源码片段及绑定的 perf、优化重点和简短尝试摘要。详见 05。

# 信息分层、目标硬件与工具接口

本文约定目标硬件如何进入模型上下文，并支持后续跨平台验证。实现按 README 的进度逐步接入。

## 一、信息分层

| 层 | 内容 | 保存方式 |
|---|---|---|
| 目标环境 | 硬件能力、C/C++ 工具链、固定编译配置、PyTorch 版本/后端信息 | 每个目标环境一份画像 |
| 任务 | 算子类型、完整 workload、rtol/atol；固定种子、线程数、显式输入的轮数预算等运行配置 | 随运行记录保存 |
| 动态 | 策略、父版本、路线、候选状态、正确性、耗时、加速比、回退计数 | 每轮追加 results.jsonl |

任务标识使用 `GEMM_01`、`CONV2D_01`、`ATTENTION_01` 等稳定编号，绑定具体 workload 与容差。
同一任务跨平台保持相同标识；新 workload 按算子递增编号。日期、时间和随机串不作任务名。

画像采集自实际运行机器；Mac 开发环境不能代替 `armv8_sve_codex`。
同一目标环境复用画像；硬件、系统、工具链或相关运行配置变化后更新画像。
运行中改变的线程数、CPU 集等配置仍要单独记录，不能仅依赖静态画像。

## 二、硬件脚本需要提供什么

画像字段应覆盖以下内容；不能检测的字段明确为未知，并记录原因，不以默认值冒充实测：

- 环境身份：目标名称、采集时间、系统/架构、画像标识，用于将运行结果关联到正确环境。
- CPU：型号、物理/逻辑核信息、进程可用 CPU 集、NUMA、缓存容量及缓存行大小。
- ISA：目标实际支持的 NEON、SVE 等能力；SVE 可用时记录可检测的向量长度及其检测上下文，未知则标注未知。
- 工具链：C/C++ 编译器、版本、已验证的编译能力、固定编译参数和 OpenMP 可用性。
- 参考环境：PyTorch 版本、构建/后端信息；线程和亲和性配置随每次运行另记。

现有 `scripts/hw_probe.py` 已实现 Linux ARM 采集，并在 `armv8_sve_codex` 验证；系统支持标志与固定编译配置下的编译运行结果分开保存，不能将前者等同于后者。
带宽和峰值标定可以后续接入，不是首版工作流的前置条件；理论值与实测值必须区分。

## 三、哪些模型拿到哪些硬件信息

Harness 从画像生成结构化切片，主动放入每次相关模型调用的输入；仅把画像存盘或只在工作流首次调用时提供，都不算完成信息交付。

| 角色 | 必需切片 | 用途 |
|---|---|---|
| Supervisor | 目标身份、架构、关键 ISA、可用 CPU 资源、当前线程配置 | 判断路线是否适合平台，决定继续还是换路 |
| P1 路线内计算 | 架构、相关 ISA、缓存/内存约束、可用实现能力 | 优化固定路线内计算、归约和数值方法 |
| P2 访存 | 缓存容量/缓存行、NUMA、可用的内存相关测量 | 选择布局、packing、分块及参数候选 |
| P3 算法路线 | ISA、缓存/NUMA、工具链及编译能力 | 比较算法家族、路线和适用条件 |
| P4 并行 | 可用 CPU 集、核数、SMT/NUMA、线程配置 | 规划资源范围内的并行策略 |
| Coder | 目标架构、可用 ISA、向量长度信息、对齐约束、C/C++ 工具链及固定编译参数 | 生成能在目标机器编译运行的代码 |

组合策略可额外附带所需的其他切片。每份切片携带画像标识；未检测能力不能被当作可用能力。
静态切片控制大小，不随轮数追加重复历史；它仍消耗模型输入 token，不能记为零成本。
不向模型传完整 lscpu 或 perf 原文，动态结果只传相关摘要与增量。

### 每个角色的模型请求

一次请求由“当前角色自己的 Prompt + 该角色输出契约 + 结构化任务/硬件/动态输入”组成，各部分只出现一次。
共同约束仅选取当前职责需要的部分并入本角色 Prompt，不额外附上整份全局说明。
01 中六个角色小节是独立模板来源，不作为一份大 Prompt 广播。模型间传的是决策、策略与结果 JSON，不是彼此的角色指令。

| 角色 | 加载的唯一角色 Prompt（01 小节） | 必要任务与动态输入 | 硬件输入 |
|---|---|---|---|
| Supervisor | 5.1 Supervisor | 任务名及语义/workload摘要、容差与线程配置；已有正确性/计时/加速比；版本标识/算法/布局摘要；相关压缩历史、连续无提升计数、剩余轮数 | 平台摘要与资源限制 |
| P1 | 5.2 固定路线内计算优化 | 任务完整语义、workload和容差；本轮重点/出发版本；当前算法/布局与循环骨架；相关算法尝试及测量 | 计算相关切片 |
| P2 | 5.3 访存与布局 | shape/dtype/外部布局及必要算子语义/容差；本轮重点/出发版本；当前算法/布局、stride/读写集和必要局部代码；相关测量与布局尝试 | 缓存、缓存行、NUMA及已采集内存测量 |
| P3 | 5.4 算法家族与路线选择 | 任务结构/workload/容差、候选家族/路线及适用条件、父版本及绑定 perf、当前/排除路线；只在起点或换路调用 | ISA、缓存/NUMA、编译能力 |
| P4 | 5.5 并行与调参 | 任务语义/workload/容差；本轮重点/出发版本；算法/布局、并行区读写集及必要片段；已有线程扩展与一致性测量 | CPU集、核数、NUMA及线程配置 |
| Coder | 5.0 Coder | 任务完整语义/workload/容差、固定接口；本轮策略卡及参数网格；选定出发版本的完整源码；相关错误摘要 | 目标 ISA/向量能力、对齐约束、C/C++ 工具链与固定编译配置 |

- Supervisor 不接收源码全文；Planner 不接收所有候选源码；Coder 不接收全部历史、其他未采用策略或其他角色 Prompt。
- 每次调用只加载该角色 Prompt；起点/换路时先独立调用 P3，再调用本轮选中的 P1/P2。组合策略仅扩展主责角色所需数据切片。
- 需要输出 schema 时只附本角色的契约；模型看不到其他角色的输出契约全文。
- 未采集的 perf/编译诊断等字段标注未知或省略并说明，不能为凑输入清单而编造；必要数据缺失时明确退卡或受阻。
- 后续上下文组装验收要核对角色模板选择、必需字段、其他角色指令未混入及 token 用量；本地 mock 请求已实现隔离并按 05 验收；OpenAI Responses provider 已接入，真实 ARM 服务调用仍需独立验收。

### 第一步两阶段请求

| 决策阶段 | 输入 | 输出 | 边界 |
|---|---|---|---|
| Supervisor：选路前 | 现有任务、平台、版本与实测摘要、路线历史、无提升次数、预算 | 出发版本、首次/换路或继续；继续时同时给出 P1/P2 和重点 | 首次/换路时暂不确定 Planner 与路线内重点 |
| P3：选路 | 任务结构、候选算法家族/路线及适用条件、相关硬件、已定出发版本及绑定 perf、排除路线 | 路线选择、理由、适用性 | 不接收全局最优计时、正确性裁决或换路计数 |
| Supervisor：选路后 | 原有诊断所需摘要、已定出发版本、经 Harness 绑定的路线、P3 理由与适用性 | P1 或 P2、本轮优化重点 | 不改变出发版本或绑定路线；继续原路线时省略此次调用 |
| P1/P2、Coder | 沿用原有职责输入，使用选路后确定的 Planner/重点及绑定路线 | 固定计划、一份候选源码 | Planner 仅接收相关片段及 perf；完整出发源码只给 Coder |

各阶段仍各自组装必要输入，不转发整份前一角色请求或完整对话。Supervisor 两阶段使用同一角色按阶段约束输出；schema 与 Prompt 已按阶段联动：before_route 使用 Decision，after_route 使用仅允许 Planner/重点/诊断/证据的 Dispatch。新增决策调用需计入 token/耗时，但不增加候选轮数或 Coder 修复额度。

### 控制 prompt 膨胀

完整事实保存在磁盘，模型每次只接收完成当前职责所需的视图；上下文投影不修改原始记录。

1. **每次重新组装**：使用对应角色的固定 Prompt、任务必要字段、硬件切片和本轮增量；不拼接完整多轮对话，不把上轮整个 prompt 再作为本轮输入。
2. **按角色裁剪**：Supervisor 看测量摘要、版本/路线状态及相关历史；Planner 看相关循环骨架、必要内层片段及本层证据；只有 Coder 获取本轮出发版本全文，不附所有候选源码。
3. **有界历史**：最近最多 3 张相关策略卡可保留全文，仍受角色预算约束；更早相关记录压成一行，包含方向、结果及失败原因。同类提案至少 3 次可聚合计数与结果范围，必要时再取相关原记录。
4. **保留关键状态**：目标能力与未知项、任务语义/容差、历史最优、父版本、路线连续无提升计数、必须换路标志及相关已否方向不能因压缩丢失。原始计时样本和完整日志留在磁盘。
5. **去重**：同一字段在一次请求里只放一处；任务卡、硬件切片和策略卡不重复粘贴公共信息。每次调用仍带所需硬件字段，不能只给画像文件路径或标识让模型猜内容。
6. **超预算先精简**：发送前统计可用 tokenizer 的输入 token；先移除重复项、无关历史和原始报错，保留相关错误摘要。不能静默截断源码、语义、容差或关键状态；必要内容仍超预算时记录原因及实际用量。

| 角色 | 参考输入预算 | 内容边界 |
|---|---|---|
| Supervisor | 约 1.5k token | 摘要、平台切片、版本和路线状态 |
| 本轮 Planner | 约 2k token | 相关任务/硬件、骨架或必要片段、相关历史 |
| Coder | 约 4–6k token | 必要任务/硬件、出发源码、本轮策略及相关报错 |

上述是含固定 Prompt 在内的输入参考预算，不是要求机械截断的硬限额。
每次调用分别记录实际输入/输出 token 和耗时；单轮总消耗（输入加输出）参考 <10k，超出时标记并定位来源，不替代本次轮数预算的停止规则。
模型或 provider 的计数不可用时明确标注估算/未知，不将估算冒充实际用量。
本地 mock 上下文构建与验收见 05。真实 provider 返回的 token/耗时写入调用记录；实际模型优化质量仍需目标 ARM 运行验证。

## 四、跨平台规则

1. 新目标独立采集画像；任务语义、workload、容差保持可比，记录各自线程与 CPU 资源。
2. 各目标使用自己的工具链重新编译和运行，不能复用另一平台的二进制、性能成绩或历史最优状态。
3. 源码和策略可以迁移作候选，但必须重新通过正确性与性能评测；不支持的专用指令实现记录为不兼容。
4. 每个结果关联目标画像、代码提交、候选源码和运行配置；跨平台结果分别报告。
5. 当前仅在 `armv8_sve_codex` 正式运行；本节定义扩展边界，不提前实现其他平台适配。

## 五、工具职责

| 工具 | 输入 → 输出 | 当前阶段 |
|---|---|---|
| hw_probe.py | 目标环境 → 硬件/工具链画像与角色硬件切片 | ARM 实测通过；已复用于本地 mock 角色请求 |
| bench.py / run_gemm.py | 候选与任务 → 正确性、耗时、加速比或失败原因 | GEMM 四形状原生 ATen/候选统一计时、画像与源码关联已实现；策略记录与 mock 调用已由上层关联 |
| taskgen.py | 三类算子及 workload → 标准任务与输入生成 | 随最小样例逐步实现 |
| bench/sweep.py | 策略卡与 C 模板 → 网格结果与各 workload 获选配置接纳 | GEMM 单线程小网格已实现，已接入校验后的本地 mock 输出 |
| bench/accept.py | 实测结果与版本状态 → 接纳、同条件复测及最优更新 | 已实现 GEMM_01 三类版本；路线计数与必须换路标志由 route_state.py 维护，round_loop.py 接入真实扫描/接纳结果 |
| round_loop.py | 手写输入或本地 mock → 扫描、接纳、路线结果与预算 | mock 每次一轮，手写支持序列；轮数显式输入 |
| role_context.py | 角色 Prompt/任务/硬件/状态 → 独立请求与输出校验 | 本地 mock 与 OpenAI Responses provider 已实现 |
| ledger.py | 策略、画像标识、版本关系和结果 → 结构化记录与易读报告 | 随闭环接入 |
| skeleton.py | C/C++ 源码 → 相关循环结构、stride/读写摘要 | 按模型上下文需要接入 |
| bench/perf_harness.py | perf stat 输出 → 结构化事件指标 | 可降级诊断，不阻塞正确性与接纳 |

跨模型输出采用 JSON，由 Pydantic 校验。字段细节在对应小功能实现前明确，避免将此表误认为已存在完整 schema。

## 六、已实现的 ARM 画像与切片

在目标服务器的项目根目录运行，沿用已有 PyTorch 环境：

```bash
python3 scripts/hw_probe.py --target armv8_sve_codex \
  -o profiles/armv8_sve_codex/hw_profile.json \
  --roles-out profiles/armv8_sve_codex/role_views.json
python3 -m unittest discover -s tests -v
```

`--roles-out` 可省略；`--threads` 默认为 1，`--cores` 可传当前 CPU 集（如 `0-3`），
省略时取采集进程的实际亲和性。旧参数 `--skip-calibration` 保留兼容；本版默认不做带宽或峰值标定。
采集在临时目录编译运行探测程序，退出时清理；画像与检查用切片保存在目标环境的忽略目录，不提交 Git。
相同输出路径再次采集会刷新画像，旧结果应保留其原画像快照或另存文件，不能仅引用被覆盖的路径。

画像包括目标身份、UTC 采集时间及 SHA-256 快照标识、系统、CPU 拓扑、进程可用 CPU 集、NUMA、
一个可用 CPU 的缓存容量/缓存行/共享范围、ARM ISA、工具链、PyTorch 构建信息及未知项原因。
物理核数和在线逻辑 CPU 数是整机值，实际运行资源以 `available_cpus` 为准。
缓存来自明确标注的 `cache_cpu`，不把整机缓存汇总当作每核容量。

- `isa.*.os_supported` 来自 `/proc/cpuinfo` 各 CPU 特征的交集；缺失数据为 `null`。
- NEON/SVE 的 `compile_run` 独立验证现有 Harness 的固定参数下能否编译和运行；SVE2 当前只记录系统支持标志。
- SVE 长度由子进程的 `PR_SVE_GET_VL` 与 `svcntb` 交叉验证，单位为字节；这是继承采集进程设置后的当前长度，不是硬件最大长度，也不能约束其他线程。
- C/C++ 分别使用 gcc/g++，标准为 C11/C++17；固定参数与现有 `bench.py` 一致，测试检查二者不漂移。
  OpenMP 额外使用 `-fopenmp` 编译并实际运行两线程小程序；探测成功不改变 Harness 的编译配置。
- 编译失败、运行失败和超时均保存阶段及简短原因，缺失编译器为未知，不以缺少报错文本判定成功。
  未声明额外 ABI 对齐要求时不虚构对齐保证。

`role_view(profile, role, threads=..., available_cpus=...)` 返回独立的硬件 JSON 切片：
调用者每次显式传入实际线程配置和 CPU 集，函数检查其不超出画像资源范围；资源变化应重新采集。
各切片携带同一画像标识，保留未知项原因，不携带完整系统命令输出或 PyTorch 构建原文；
运行 CPU 集用 `cpu_list` 范围字符串与 `cpu_count` 表示，避免数百个 CPU 编号撑大角色输入。
Supervisor/P4 获取核数、SMT 与 NUMA 等资源信息，P1/P2/P3 获取缓存与 NUMA，P1/P3/Coder 获取工具链，
Supervisor/P1/P3/Coder 获取 ISA，Coder 另获取对齐约束。
组合卡可按需补入其他切片的数据。角色 Prompt、任务、历史与预算的本地请求组装见 05；本步不自动判定组合卡需要额外的哪些硬件字段，必要信息缺失须退卡或受阻。

本步验收（2026-11-13）：

- 在 `armv8_sve_codex` 与 lscpu/sysfs/进程亲和性交叉核对，得到 640 个在线逻辑 CPU、320 个物理核、8 个 NUMA 节点。
- NEON/SVE、gcc/g++ 基础程序与 OpenMP 探测均编译运行通过；当前 SVE 长度为 32 字节；PyTorch 为 `2.8.0+cpu`。
  lscpu 未提供型号名，因此 `cpu.model` 为未知，保留 CPU implementer/part 等识别字段，不猜测产品名。
- 6 项自动测试通过，覆盖固定参数一致性、缺失编译器、命令失败/超时、真实 C/C++ 编译与运行失败、
  不支持/未知 ISA 的处理、角色字段边界与运行资源校验。
- 单个 CPU 上重跑 GEMM 四形状、每形状五组正确性输入及独立计时，均通过；
  回归报告保存在目标服务器 `runs/armv8_sve_codex/GEMM_01/run_02/report.md`。
  这些耗时只作原有评测回归记录，本步不引入加速门槛，也未修改计时协议。

算法路线层的新调用顺序、固定路线字段与后续计划见 [09](09_algorithm_routes_and_roadmap.md)。

## Comparable perf evidence and result feedback

Perf collection now has an independent region mode: setup/warmup excluded, fixed operator-call count, event scheduling quality and per-call summaries. The scope retains loop/call/control-boundary overhead and full internal conversion/allocation cost. Diagnostic comparison requires matching collection context and source binding. Raw batches stay target-local. Unavailable evidence is unknown; no new admission threshold, roofline or 2-sigma gate.

Supervisor receives confirmation magnitudes/dispersion. Planners receive bound diagnostic/hypothesis feedback without global adjudication. Actual public rationale references are checked against each request, while causal validity requires substantive assessment. [Validation](../experiments/perf_decision_feedback_01/report.md).
