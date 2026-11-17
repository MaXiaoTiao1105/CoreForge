# 当前角色边界

首次/换路：Supervisor(before_route) → P3 → Harness 校验绑定 → Supervisor(after_route) → P1/P2 → Coder。继续路线：Supervisor(before_route) → P1/P2 → Coder。

同一 Supervisor 角色加载 01 的 5.1 Prompt，以 input.stage 和输出 schema 限定阶段。before_route 首次/换路的 planner、focus、route_id 为 null；继续时三个字段必须完整。after_route 只接受 planner、focus、diagnosis、evidence，禁止改变父版本、路线或再次选路。各阶段证据均核对 input.facts。

选路后请求携带绑定路线、理由、适用性、已定父源码 SHA 和原有诊断；只有 Coder 获得全文。两次 Supervisor 请求分别保存在 Supervisor.* 与 Supervisor.after_route.*，calls.jsonl 保持 role=Supervisor，通过 artifact_role 区分；用量分别计入实际成本。

route_decision 增加 before_route、after_route、p3_called、after_route_called；继续时显式记录未调用及 after_route=null。父源码快照在选路前、选路后请求和规划前核验。服务失败保留 attempt，重试从当前权威状态重新进行整轮决策，不跨 attempt 复用阶段；候选开始后仍沿用 pending 阻断与原接纳保护。Coder 上限继续跨 attempt 累计。

本地 mock 使用 `Supervisor` 和 `Supervisor.after_route` 两个响应键，模型角色仍是同一个 Supervisor。历史手写 round-input 保留原接口，旧验收记录仅描述当时行为。新实现与验证见 [本轮报告](../experiments/supervisor_post_route_01/report.md)，流程边界见 [09](09_algorithm_routes_and_roadmap.md)。

# 角色上下文组装与模型调用边界

> 当前真实模型使用文末“单候选模型迭代”契约。前面的 R1–R9、扫参网格及验收记录描述历史 mock 阶段。

## 范围与验收样例审核

目标：Supervisor → 本轮一个 P1/P2/P3 → Coder 的独立请求，经输出校验接入已有单轮执行。
本地固定响应和 OpenAI Responses provider 共用同一请求/输出边界；P4 留待多线程阶段。

编写实现前按 01–04 与现有执行接口审核以下样例。审核通过表示样例的输入、预期和责任边界明确，
不代表测试已经运行通过；执行结果在本文件末尾另记。本步审核由当前开发代理完成。

| 编号 | 样例 | 审核后的预期 |
|---|---|---|
| R1 | 相同状态分别请求 Supervisor、P1/P2/P3、Coder | 只有本角色 Prompt/输出 schema；单轮只调用选中 Planner；只有 Coder 收到父版本全文 |
| R2 | 四形状拥有不同 best/exploration 源码，下一轮重新组装 | 按 workload 传递真实版本 SHA；Coder 相同源码去重、不同源码完整保留；源码被篡改则拒绝 |
| R3 | 输入 10 轮含退卡/失败的历史与很长报错 | 最多 3 张相关完整卡；旧卡压缩聚合；失败方向与原因可追溯；不传原始计时数组/长日志；原记录不变 |
| R4 | 低参考预算、超长必要父源码 | 先压缩可选历史；语义、容差、关键状态与全文不截断；超预算标记原因，计数注明估算 |
| R5 | Supervisor 输出不存在的证据、P4、额外字段或非法换路；卡的父版本不匹配 | 在执行扫描前拒绝，接纳和轮次状态不变；保留请求/响应诊断 |
| R6 | Planner 退卡或 Coder 受阻 | 不调用后续角色/不编译，按一轮无提升记账，历史最优不变 |
| R7 | 合法 mock 输出 blocked GEMM 和参数网格 | 在 ARM 使用真实扫描/接纳；正确性与复测由原 Harness 裁决，只计一轮 |
| R8 | mock 输出编译错误或数值错误候选 | 记录真实失败，消耗一轮，保护最优；两轮无提升后第三轮必须换路 |
| R9 | 预算用尽、外部状态改变或 pending 中断 | 调用 mock 之前拒绝；沿用已有锁、状态核对与中断保护 |

测试复用标准库 unittest/mock 和现有确定性测量夹具。真实验收使用独立目录，
不覆盖之前的接纳、画像和运行产物；测量顺序执行，不并发占用计时 CPU。

## 复用来源

- Pydantic：沿用已有 Supervisor/策略卡字段及严格校验，schema 直接由模型定义生成。
- Tree-sitter Python bindings + C grammar：从已验证父源码提取循环头、数组访问和局部片段，
  不自制 C 解析器。[官方用法](https://github.com/tree-sitter/py-tree-sitter/tree/v0.23.2)。
- tiktoken：使用公开编码 `cl100k_base` 统计序列化请求，标为离线估算，
  不冒充服务端账单 token。[官方用法](https://github.com/openai/tiktoken/tree/0.9.0)。
- Prompt 直接读取 01 对应小节；硬件投影调用 `hw_probe.role_view`；执行复用 `round_loop/sweep/accept`。

## 调用契约与状态边界

`RoleRound(call)` 接受任意 `call(request) -> JSON对象或JSON字符串`，本地样例使用
`LocalMock`，真实服务使用 `OpenAIResponses`（官方 OpenAI SDK Responses API）。每次重新组装请求，响应必须经 Pydantic 校验；不把其他角色 Prompt、
测试 fixture、整份文档或源码路径当作模型输入。固定 Prompt 直接来自 01，无第二套拷贝。

- Supervisor 沿用原决策字段，增加 `diagnosis` 与 `evidence=[{fact,value}]`；证据必须精确匹配
  请求的 `input.facts`。这是可校验的引用，不对自然语言诊断作事实保证。
- Planner 复用现有策略/退卡契约，并核对选中的 Planner 和父版本。
- Coder 返回 `{status:"ok",language:"c",source,changes}` 或 `{status:"blocked",reason}`；
  当前编译入口只支持 C，语言边界在 schema 中明确。网格仍归 Planner，Coder 不能覆盖编译参数或评测配置。
  fixture 中的 `source_file` 是本地载入便利字段，调用前转为源码；模型输出契约不接受此字段。
- 各形状父版本可能不同：`parent_versions` 按 workload 保存 SHA，`sources` 按 SHA 去重保留全文。
  P1/P2 receive the complete entry function and lexical dependencies (helpers, macros, file-scope declarations and headers), with source line numbers. The first eight array expressions are a navigation summary; all pointer/intrinsic, packing and workspace logic remains in local_context.
  Conditional definitions are retained without evaluating preprocessing. Parse errors produce partial with recovered complete functions; an unrecovered entry produces unknown. External/indirect calls, aliasing and runtime internal strides are not proven.

- 历史按 Planner/当前路线筛选，最近最多三张相关卡；旧记录按方向/结果/失败原因聚合，
  并限制为最多 8 个 older history groups，超出部分只保留计数和首末轮次。
  超过参考预算时压缩最近卡的可选字段，保留改动、退卡原因、结果及关键状态；必要内容仍超预算则标记。
  预算计数包含本角色 Prompt、schema 和结构化输入，不含记录预算本身的元数据。
- 请求附实测最优的正确性、误差、候选/PyTorch 中位数、加速比；最近轮次另带各配置有效测量摘要和
  最多 500 字符的去重失败原因。原始计时数组及长日志保留在原扫描记录，不进入请求。
- 实测最优若有 perf 诊断，会以 `facts[<workload>.best.perf]` 传递给角色；字段为结构化事件计数，
  采集失败明确为 `unknown`。单配置首测和接纳复测采集候选与 PyTorch 的诊断样本；历史多配置扫描不逐配置采 perf，
  避免把性能诊断开销乘到整个参数网格。
- Coder 在正式评测前完成编译、原型、动态符号及单种子真实 workload 正确性预检；失败最多修复一次。
  正式运行中候选失败另允许修复一次，修复后重新完整预检与正式评测；同一轮最多三次 Coder 调用。
  无效代码记 compile/abi/correctness/runtime_invalid，不与 Planner 主动 declined 或 Coder blocked 混淆。
  修复请求只保留失败版本全文、当前固定计划及结构化反馈，父版本以 SHA 溯源；所有调用分别保存 usage。

- mock 不返回实际 provider token。记录 `cl100k_base` 输入/输出估算、本地调用耗时、单轮估算总量及
  是否超过 10k 参考值；真实 provider 另外记录服务返回的 input/output/total token、模型、响应 ID 和调用耗时。
  参考预算是软限额，不截断必要源码，也不改变本次显式轮数预算。

整段请求生成到执行均位于原接纳/运行写锁内。非法输出、证据不匹配、非法换路在扫描前拒绝，
不消耗轮数；Planner 退卡、Coder 受阻与真实候选失败各消耗一轮。前两者不编译，后者仍由 Harness
记录真实失败；最优只由原接纳模块更新。provider 调用失败保留 `provider_failed` attempt，
不提交轮次或接纳状态，重试时创建新的 attempt。
达到预算、外部修改接纳状态或有 pending 中断时，在调用 mock 之前拒绝。

## 真实 provider 配置与运行

真实调用只从环境变量读取凭据，不把 API key 写入请求、响应、报告或 Git。模型默认为
`gpt-5.6-sol`，推理强度默认为 `high`；本次服务的 endpoint 和 actor header 可这样配置：

```bash
export CORE_FORGE_OPENAI_BASE_URL='https://43.164.191.81/v1'
export CORE_FORGE_OPENAI_API_KEY='从安全凭据注入，不写入仓库'
export CORE_FORGE_OPENAI_MODEL='gpt-5.6-sol'
export CORE_FORGE_OPENAI_REASONING_EFFORT='high'
export CORE_FORGE_OPENAI_ACTOR_AUTHORIZATION='local-image-extension'
export CORE_FORGE_OPENAI_TIMEOUT='600'
```

在已初始化的 ARM 接纳目录上运行一轮真实闭环：

```bash
python3 bench/round_loop.py --provider openai --round-budget 1 \
  --state-dir runs/armv8_sve_codex/GEMM_01/admission_01 \
  --run-dir runs/armv8_sve_codex/GEMM_01/loop_openai_01 \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0
```

当前四个代表性 GEMM workload 也提供了独立任务编号：`GEMM_02`（`square_256`）、
`GEMM_03`（`decode_1x4096`）、`GEMM_04`（`tall_1024x256`）和 `GEMM_05`
（`tail_257x319x127`）。每个任务文件只有一个 workload；通过 `--task tasks/GEMM_0X.py`
传入后，接纳目录、路线状态和运行目录只记录该题，`--round-budget 3` 表示该题的三轮预算。
旧 `GEMM_01` 文件及其四形状验收目录继续按原契约使用。

每个角色目录同时保存实际请求、模型输出和 `calls.jsonl`；真实 usage 写入调用记录和
`status.json`。provider 在角色输出可校验前失败时，保存 `provider_failed` 诊断并不提交轮次或接纳状态；
重新运行会创建新的 attempt。退卡或 Coder blocked 仍沿用既有规则，作为已处理轮次记账且不进入扫描。

## 运行与产物

先按 03 第六节建立相同画像/CPU 的四形状接纳起点，再运行一次 mock：

```bash
# 离线 ARM 环境需预置 tiktoken 官方编码缓存，并设置其目录。
export TIKTOKEN_CACHE_DIR=/tmp/coreforge-role-wheels/token-cache
python3 bench/round_loop.py --mock-responses tasks/GEMM_01_mock.json --round-budget 1 \
  --state-dir runs/armv8_sve_codex/GEMM_01/admission_01 \
  --run-dir runs/armv8_sve_codex/GEMM_01/loop_mock_01 \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0
```

样例证据固定 `remaining_rounds=1`，对应上述预算；其他预算/续跑需要提供匹配当前事实的 fixture。
每次 mock 命令只执行一轮，预算大于一时可继续调用同一运行目录；不会自动重复同一固定响应直到预算耗尽。

运行目录增加 `requests_round_01/attempt_01/`，包含调用到的角色的 `*.request.json`、
`*.response.json`、`calls.jsonl` 和 `status.json`。拒绝后再次调用递增 attempt，保留原诊断；
`state.json` 仍是轮次权威记录，成功轮次通过 `role_requests` 指向请求目录，报告也提供链接。
仅有拒绝请求、尚无 state.json 的目录可重新尝试；不得把拒绝请求当作已执行轮次。

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 tests/verify_role_context.py \
  --run-dir runs/armv8_sve_codex/GEMM_01/run_17 --cores 0
```

离线时可在 Mac 下载 Python 3.9/aarch64 官方 wheel 到临时目录，传至 ARM 后使用
`pip install --user --no-index --find-links=... -r requirements.txt`；编码资源也仅缓存于目标环境。
Tree-sitter 0.23.2 与 C grammar 0.23.4 已明确配对；grammar 0.23.6 使用 ABI 15，不适配此 binding。

## 本步验证记录

样例审核结论：R1–R9 通过，已明确区分固定模型响应、可控计时与真实 ARM 测量。
`tests/test_role_context.py` 的 12 项测试覆盖角色隔离、P1/P2/P3 选择、不同父源码与续跑刷新、
历史裁剪、预算超额保护、证据/契约校验、退卡/受阻、候选失败与强制换路，以及调用前状态保护。

2026-11-14，`armv8_sve_codex`：75 项自动测试通过（原有 63 项 + 新增 12 项），
目标 Python 3.9.9，Tree-sitter 0.23.2、C grammar 0.23.4、tiktoken 0.9.0。
真实 ARM 样例与调用产物保存在 `runs/armv8_sve_codex/GEMM_01/run_17/`，最终验收结果另记如下。

首轮请求离线输入估算为 Supervisor 2574、P2 3151、Coder 3228 token；前两者超出参考值并有明确标记，
没有通过截断必要任务、版本、容差或源码强行达标。此记录只验证请求边界与预算可观测性，不代表真实模型调用用量。

真实验收通过：

- 首轮双配置扫描四个 workload，角色调用仅为 Supervisor/P2/Coder；父版本与接纳起点逐形状一致，
  正确性、原生计时和两次提升确认仍由既有 Harness 执行。
- 下一轮退卡只调用 Supervisor/P2，父版本/最优引用已刷新；随后真实编译失败和数值失败均只计一轮，
  保护此前最优并触发两轮无提升后的强制换路。
- 非法继续旧路线和虚构证据均在扫描前拒绝，接纳/轮次状态不变；合法换路与 Coder 受阻完成记账。
- 固定序列共完成六轮（预算为 8，未宣称预算耗尽）；独立预算 1 样例按时停止，再次调用在角色请求前拒绝。
  未留下候选共享库或驱动二进制。报告位于 `run_17/loop/report.md`，命令与输出位于 `run_17/commands.log`。

本步完成本地 mock 的接口与执行验收，并接入真实 OpenAI Responses provider；真实服务的实际 token/延迟和模型优化质量必须在目标 ARM 环境的独立运行目录中另行验证。


## 单候选模型迭代（当前入口）

真实 provider 的 Planner 使用 `parameters: {CF_NAME: integer}`，每项只有一个值，可为空。
Coder 接收该固定计划，Harness 复用历史扫描执行器但只物化一个配置；旧 `parameter_grid` 的手写/mock
样例保留供回归，不是当前真实模型的搜索契约。每轮重新选计划，明确传入 round-budget，多轮构成搜索。
Planner 仅获得出发源码摘要、带 source_sha256 的对应 perf、任务/容差、相关硬件、Supervisor 重点及简短历史。
不传 facts、全局版本表、测量耗时、正确性结果、连续失败计数与轮次预算；这些归 Supervisor/Harness。
父版本可选 best/start/exploration，诊断不能把 best 的 perf 错套到 exploration 上。
修复请求还必须附首次失败源码；初始 Coder 与修复分别保存 usage，不覆盖累计用量。


## 有效候选与两阶段修复（2026-11-15）

预检日志在角色请求目录的 `preflight_NN/` 中持久化，记录模板及物化源码、逐阶段命令和耗时。
正式评测后的修复产物使用 `round_NN_runtime_repair/`，保留首次失败目录；最终裁决由 loop/state.json 记账。
一次运行修复覆盖首轮正式候选评测失败，以及单 workload 接纳复测中候选自身失败且 best 正常的情况。
基线/驱动/环境错误以及 best 复测失败仍为 measurement_failed，不把这些问题交给 Coder。
修复不能改变计划、轮次预算或评测配置，正确但未提速不触发修复。

当前 Planner 历史仅含机制、参数和计数，不传 outcome 或原始 failure；效果与正确性裁决由 Supervisor 保留。
调用记录区分 provider 返回状态与输出契约校验状态，SDK 自动重试为零；重启 attempt 与两阶段修复分别计数。
轮次成本汇总包含本轮所有已保存 attempt 的调用、token 估算、已知实际 usage 与未知用量调用数。
Harness 记录逐子进程耗时及总耗时；inclusive 区间不可与其子阶段重复相加。
诊断脚本及原始诊断材料统一位于 Git 忽略的 `experiments/local/`；正式样例与结果摘要进入版本管理。

## P1/P2 local context and tensor contract (2026-11-17)

Task modules provide TENSOR_SHAPES. Each external buffer has per-workload shape and contiguous row-major stride in elements, float32 dtype, item size, read/write access, broadcast/transpose flags and task-contract provenance. Missing shape contracts yield unknown shape/stride. These facts do not describe packed buffers or workspace; internal facts require the supplied implementation.

P1/P2 share the local implementation needed to understand the kernel, with separate role prompts. Only Coder receives the sources full-source field. Tree-sitter extraction is lexical, not preprocessing or dataflow analysis. Required logic is preserved beyond the soft input budget; offline estimates and provider usage are reported separately. See [validation](../experiments/planner_context_01/report.md).

## Region diagnostics and public decision basis

Current perf diagnostics use a separate fixed region after warmup, three batches of eight calls. Per-call counts/ranges, scheduling quality, scope, source SHA and matching context govern diagnostic comparisons; legacy totals are unknown. Supervisor additionally receives actual confirmation magnitudes and descriptive sample dispersion. Global times, correctness decisions and route counters remain excluded from P1/P2/P3.

Real successful decisions/plans provide structured basis with validated references into the current request, a testable hypothesis, prediction, one competing alternative, comparative reason, prior assessment and unknowns. A reference is traceability, not proof of reasoning. Counter changes and timing acceptance remain distinct from causal support. The next existing role call assesses prior hypotheses; no extra reflection model call is added. Legacy mocks remain compatible. [Validation and current real-run status](../experiments/perf_decision_feedback_01/report.md).
