# CoreForge 项目协作规则

## 协作与实施

1. 每次提出具体方案或开始新任务前，用不超过三句话说明目标、动作、交付，等待用户确认。普通知识问答直接回答。
2. 用户确认后连续完成约定范围；只有目标或范围实质变化时重新对齐。
3. 一次只推进一个边界清楚的小功能，先明确验收样例，再实现、测试，通过后提交 Git。不要一次铺开整个系统。
4. 复用现有代码和成熟工具，按需引入依赖；保持代码、文件、日志简单清楚，不增加无关功能或抽象。
5. 完成时简述改动、验证结果和未完成项，不把设计完成写成实现完成。

## 开发、运行与版本

- Mac 项目目录：`/Users/fzy/Desktop/CoreForge`，用于开发与文档维护。
- 实际编译、算子测试与性能运行：`armv8_sve_codex`。
- 远程目录：`/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge`。
- 本项目唯一指定的代码托管仓库：`https://github.com/MaXiaoTiao1105/CoreForge.git`（私有），本仓库的 `origin` 指向这里；可使用同一仓库的 SSH 地址 `git@github.com:MaXiaoTiao1105/CoreForge.git` 认证，不更改全局 Git 配置。
- 每个新功能先创建独立的 `codex/<功能名>` 分支，再修改文件；文档任务也在独立分支完成，不直接提交 main。
- 下一功能分支从包含前序已验收成果的最新开发分支创建，保持累计完整代码；不每次从落后的 main 重新开始。
- 每步先同步当前分支的待测试代码，在远程完成样例及相关回归，通过后提交 Git，两端同步相同分支和提交并核对工作区。
- 同步或推送完整代码与提交历史，不只传零散补丁；检查通过并提交后，将当前功能分支推送至上述仓库，保留前序开发分支，不直接推送 main，不强制覆盖远端历史。
- 小功能验收后保留在开发分支，整个项目完成并得到用户最终确认后再合并 main；此前不自动合并。不重写已有 main 提交。
- 文档修改做内容一致性与格式检查；初始代码快照不代表原型已验收。
- 同步代码、文档和可复现样例；运行日志、硬件画像、测试数据及编译产物按目标环境独立保存。
- `/Users/fzy/Desktop/CoreForge` 与 `/Users/fzy/.codex/worktrees/independent-gemm-workloads/CoreForge` 必须同步到同一最新功能提交。Desktop 保持 detached HEAD，指定 worktree 保持当前功能分支，代码更新、依赖入口和可运行文件树在两处同步核对后，才视为本地交付完成。提交功能分支前先同步并核对这两个目录，远程仓库分支必须指向同一提交。
- 不覆盖远程已有内容，不提交凭据、大型数据或临时产物。
- 正式运行使用 `runs/<目标环境>/<任务编号>/run_01/`、`run_02/` 等目录。每次运行自含 `start/`、`admission/`、`loop/`，不得跨运行共享可变接纳状态。单题入口为 `bench/run_task.py`，L1 全量入口为 `bench/controller.py`，轮数显式输入。后续运行递增编号，保留既有内容。
- 历史整理仅调整目录与可执行引用；候选源码和模型原始请求/响应保持原样，迁移前元数据与映射保存在目标环境独立的实验目录。

## Worktree 与分支占用

- Git worktree 共享同一个 `.git` 元数据；同一分支只能在一个 worktree 中 checkout。
- `/Users/fzy/Desktop/CoreForge` 保持 detached HEAD，用于查看、文档同步和版本核对；不要在这里 checkout 当前开发分支。
- `/Users/fzy/.codex/worktrees/independent-gemm-workloads/CoreForge` 是指定开发 worktree，功能实现、测试和提交都在这里进行。
- 开始新功能前，在指定开发 worktree 从最新已验收提交创建独立的 `codex/<功能名>` 分支：
  `git switch -c codex/<功能名> <已验收提交>`。
- 功能提交并推送后，如果暂时不开始下一项功能，将开发 worktree 切回 detached HEAD 以释放分支：
  `git switch --detach HEAD`。
- 创建或切换分支前先运行 `git worktree list` 核对分支占用；不要使用 `git worktree prune` 处理仍然存在且正在使用的 worktree。

## 当前实现约定

- 架构依据为 `doc/01_architecture_and_prompts.md`。早期开发文档见 Mac 的 `experiments/local/archive/module_layout_01/doc/` 和归档前提交 `dfcd4b4`。
- 输入为算子类型、完整 workload、允许误差；线程数、固定随机种子及轮数预算是运行配置；轮数每次显式输入，不能在程序中固定为 8。
- 任务使用稳定的算子名称加编号：`GEMM_01`、`CONV2D_01`、`ATTENTION_01`；不使用日期、时间或随机串作任务名。编号绑定明确 workload 与容差，跨平台保持一致。
- 当前 Coder 支持 C11 与 C++17；运行由 start 的 .c/.cpp 后缀固定语言和编译上下文，C++ 入口保留 extern "C" ABI。算法家族/路线由 P3 选择并经 Harness 绑定，P1/P2 与 Coder 在固定路线内优化；可按实测目标能力使用 NEON/SVE 等指令。评测接口、编译配置和计时协议由 Harness 管理。
- 每个目标环境独立采集硬件画像，并按角色注入模型上下文；不能以 Mac 或其他平台的画像代替目标服务器画像。
- 防止 prompt 膨胀：每次调用按角色重新组装必要上下文，不累积完整对话；只给相关硬件切片、压缩后的相关历史，只有 Coder 获取出发版本全文。预算与压缩细则见归档文档 02，实际实现时验证。
- 每个模型只接收自己的角色 Prompt 和必要的结构化输入；不把六份角色 Prompt、整份设计文档或本 AGENTS.md 一并传给各角色。每次调用仅加载该角色的 Prompt；起点或换路先独立调用 P3，再调用本轮选中的 P1/P2；P4 暂不启用。角色请求清单见归档文档 02，角色 Prompt 见 01。
- 首版保留算法选路、组合卡、起点/历史最优/探索版本和回退换路。
- 无效候选不接纳；同一路线连续两轮无确认提升，下一轮必须回退换路。每轮失败或退卡也消耗预算。
- 以 PyTorch CPU 为参考，匹配线程配置与 CPU 资源；先单线程再多线程。暂不启用 roofline 目标、roofline 多线程门槛和 2σ 规则。
- 默认提供易读的 `report.md`、机器记录 `results.jsonl` 和候选源码；临时产物清理，完整调试日志按需保留。

## 真实模型与诊断约束

- Coder 首次候选必须经过编译、符号、原型及最小正确性预检；预检失败最多修复一次。通过预检后，正式运行中的候选失败另允许修复一次，并重新完整预检和评测；本轮合计最多三次 Coder 调用，不重置计划或轮数。修复仍失败记对应 invalid，不与主动 declined 混淆。
- Architector start 的接纳目标是可编译、ABI/资源检查通过并完成正确性与计时证据。候选可以慢于 PyTorch CPU，性能较差不阻止 start 冻结，后续搜索负责优化。start 候选执行使用显式总评测预算作为硬上限，不能用参考耗时推导的性能等待上限提前拒绝候选。
- 编译反馈只传阶段、命令、截断 stderr、源码 SHA-256 和相关 ACLE 签名切片；完整编译日志保存在运行目录，不能把整份工具链文档塞进模型上下文。
- perf 只作为可降级的结构化诊断证据。权限不足、计数器不可用或命令缺失必须记录为 `unknown`，不能改变正确性、计时或接纳结论；实际采集结果需进入需要性能判断的角色请求。

## 本地实验与诊断约束

- 凡是仅用于试验、测试或诊断且不涉及主流程变更的材料，都放在各自的 `experiments/local/<实验名>/` 目录。范围包括实验代码、测试脚本、候选源码、中间方案和文档、日志及结果。目录内材料不加入 Git 暂存区、不提交、不推送，也不得混入正式 `runs/` 产物或覆盖既有验收结果。
- 实际运行的实验在该目录的 `report.md` 中记录实验目的、输入、运行命令和预期判据。如果实验发现主流程需要修复，修复代码及正式回归测试仍进入独立的 `codex/<功能名>` 分支。
- 诊断实验的本地处理、编译和 ARM 评测命令按可独立复现的阶段执行，每条最多 10 秒。超时记录具体阶段和实际耗时。
- 真实模型请求单独设置有限的等待上限。根据同模型、同角色成功请求的完整响应耗时分布设置，样本不足时参考相近工作流。启动前记录上限，每次请求记录实际耗时和超时阶段。

## 单候选迭代

- 真实模型每轮一个具体计划、一份候选源码；Planner 的 parameters 每项为一个固定整数，不输出搜索网格。历史扫参工具仅用于旧样例回归。
- Planner 不接收全局最优计时、正确性结果或换路计数；接收任务/容差、角色硬件、出发源码片段及其绑定的 perf、优化重点、简短尝试摘要，以及明确的总/当前/剩余轮数和超越 PyTorch CPU 的总体目标。Supervisor 与 Harness 保留完整裁决信息。
- 历史最优源码以不可变快照保留，并可作为后续优化的起点；新候选实测确认更好后才更新最优引用。

## 最新验收与下一阶段（2026-11-18）

- 生产代码基于 ab8d8fe，已实现 GEMM/Softmax 的 C11/C++17、有限预算目标、手写候选约束及接纳记录修复。八题各四轮 naive C++ 实测已完成，8/8 相对 naive 确认提升，6/8 最终测得超过 PyTorch CPU。原件可在 Mac 归档和 Git 提交 `0e59b38` 中查阅。[实测归档](https://github.com/MaXiaoTiao1105/CoreForge/blob/0e59b3819a4e960b9502b463af8fc634742791ce/experiments/naive_cpp_four_round_01/report.md)
- 历史 GEMM 和 Softmax 的朴素起点分别为已归档的 `gemm_naive.cpp` 和 `softmax_naive.cpp`。绝不能把历史 run_01/start 或 best 称作 naive。后续新算子也先展示朴素源码与验收样例，经用户确认后冻结 task/source SHA，再启动付费实验。编译器正常优化不影响源码结构为 naive 的定义。
- 候选算子和向量数学必须手写；禁止调用 BLAS/oneDNN/ACL/SLEEF/SVML 等外部优化库、动态加载外部实现或外部执行。基础标准内存工具、标量数学函数及 NEON/SVE intrinsics 允许。限制针对候选；PyTorch CPU 参考保留正常优化后端。Harness 自身加载候选共享对象不属于候选调用外部库。
- 本批实际 128 次调用、1,117,290 tokens，接口重试/重复阶段/额外 attempt 为 0，另有两次限额内成功 Coder 修复。SOFTMAX_04 有时段漂移，正式结果与独立补测必须分列，不能静默替换原结果或修改旧状态。
- CONV2D_01–05、ATTENTION_01–05 已按归档文档 `12_benchmark_task_list.md` 通过 ARM 原尺寸离线验收。本批 Conv2D run_01、Attention run_02 已在冻结 task/source SHA 后完成各四轮正式运行，选路评估见归档文档 `13_conv2d_attention_results_and_search_review.md`。下一批付费运行仍需确认 task/source SHA、API 及显式轮数。[实测归档](https://github.com/MaXiaoTiao1105/CoreForge/blob/0e59b3819a4e960b9502b463af8fc634742791ce/experiments/conv2d_attention_four_round_01/report.md)
- 经用户授权的正式结果摘要和不可变 best 源码可单独归档提交。不得借文档任务启动新付费运行、扩大算子实现范围或合并 main。

## ROW_SCALE_01 起点试点（2026-11-19）

- L1/12 已接入 Architector 起点构造接口；无需 naive 源码，角色自主选路并生成一份 C++17 源码，冻结后交给 Supervisor；算法名不采用有限白名单。
- 本次完成接口与 mock 验收、原尺寸参考预测量，未生成真实起点或启动付费调用；真实运行的模型/API、预算及配置仍需单独确认。
- 只对 ROW_SCALE_01 启用新起点流程，详细输入、有限修复、资源/时间预算、冻结与成本记账见归档文档 `16_architector_row_scale_start.md`；其他任务保留既有流程。

## KernelBench L1 全题 CPU 评测（2026-11-19）

- 固定提交的 100 道 L1 已保存原题、清单 SHA 和统一 CPU typed ABI；可用 `bench/run_task.py --kernelbench-problem N --stage ...` 分阶段执行。
- Architector 请求与候选 handoff 已泛化到 100 道 L1；算法路线采用开放描述，不维护有限白名单。`architector-request` 只构造请求，`architector-evaluate` 才调用 provider 并交给统一 Harness。
- `workflow` 入口把 Architector、Supervisor、P1/P2、Coder 和 Harness 放在同一 run 状态中；真实模型调用前必须使用显式 `round-budget` 与目标资源配置。
- semantic smoke 与 original 原尺寸严格分开；smoke 不能产生正式成绩。原尺寸超时/资源不足记录 blocked，不缩题、不写入性能分母。
- 参考与候选共享 native driver、线程/affinity、状态 reset、输出分配和比较协议；完整边界与 ARM 验收见归档文档 `17_kernelbench_l1_cpu_evaluation.md`。
