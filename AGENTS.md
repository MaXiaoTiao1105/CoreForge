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
- 不覆盖远程已有内容，不提交凭据、大型数据或临时产物。
- 正式运行统一保存为 `runs/<目标环境>/<任务编号>/run_01/`、`run_02/` 等；每次运行自含 `start/`、`admission/`、`loop/`，不得跨运行共享可变接纳状态。完整入口为 `bench/run_task.py`，轮数显式输入；后续运行递增编号，保留既有内容。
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

- 架构依据：`doc/01_architecture_and_prompts.md`；接口与画像见 02，测试与回退见 03，工具选型见 04。
- 输入为算子类型、完整 workload、允许误差；线程数、固定随机种子及轮数预算是运行配置；轮数每次显式输入，不能在程序中固定为 8。
- 任务使用稳定的算子名称加编号：`GEMM_01`、`CONV2D_01`、`ATTENTION_01`；不使用日期、时间或随机串作任务名。编号绑定明确 workload 与容差，跨平台保持一致。
- 当前 Coder 支持 C11 与 C++17；运行由 start 的 .c/.cpp 后缀固定语言和编译上下文，C++ 入口保留 extern "C" ABI。算法家族/路线由 P3 选择并经 Harness 绑定，P1/P2 与 Coder 在固定路线内优化；可按实测目标能力使用 NEON/SVE 等指令。评测接口、编译配置和计时协议由 Harness 管理。
- 每个目标环境独立采集硬件画像，并按角色注入模型上下文；不能以 Mac 或其他平台的画像代替目标服务器画像。
- 防止 prompt 膨胀：每次调用按角色重新组装必要上下文，不累积完整对话；只给相关硬件切片、压缩后的相关历史，只有 Coder 获取出发版本全文。预算与压缩细则统一见 02，实际实现时验证。
- 每个模型只接收自己的角色 Prompt 和必要的结构化输入；不把六份角色 Prompt、整份设计文档或本 AGENTS.md 一并传给各角色。每次调用仅加载该角色的 Prompt；起点或换路先独立调用 P3，再调用本轮选中的 P1/P2；P4 暂不启用。角色请求清单见 02，角色 Prompt 见 01。
- 首版保留算法选路、组合卡、起点/历史最优/探索版本和回退换路。
- 无效候选不接纳；同一路线连续两轮无确认提升，下一轮必须回退换路。每轮失败或退卡也消耗预算。
- 以 PyTorch CPU 为参考，匹配线程配置与 CPU 资源；先单线程再多线程。暂不启用 roofline 目标、roofline 多线程门槛和 2σ 规则。
- 默认提供易读的 `report.md`、机器记录 `results.jsonl` 和候选源码；临时产物清理，完整调试日志按需保留。

## 真实模型与诊断约束

- Coder 首次候选必须经过编译、符号、原型及最小正确性预检；预检失败最多修复一次。通过预检后，正式运行中的候选失败另允许修复一次，并重新完整预检和评测；本轮合计最多三次 Coder 调用，不重置计划或轮数。修复仍失败记对应 invalid，不与主动 declined 混淆。
- 编译反馈只传阶段、命令、截断 stderr、源码 SHA-256 和相关 ACLE 签名切片；完整编译日志保存在运行目录，不能把整份工具链文档塞进模型上下文。
- perf 只作为可降级的结构化诊断证据。权限不足、计数器不可用或命令缺失必须记录为 `unknown`，不能改变正确性、计时或接纳结论；实际采集结果需进入需要性能判断的角色请求。

## 诊断实验约束

- 针对模型调用、候选生成、评测异常或性能异常的定位实验，必须在独立的
  `experiments/<实验名>/` 目录中进行，不得混入正式 `runs/` 产物或覆盖既有验收结果。
- 每个实验目录必须说明实验目的、输入、运行命令和预期判据，并保存 `report.md`；若产生修复，
  修复代码仍进入独立 `codex/<功能名>` 分支并补充对应测试。
- 单个实验命令的运行时间上限为 10 秒；需要 ARM、模型服务或长时间评测的流程必须拆成多个可独立复现的短实验，
  超过上限时记录为阻断证据，不得让用户等待未设上限的命令。

## 单候选迭代

- 真实模型每轮一个具体计划、一份候选源码；Planner 的 parameters 每项为一个固定整数，不输出搜索网格。历史扫参工具仅用于旧样例回归。
- Planner 不接收全局最优计时、正确性结果或换路计数；接收任务/容差、角色硬件、出发源码片段及其绑定的 perf、优化重点、简短尝试摘要，以及明确的总/当前/剩余轮数和超越 PyTorch CPU 的总体目标。Supervisor 与 Harness 保留完整裁决信息。
- 历史最优源码以不可变快照保留，并可作为后续优化的起点；新候选实测确认更好后才更新最优引用。

## Handwritten naive-start validation (2026-11-18)

- Candidate kernels must be handwritten; no external optimized operator or vector-math libraries, dynamic loading or external execution. Standard scalar C/C++ utilities/math and NEON/SVE intrinsics are allowed; PyTorch remains Harness reference only.
- The next eight-task C++ batch starts only from candidates/gemm_naive.cpp or candidates/softmax_naive.cpp, never a historical run start/best. Freeze and verify task/source SHA before a paid call.
- Show naive sources and validation examples to the user for confirmation before starting the paid four-round batch.
