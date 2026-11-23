# 门禁上下文修复与五题零付费预检

日期：2026-11-23。基线 `60133d5`，功能分支 `codex/candidate-policy-context`。

## 实现与边界

`bench/candidate_policy.py:model_contract()` 直接从实际源码/外部符号检查使用的集合生成模型契约，包含允许头文件、include 语法、禁止动态执行调用、允许的全部外部符号、ELF 版本后缀处理和 C++ runtime 前缀。生成与检查共享常量，不维护第二份人工允许列表。

契约明确指出：允许 `<cstring>` 不等于允许其中所有函数；当前不允许外部 `strcmp`、`strncmp`、`strlen`、`strstr`，可在合适处手写比较或使用允许的 `memcmp`。原有门禁没有放宽。通用 policy 中“标准工具函数均可用”的模糊描述也改为以枚举约束为准。

KernelBench Architector 初次生成与一次修复、Coder 生成与修复均携带相同 `candidate_constraints`；原有 ROW_SCALE Architector 和传统 Coder 入口同步接入。KernelBench 起点额外明确 ABI 头由 Harness 强制预包含，候选不要自行 include 该本地头。Supervisor、P1/P2、P3 不额外接收整份符号列表。Opening Book 仍只辅助 Architector 起点；P3、optimization_history、配对 timing 排序与修复次数未修改，SCRS 未接入。

## 验证结果

- Mac：68 项相关离线回归通过；系统 Python 缺少 pydantic，实际使用项目 `.venv/bin/python`。
- 实际 global_out（`rtailogin`）：相同 68 项通过；五题两臂各构造一份 initial 和一份 repair 请求，20/20 约束一致，repair 保留失败源码，只有 Opening Book 臂包含 advisory prior。
- 实际 ARM（`Altas-900-RCK-A3-4`）：上述 68 项及 6 项原有真实候选门禁回归，共 74 项通过。
- 新测试逐项核验每个公布的头文件和符号均能通过门禁，动态执行/外部优化库和未允许字符串函数仍被拒绝；请求间无可变对象污染，软 token 预算不足时不丢弃约束；100/100 L1 起点请求带约束且保留开放选路。

契约单独约 976 个估算 tokens。实际五题初始请求 control 约 3551–3780 tokens，Opening Book 约 5700–6330 tokens；三份 Opening Book 请求超过 6000 的软参考预算并被显式标记，必要约束与原 prior 均保留。估算不是 provider 实际计费，实际新增 API 调用为 0。

## ARM 旧候选预检

仅运行源码策略、GCC 编译、未定义符号与导出入口检查。这里的“通过”不代表原尺寸正确性、ABI 运行验证、计时或有效起点接纳。

| 题目 | control：历史 repeat 2 | Opening Book：历史 repeat 2 |
|---|---|---|
| L1/10：矩阵乘 | 通过 | 通过 |
| L1/40：归一化 | 通过 | 通过 |
| L1/50：Conv2D | 编译失败：`svld1_gather_u32index` 不可用 | 编译失败：SVE sizeless 类型数组 |
| L1/82：depthwise Conv2D | 通过 | 通过 |
| L1/97：attention | 通过 | 源码策略拒绝：源码含字面量 `\n`，不是换行 |

十份原始候选共 7 份通过这组静态/编译门禁。另两份历史 L1/50 真实 repair 源码均通过 GCC，仍在符号检查被 `strcmp` 拒绝；与上轮诊断一致。所有源码未手工修正、未解码二次转义，完整 SHA 和失败证据见 results.json 及原始目录。每份编译预检耗时小于 0.34 秒；单条诊断命令有显式 10 秒上限。

这证明规则传递与门禁行为一致，没有证明新模型会遵守规则，也没有产生新的 Opening Book 性能结果。

## 下一组实验建议（尚未执行）

建议仍覆盖这五题，先做每题一组 control/Opening Book 的起点对照，共 10 个起点；每个起点最多一次 repair，最多 20 次候选生成/修复调用，模型沿用 `gpt-6.1-terra/high`，API 在 global_out，评测在 ARM。两臂都启用本次修复和相同资源、种子、线程、正确性与计时协议，唯一实验变量是 Opening Book prior；不进入 Supervisor 搜索轮，不接 SCRS。

付费前先根据原尺寸参考端的资源/耗时证据冻结每题预算。L1/82 已有约 409–420 秒完整回放，不能沿用旧 300 秒上限；L1/97 单组逻辑 tensor payload 已达 8 GiB，应先验证参考端资源与时间可行性，再生成付费起点，不能缩题。资源受阻单列，不能算成算法或 Opening Book 失败。这里只提出执行协议，未进行新的长时参考端评测。

首组优先观察首次/修复后有效起点率、失败阶段、修复是否针对实际错误、路线与条件是否匹配、完整调用成本；对有效候选同时报告同轮 reference/candidate speedup 和候选绝对耗时。公开 reason/源码差异/ARM 反馈用于诊断决策，不推断模型内部思考。若有明确收益迹象再确认第二组重复；一次成对起点只能检查可行性与诊断缺口，不能宣称稳定优于 control。
