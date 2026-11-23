# 起点修复与预算验证

日期：2026-11-23。基线：`95b574a`，修复分支：`codex/start-repair-validation`。

## 目的与运行边界

复用上一轮 L1/50 repeat 2 的 control 与 Opening Book 候选，检查原始错误能否从 ARM 返回 global_out，携带失败源码触发一次真实修复，并观察两臂的修复行为。此实验是失败候选的配对回放，不是重新随机生成起点的 Opening Book 效果 A/B。

实际 API 进程位于 SSH `global_out`（hostname `rtailogin`），模型 `gpt-6.1-terra/high`；编译、符号检查、正确性、计时由 SSH `armv8_sve_codex` 完成。两端使用相同隔离源码快照，完整 Git 历史 bundle 与逐文件 SHA 清单一并保留，未覆盖原 ARM checkout 的未提交修改。原始请求、响应、源码、diff 和完整 Harness 日志保存在目标环境 `experiments/local/start_repair_validation_01/`，本地副本同名。

两臂都使用原尺寸、CPU 0 单线程、64 GiB 内存上限、每 attempt 1200 秒总上限、180 秒子步骤上限、9 组计时采样。首份候选为历史响应回放，不收费；每臂最多一次付费 repair，没有第三次候选，没有 Supervisor/P3/SCRS 调用。

## 修正内容与验证

- repair 请求现在包含原候选全文、SHA-256、语言、路线以及截断失败诊断。
- provider 调用前就持久化请求，响应在评测前持久化；即使最终失败，也保留两个 attempt 的源码、响应、失败与关联 run。
- worker 在 `except` 内复制异常 stage，修复异常变量离开作用域后丢失的问题。
- Harness 绑定实际失败侧：reference 失败、候选运行/正确性失败、资源阻断与总预算耗尽分开记录，防止误修参考端或环境问题。
- 本地起点评测与远程起点一致启用 slow-valid-start 规则。候选较慢不阻止冻结，仍受显式总预算限制。
- 三端均通过 44 项相关回归；ARM 零付费回放复现两种编译错误，并确认完整源码/SHA 进入 repair 请求。

验证命令：

```sh
python3 -m unittest tests.test_kernelbench_architector tests.test_start_remote_failure tests.test_kernelbench_workflow tests.test_opening_book tests.test_kernelbench_cpu
```

## 真实修复结果

| 项目 | control（无 Opening Book） | Opening Book |
|---|---|---|
| 原路线 | spatial-tile direct conv，packed weights + padded input | implicit-GEMM，8-pixel patch + packed weights |
| 修复前失败 | `svld1_gather_u32index` 名称不可用 | `svfloat32_t acc[8]` 不允许 |
| 模型公开说明 | 按编译器建议使用 overloaded gather，保留原算法 | 拆成八个命名 SVE 累加器，保留原算法 |
| 源码差异核验 | 改为 `svld1_gather_index` | 使用 `a0`–`a7`，不再创建 SVE 数组 |
| GCC 生成共享库 | 成功，exit 0 | 成功，exit 0 |
| 下一道符号检查 | 拒绝 `strcmp` | 拒绝 `strcmp` |
| 有效起点 / timing | 无 / 未进入 | 无 / 未进入 |
| 付费调用 | 1 | 1 |
| provider 耗时 | 38.71 秒 | 45.27 秒 |
| tokens | 8,108 | 10,253 |

两次调用合计 **18,361 tokens**。原始编译失败都得到修复，但两臂均未通过完整接纳，因此不能声称起点修复成功，更不能比较 kernel speedup。无 `start/frozen.json` 符合预期的失败保护。

## 对诊断与决策的分析

可观察的决策链为 ARM 编译错误 → global_out repair 请求（错误 + 源码 + 固定任务/硬件）→ 模型公开 reason/algorithm 说明 → 源码差异 → ARM GCC 与外部符号检查。这里评估的是公开说明与真实产物，不推断模型内部思维过程。

两臂都针对眼前编译错误进行了有效修改，并保留高层算法；没有依据认为 Opening Book 让此次修复更强。当前瓶颈是前一道编译失败遮蔽了后续符号失败：原始候选已含 `strcmp`，repair 请求只给出当时已暴露的编译错误，模型修复时继续保留该调用。任务的通用 handwritten policy 没有列出实际符号门禁；当前门禁却拒绝普通标准字符串函数。这是约束传递与门禁一致性问题，不能解释成算法本身不可行。

后续应先对齐标准 scalar utility 的允许范围，并把实际边界告知生成/修复角色；不应不断付费重试逐个发现隐藏约束。本实验未放宽符号检查、未手工修改模型候选，也没有追加付费修复。

门禁顺序也解释了本次现象：源码策略 → GCC 编译 → 外部符号检查 → ABI/运行 → reference/候选正确性 → paired timing。原候选停在 GCC，因而没有 `strcmp` 符号检查结果；repair 改正 GCC 后才显露该限制。此次依据编译错误继续同路线是可解释的局部修复，但公开 reason 中“误差应满足 tolerance”的预期尚未经过正确性阶段验证，不能写成事实。

## L1/82：原尺寸预算回放（零新增 API）

另外复用历史 L1/82 repeat 2 的两份源码，没有重生成、没有修改源码，使用同一新 Harness 和两臂相同的 1200 秒/180 秒预算串行回放。上次这两份候选在 300 秒预算下受阻；这次两份均完整通过 7 组正确性检查（5 original + 1 robustness + 1 timing seed）、9 组 candidate/reference 配对计时，并得到 comparable PMU。

| 指标 | control | Opening Book |
|---|---:|---:|
| 完整 ARM 评测耗时 | 408.68 秒 | 419.68 秒 |
| 候选 median | 412.244 ms | 409.343 ms |
| 同轮 reference median | 1662.872 ms | 1779.848 ms |
| reference/candidate speedup | 4.0337× | 4.3481× |
| 新 API 调用 | 0 | 0 |

这支持“大题不能按不足的短预算直接判失败”的判断。两次完整评测耗时均超过旧 300 秒预算；但旧运行使用的 Harness 版本也不同，本回放不构成只改变预算的严格因果 A/B。

两臂候选绝对耗时只相差约 0.7%，reference median 则相差约 7.0%。因此不能把 speedup 从 4.03× 到 4.35× 的差异直接解释为 Opening Book 的收益。它们是两份既有候选各一次测量，不是重复采样的新起点 A/B。

## 交付结论

起点 repair 的数据闭环、一次调用上限、失败保护和完整日志通过了真实验证；两份 L1/50 修复都通过 GCC，但因当前符号约束仍未得到有效起点。L1/82 两份旧候选在充足预算下形成了有效起点与 timing。下一步应先统一标准工具函数政策及其角色输入，再决定是否做新的付费 A/B；不能继续将隐藏门禁逐个转化为付费修复。
