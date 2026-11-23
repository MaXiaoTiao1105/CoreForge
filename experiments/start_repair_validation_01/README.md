# Start repair validation 01

目的：在真实 global_out → ARM 拓扑验证有源码/诊断的起点修复、一次 repair 上限和失败产物保留；比较历史 L1/50 两臂修复行为，另用历史 L1/82 候选验证充足预算。

输入：`95b574a` 上的修复补丁；上一轮 `experiments/opening_book_l1_ab_10/candidates/L1_050_r2_{control,opening_book}.json` 与 L1/82 同名候选；目标 ARM profile。

复现脚本与原始产物保留在目标环境独立的 `experiments/local/start_repair_validation_01/`：`run_experiment.py replay` 只回放失败并校验 repair 输入，`run_experiment.py paid` 每臂最多调用一次模型，`run_budget_replay.py` 仅评测已有 L1/82 候选。API 配置由 stdin 注入，不落盘。模型请求必须在 global_out 的 bundled Python runtime 执行，ARM 串行评测；首次运行前同步同一源码与完整历史，保留 source manifest。

预期判据：编译错误回传为 compile，repair 收到完整源码及 SHA，最多一次模型修复；若仍失败，不冻结 start；资源/reference/基础设施失败不调用模型修复。只有完整正确性和原尺寸 paired timing 通过后才报告 speedup。源码选择来自失败样本，结果不能解释为 Opening Book 新起点随机 A/B 效果。

结果与公开决策证据见 [report.md](report.md)，机器摘要见 [results.json](results.json)。不提交原始请求/响应、二进制或大体积 tensor。
