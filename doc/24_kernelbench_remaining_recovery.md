# KernelBench 剩余题目恢复（2026-11-28）

## 原因与修复

`l1_remaining_63_sequence_02` 共发生 66 次模型调用，未完成任何正式四轮成绩。64 个任务在远程 Harness 入口失败：新建 ARM source 快照没有部署 `profiles/armv8_sve_codex/hw_profile.json`。L1/36 则在 Architector 阶段被阻断：原题清单已有默认 `eps=1e-5`，但发给模型的统一 contract 漏掉了 `model_constructor_bound_arguments`。

本次把冻结清单中的构造器绑定参数纳入 contract；原题、输入尺寸、容差和原生 ABI 不变。远程 workflow 在首次模型调用前执行实际协调端到 ARM 的 preflight，验证本机测量画像、两端画像 ID、完整任务契约、输入源码 SHA、原生 driver 身份和输入磁盘容量。缺失或不一致时立即拒绝，preflight 不编译候选、不分配原尺寸张量，也不调用模型。远程评测中的 Harness/driver 故障直接向批次上报，避免当作普通无效候选后继续调用模型。

## 验证

Mac 与 ARM 均通过 49 项相关回归：`test_start_remote_failure.py` 9 项、`test_kernelbench_cpu.py` 14 项、`test_kernelbench_architector.py` 8 项、`test_kernelbench_workflow.py` 18 项。

65 道待测题逐题通过真实的 global_out → ARM preflight，画像 ID 一致，原题与契约匹配，未调用模型。另在 ARM 人为指定缺失画像，确认立即拒绝。L1/36 实例化原始 Model 验证 `eps=1e-5`，并核对准备阶段 ABI 的 `config.model.eps`；独立 semantic smoke 的 eager/native 参考输出误差为零。smoke 不作为正式成绩。诊断命令逐条限制在 10 秒内，记录位于 `experiments/local/kernelbench_remaining_recovery_01/`。

## 新批次与边界

用户已授权检查通过后恢复付费实验。新批次 `l1_remaining_63_sequence_03` 保存独立源码快照、原尺寸 task/source SHA、实测画像、原生 driver 身份、协议和 preflight 记录，按以下顺序串行：

1. Conv2D 失败题 75、81。
2. 16 道 Conv1D/Conv3D 与 L1/97 attention。
3. 剩余 46 道算子。

共 65 题；Architector + Opening Book，gpt-6.1-terra/high，每题 4 轮、3 组配对计时，ARM CPU80、单线程、256 GiB 地址空间上限、单候选总上限 14400 秒、子进程上限 1800 秒。候选失败仍按原有有限修复规则处理。2000 次批次调用硬上限仅覆盖这些固定轮次及其有限修复，不增加题目或轮次；基础设施或 provider 故障立即停止整批。

旧批次及失败记录保留，新运行不静默替换旧结果。上述验证说明基础设施与契约阻断已解除；各新候选的正确性和性能由原尺寸 Harness 实测判定。
