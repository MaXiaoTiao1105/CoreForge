# 两阶段有效性修复与四题复跑

基准：553a66e；模型 gpt-5.6-sol，reasoning=high。保持 C11、相同四个 workload/容差/原始起点源码，每题独立三轮预算，ARM CPU 0 单线程。

预检覆盖编译、权威原型、原始共享库 gemm_f32 符号和一个固定种子的实际 workload 正确性；失败最多一次修复。通过后首轮正式候选评测失败另允许一次修复，修改后完整复检，整轮最多三次 Coder 调用。正确但未提速不修复。基线/驱动/环境错误及接纳复测 measurement_failed 不交给 Coder。

失败保留 compile_invalid、abi_invalid、correctness_invalid、runtime_invalid；Planner 主动 declined、Coder blocked 单独记账。修复请求只有失败源码全文及当前计划，父源码仅以 SHA 溯源。Planner 历史保留尝试机制与参数，Supervisor 保留效果与裁决。

ARM 已通过 88 项相关回归：60 项 Harness/接纳/路线/扫描/provider/任务定义回归，16 项角色上下文，8 项单候选契约，4 项新增有效性及双阶段修复回归（其中一个测试覆盖七个编译/ABI/数值/崩溃/超时夹具）。所有诊断命令均设 8 秒上限。未重跑不相关硬件探测；原生计时由本轮正式评测验证。

代码管理：从 553a66e 创建正式分支，不包含 30642f0 的诊断提交；既有诊断脚本/原始产物移到 Git 忽略的 experiments/local/archive，保留历史报告，不改写既有 Git 历史。Mac 旧 worktree 未提交内容先备份到忽略目录，再同步正式版本。

正式运行产物使用 runs/armv8_sve_codex/GEMM_0X/validity_repair_01/，旧 independent_01 保留。模型调用、预检明细、候选源码和逐轮成本保存于运行目录；本文件只维护结果摘要。四题 API 等待可并行，目标机编译/预检/计时/接纳均通过同一文件锁串行，不并行占用测量 CPU。

## 复跑结果

待正式运行完成后填入实际结果，不以设计或单元测试代替实测。
