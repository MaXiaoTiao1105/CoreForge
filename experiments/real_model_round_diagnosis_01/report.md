# Real model round diagnosis report

## 结论

这次 ARM 结果不是扫描器把一个配置重复测试后误报。保存的结果包含 16 个参数配置、4 个 workload，合计 64 条结果；64 条全部在 `compile` 阶段失败，没有任何一条进入 correctness 或 timing。参数 materialization 实验生成了 4 个不同的源码哈希，说明扫描参数确实生效。

候选源码的直接静态检查发现 9 处 `svmla_f32(` 调用、0 处 `svmla_f32_x(` 调用。ARM 编译器报错为把返回 `int` 的形式赋给 `svfloat32_t`，因此根因是 Coder 生成的 SVE intrinsic API 用法错误；不是 provider 把源码截断、不是扫参复制错误，也不是 Harness 把所有配置误判失败。模型确实可能犯这种错误，因为模型只看到角色上下文和接口约束，不会自动获得编译器类型检查结果；Coder 输出在进入 ARM 前没有本地 ARM 编译反馈。

## Token 诊断

`token_growth.py` 在不调用模型服务的合成历史上复现了请求增长：

| 历史轮数 | P2 输入估算 | Coder 输入估算 | older groups |
|---:|---:|---:|---:|
| 0 | 2793 | 2916 | 0 |
| 3 | 3078 | 3120 | 0 |
| 10 | 3680 | 3596 | 7 |
| 20（修复前） | 4540 | 4276 | 17 |
| 20（修复后） | 3704 | 3620 | 8 |

增长来自 `history_view` 的 older groups 没有硬上限；最近 3 张卡虽然有界，但每个新方向都会增加一个 older group。完整请求源码和必要任务信息仍然保留，旧历史现在最多保留 8 个摘要组，超出部分只记录计数和首末轮次。

## 修复

修复位于 `bench/role_context.py`：增加 `MAX_OLDER_HISTORY = 8`，对 older history 做有界压缩；新增单元测试覆盖 20 个不同历史方向。实验约束已写入 `AGENTS.md`，要求诊断实验使用独立目录、保存报告，并限制单个实验命令在 10 秒内完成。

## 运行证据

- `candidate_static_check.py`：0.07 秒。
- `scan_materialization.py`：0.69 秒，4 个配置、4 个不同源码哈希。
- `arm_result_summary.py`：0.06 秒，16 配置、64 结果、64 compile failures。
- `token_growth.py`：1.23 秒，修复后 older groups 固定为 8。

ARM 原始结果快照保存在 `artifacts/arm_results.jsonl`；模型候选源码保存在 `artifacts/Coder.source.c`。
