# 独立 GEMM 任务拆分实验报告

## 代码与回归

- 新增稳定任务：`GEMM_02`、`GEMM_03`、`GEMM_04`、`GEMM_05`，分别只包含一个代表性 workload。
- `GEMM_01` 原任务文件保持四个 workload，旧验收产物不迁移、不覆盖。
- Harness、接纳、策略卡和轮次报告改为读取任务编号；Coder 编译预检失败仍最多触发一次修复调用。
- ARM 目标机相关回归：45 项通过，包括角色上下文、单候选边界、扫描/接纳、轮次状态和新任务定义测试。

## ARM 起点验收

从 `GEMM_01/single_search_01/admission` 中对应形状的 best 源码复制并重新验证，四题均通过编译、正确性和计时，并分别初始化独立 admission state：

| task | workload | 起点状态 |
|---|---|---|
| `GEMM_02` | `square_256` | initialized |
| `GEMM_03` | `decode_1x4096` | initialized |
| `GEMM_04` | `tall_1024x256` | initialized |
| `GEMM_05` | `tail_257x319x127` | initialized |

## 真实 API 状态

使用 `gpt-5.6-sol`、推理强度 `high`，API 通过 ARM 的 7897 代理访问；endpoint 需要显式 `CORE_FORGE_OPENAI_VERIFY_SSL=false`，该开关默认关闭，已作为环境配置传入。四题均完成 3/3 轮；Provider、Supervisor、Planner、Coder、单配置预检、Harness 评测和接纳记录均保存在各自 loop 目录。

| task | workload | 轮次结论 | 起点 candidate ms | 最终 best ms | PyTorch ms | 最终 speedup |
|---|---|---|---:|---:|---:|---:|
| `GEMM_02` | `square_256` | invalid, not_faster, not_faster | 0.7113 | 0.7025 | 0.7048 | 1.003x |
| `GEMM_03` | `decode_1x4096` | confirmed, not_faster, confirmed | 7.5914 | 2.4594 | 2.0930 | 0.851x |
| `GEMM_04` | `tall_1024x256` | invalid, confirmed, not_faster | 2.8092 | 2.5748 | 2.8211 | 1.096x |
| `GEMM_05` | `tail_257x319x127` | declined, confirmed, confirmed | 0.4315 | 0.3980 | 0.4844 | 1.217x |

相对各自起点，四题 candidate 中位数分别变化约 `+1.2%`、`-67.6%`、`-8.3%` 和 `-7.8%`；`GEMM_03` 虽然大幅快于起点，仍未超过 PyTorch。结论是独立任务运行和独立最优维护已验证，流程可以继续扩展算子，但每个新算子仍需提供代表性 workload、PyTorch 基线和独立验收目录。
