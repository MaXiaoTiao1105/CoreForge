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

尚未产生有效真实模型轮次。ARM 直连 endpoint 时网络策略拒绝连接；通过 Mac 验证 endpoint 时，用户提供的当前凭据返回 `INVALID_API_KEY`。`GEMM_02` 的两次尝试均记录为 `provider_failed`，没有生成 `state.json` 或消耗 3 轮预算；其余三题尚未启动真实轮次。

待凭据和 ARM 出网路径恢复后，按每题 `--round-budget 3` 连续运行三轮，并分别比较每题最优与 PyTorch 单线程基线。
