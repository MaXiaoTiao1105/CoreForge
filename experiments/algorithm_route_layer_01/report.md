# 算法路线层验收结果

目标 ARM：armv8_sve_codex；CPU 0；单线程。实现基于 fead1c3（包含已验收 b7d2842），独立分支 codex/algorithm-route-layer。

## 测试

ARM 通过 110 项测试：包含现有 GEMM、四题 Softmax 契约、角色隔离、路线状态、接纳与有效性修复回归。新增 6 项路线测试和 1 项 provider P3 schema 测试；四题 Softmax 逐题验证 mock 初始化选路、继续不重复选路、父版本和状态保护。

原生驱动整模块首次触及 10 秒上限，记录为阻断；按四个独立测试分别执行，每条 timeout 10s，全部通过。其余测试按模块分别 timeout 10s。完整旧 verify_role_context.py 长流程未运行，仅更新接口并检查语法；其行为由相关单元测试和本次原生候选检查覆盖。

## 两题真实选路与 ARM 对比

使用用户提供的模型服务，gpt-5.6-sol、reasoning=low；各调用 P3 一次。运行时凭据由 stdin 输入，不保存在文件、命令日志或 Git。ARM 直连目录请求曾发生 ConnectTimeout；通过既有 SSH 代理后目录访问和两次真实选择成功。每条命令 timeout 10s，服务请求 timeout 7s；未扩大轮数预算。

| 题目 | 真实 P3 选择 | 所选候选 | 替代候选 | PyTorch | 相对替代加速 |
|---|---|---:|---:|---:|---:|
| GEMM_02，256×256×256 | classical_gemm / blocked_ikj | 2.887 ms | direct：13.824 ms | 0.728 ms | 4.79× |
| SOFTMAX_01，128×128，dim=1 | standard_softmax / softmax_rows | 65.479 µs | cross_rows：81.171 µs | 37.946 µs | 1.24× |

GEMM 理由：B/C 沿连续 N 访问，避免 direct 在 B 上的 1024 字节跨步；此规模先避免 packing 成本。Softmax 理由：归约轴是连续 cols，跨行有 512 字节跨步，未见补偿性复用依据；online 不可用。

两组选择分别耗时 5.98 s、6.42 s；输入/输出 token 分别为 1567/202、1548/186。P3 未接收本次候选对比计时，选路与 mock 对照一致。随后将真实选择与已实测候选路线核对，完整决策、父版本 SHA、候选源码 SHA 和数值记录保存在 results.jsonl。

每个候选和 PyTorch 均通过 5 组固定正确性输入，另做 9 次原生计时采样，交替执行顺序。最大绝对误差均为 1.79e-7。GEMM 使用现有 gemm_blocked.c 对比 gemm_naive.c；Softmax 使用现有 softmax_naive.c 对比实验目录中生成的普通跨行 Softmax。workspace 分配均处于候选计时内。perf 未采集，记录 unknown。

本次结果支持真实 P3 能依据任务结构选择这两组中较好的访问路线；两份所选基础 kernel 仍慢于 PyTorch。没有证明全局最优，没有让模型生成新 kernel，没有新增正式优化轮次或修改 best，也没有重跑已完成四道 Softmax 的真实三轮实验。

## 产物与后续

原始请求、响应、编译产物、样本与测试日志留在 ARM 本目录 artifacts/，不进入 Git。精简证据 results.jsonl、复现脚本、说明及本报告随代码提交。后续顺序与未实现项见 [归档的算法路线和路线图](https://github.com/MaXiaoTiao1105/CoreForge/blob/dfcd4b4b1e73d4dedba41d495718dfc2cfd305fb/doc/09_algorithm_routes_and_roadmap.md)。
