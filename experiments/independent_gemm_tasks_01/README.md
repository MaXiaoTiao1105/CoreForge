# 独立 GEMM 任务拆分实验 01

目的：验证四个代表性 GEMM workload 能否从旧 `GEMM_01` 的按形状最优源码分别初始化为独立任务，并沿用 Supervisor → Planner → Coder → Harness 的单候选边界。

输入与范围：`GEMM_02`（`square_256`）、`GEMM_03`（`decode_1x4096`）、`GEMM_04`（`tall_1024x256`）和 `GEMM_05`（`tail_257x319x127`），每题预算设计为 3 轮；旧 `GEMM_01` 及既有验收目录保留。

验证命令：

```bash
PYTHONPATH=tests:bench:. python3 -m unittest test_single_candidate test_sweep test_role_context test_round_loop test_independent_gemm_tasks -v
python3 -m bench.harness.run_gemm --task tasks/GEMM_0X.py ...
python3 -m bench.harness.accept --task tasks/GEMM_0X.py ...
```

预期判据：每个新任务只包含一个 workload；起点必须重新通过正确性和计时验证；各任务的 state、候选源码和路线历史互不共享。
