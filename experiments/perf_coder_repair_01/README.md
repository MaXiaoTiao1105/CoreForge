# Perf 与 Coder 修复闭环实验 01

目的：验证新的 Coder 编译反馈闭环、精简 ACLE 知识切片、perf 结构化诊断和真实模型调用边界。

本实验不覆盖完整多轮搜索。每个定位命令使用短超时；完整 ARM 回归属于独立验证，不把它当作十秒内的定位实验。

## 输入

- 分支：`codex/perf-coder-repair`
- 目标：`armv8_sve_codex`，CPU `0`，GEMM_01
- 模型配置：`gpt5.6-sol`，reasoning `high`
- 服务 endpoint 与凭据只从环境变量读取，不写入本目录

## 命令

```bash
PYTHONPATH=bench python3 -m unittest tests.test_perf_harness -v
python3 -m bench.workflow.round_loop --provider openai --round-budget 1 ...
PYTHONPATH=bench python3 -c 'import perf_harness; print(perf_harness.collect(["true"], timeout=2))'
```

真实 API 命令仅在凭据有效且目标机网络可达时执行；本次结果记录在 `report.md`。
