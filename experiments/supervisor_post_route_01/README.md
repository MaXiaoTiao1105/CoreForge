# Supervisor 选路后调度验收

目的：验证 P3 绑定后返回同一 Supervisor 再选择 P1/P2；继续路线只调用一次 Supervisor；阶段权限、源码绑定、轮数、修复与成本正确。

输入：f3adc4d 的任务/ARM 画像/原始起点，新功能分支代码，tests/test_supervisor_stages.py 及相关回归。模型测试使用 GEMM_02，M=N=K=256，CPU 0 单线程，显式三轮，从 GEMM_02/run_02 的 start 不可变快照出发（包含此前优化积累），建立新的 run 编号，不共享可变状态。

在 ARM 项目根目录逐模块执行（每条独立 timeout 10s）：

```sh
timeout 10s env TIKTOKEN_CACHE_DIR=/tmp/coreforge-role-wheels/token-cache python3 -m unittest discover -s tests -p test_supervisor_stages.py -v
```

对其余 test_*.py 同样逐模块执行；原生驱动测试逐项执行。

预期：首次/换路 Supervisor→P3→Supervisor→P1/P2→Coder；继续 Supervisor→P1/P2→Coder；非法阶段输出在规划前拒绝；失败重试不提交轮次、不混用旧阶段；最优和 Coder 上限不改变。真实运行是否换路由模型和实测决定，不人为强迫；记录路线、Planner 与依据并核对候选和测量。

正式三轮模型运行使用 bench/run_task.py，独立编号到 runs/；仅诊断产物放在本目录的目标环境 artifacts/，不提交凭据、二进制或完整请求。结果与限制见 report.md。

真实运行已完成为 GEMM_02/run_04。安全注入 CORE_FORGE_OPENAI_API_KEY、CORE_FORGE_OPENAI_BASE_URL 和 CORE_FORGE_OPENAI_ACTOR_AUTHORIZATION，模型设置为 gpt-5.6-sol/high。ARM 沿用此前连接方式；正式完整入口总上限 1800s，单模型调用上限 360s，原生子步骤上限 8s。诊断检查仍逐条 timeout 10s。

```sh
timeout 1800s env CORE_FORGE_OPENAI_MODEL=gpt-5.6-sol CORE_FORGE_OPENAI_REASONING_EFFORT=high CORE_FORGE_OPENAI_TIMEOUT=360 python3 bench/run_task.py \
  --task tasks/GEMM_02.py \
  --start-source runs/armv8_sve_codex/GEMM_02/run_02/admission/candidates/4a57b9b6db309b2c2448e46091d5c338d14d90d1fbefe1e475edb52483be48a0.c \
  --round-budget 3 --cores 0 --timeout 8 \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json
```

该命令创建下一可用 run 编号，不覆盖已有 run_04。本次调用与数值证据见 report.md 和 results.jsonl。
