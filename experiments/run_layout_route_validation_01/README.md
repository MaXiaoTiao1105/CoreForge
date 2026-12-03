# 运行目录整理与完整三轮验证

目的：统一历史及后续运行目录，检查实际 P3 选路在完整流程中是否带来改善。
输入：GEMM_02（256×256×256）与 SOFTMAX_01（128×128），各自历史原始起点源码及固定任务、容差、CPU 0 单线程、gpt-5.6-sol/high。
验收：迁移保留源码与模型原始交互；完整历史运行的接纳引用校验通过；两题各完成显式三轮预算；结果包含候选失败、修复、路线和父版本，不择优删除失败记录。

迁移/异常诊断每条命令 timeout 10s；本次两项由用户明确要求的正式完整评测保存在 runs 下，每题总命令 timeout 1800s，模型调用最初 timeout 180s、代码生成超时后调整为 360s，编译/运行子步骤 timeout 8s。正式运行日志各自留在 run_NN/execution.log。

```bash
timeout 10s python3 -m unittest discover -s tests -p test_run_layout.py
timeout 10s python3 scripts/organize_runs.py --root runs/armv8_sve_codex --audit-dir experiments/run_layout_route_validation_01/artifacts/layout_arm
# 核对映射后加 --apply；完成后不可对相同审计目录重复迁移。
python3 bench/run_task.py --task tasks/GEMM_02.py --start-source <历史 start 快照> --round-budget 3 --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 --timeout 8
```

模型凭据仅在运行环境或 stdin 注入，不进入命令日志或 Git。原始测试日志、迁移备份和映射按环境保存在本目录 artifacts/。最终结果见 report.md，统一运行说明见 [归档的运行目录说明](https://github.com/MaXiaoTiao1105/CoreForge/blob/dfcd4b4b1e73d4dedba41d495718dfc2cfd305fb/doc/10_run_layout_and_route_validation.md)。
