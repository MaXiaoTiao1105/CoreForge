# 单候选迭代验证

目标：一轮一份固定计划、一份源码；Planner 仅看代码/perf/任务硬件/简短历史，真实运行三轮 gpt-5.6-sol/high。
验收：单配置、三轮按实测接纳、parent SHA 与 perf 对应、请求与usage可追溯、不可变历史最优、失败最多一次Coder修复。
诊断实验每命令<=10秒；正式三轮验收单独保存于目标 runs，不属于异常定位实验。

命令：
```sh
PYTHONPATH=tests python3 -m unittest test_single_candidate -v
python3 -m bench.workflow.round_loop --provider openai --round-budget 3 --state-dir <fresh admission> --run-dir <loop> --hw-profile <ARM profile> --cores 0
```
模型调用遵循调用超时；每次 CLI 运行推进一轮，同一目录重复三次。凭据从进程环境读取，不记录密钥。
