# 运行目录与完整路线验证

## 统一目录

```text
runs/<target>/<TASK>/
  run_01/
    start/       # 固定起点源码、正确性、PyTorch 与起点评测
    admission/   # 本次运行独立的 start/best/exploration 与不可变源码
    loop/        # 三轮等显式预算、角色请求/响应、每轮候选、测量、修复与接纳
    report.md
    summary.json
  run_02/
```

每次完整运行单独编号，不跨运行共享可变 admission，不覆盖旧 run。仅历史运行可能附带 history/，保留用户清理后仍存在的辅助或早期尝试。旧运行没有独立 start 产物时保留其原有证据，不补造测量。运行记录仅保存在所属环境，Git 保存代码、复现命令与精简报告。

完整新运行使用 `bench/run_task.py`：自动分配下一个 run_NN，测量并重新接纳指定起点，执行显式轮数预算，生成根目录报告与 summary。模型配置来自环境，凭据不写入目录。

```bash
python3 bench/run_task.py --task tasks/SOFTMAX_01.py \
  --start-source <该题历史 admission 中 start 对应的不可变源码> \
  --round-budget 3 --hw-profile profiles/armv8_sve_codex/hw_profile.json \
  --cores 0 --timeout 8
```

恢复已初始化且未完成的同次运行时增加 `--resume runs/<target>/<TASK>/run_NN`，任务、预算和 Harness 上下文必须匹配。完整运行中的全部失败 attempt 保留；provider/结构输出失败在每次启动中每轮最多尝试三次，不增加候选轮数；Coder 请求另按整个轮次跨 attempt 累计（含服务失败），最多三次，恢复不能重置。候选失败仍按原规则消耗轮次，编译预检/运行修复不重置计划。

## 历史迁移

- ARM：GEMM_02–05 的 independent_01 → run_01，validity_repair_01 → run_02，内部 initial → start。
- ARM：SOFTMAX_01–04 的完整原运行 → run_01，按起点源码 SHA 找到 start，admission 与完成的 real_model 目录分别归位；其余现存辅助记录归入 history。
- Mac 主目录：现存 GEMM_01/single_search_01 → GEMM_01/run_01；开发 worktree 原无运行产物。

迁移由 scripts/organize_runs.py 完成。候选 .c、模型原始 request/response 与 calls.jsonl 保持原样；更新状态/报告中的路径，仅对原先匹配的 admission SHA 刷新引用，原本已失配的历史状态仍保留失配事实。迁移前元数据及路径映射保存在对应机器 experiments/run_layout_route_validation_01/artifacts/；不为迁移生成假候选或改动测量成绩。

ARM 12 次完整历史运行均通过恢复引用校验，136 份候选源码 SHA 保持不变；Mac 7 份源码 SHA 保持不变。旧文档中的路径按上述映射查找；历史模型交互中的旧路径作为原始输入保留。

## 本次完整验证

GEMM_02 是 square_256，即 M=N=K=256；decode_1x4096 是 GEMM_03。本次测试 GEMM_02 和 SOFTMAX_01（128×128、dim=1），各三轮，与旧完整运行使用相同原始起点、任务、容差、CPU 0 单线程、gpt-5.6-sol/high。

新的运行目录分别是 GEMM_02/run_03、SOFTMAX_01/run_02。P3 在起点或换路时选择算法家族/路线，P1/P2 在路线内给出固定计划，Coder 产生候选，Harness 负责预检、正确性、计时与双次确认接纳。本次没有实现 online Softmax kernel；不把普通 Softmax 的结果当作 online 的证据。

完整运行和新旧对比结果见 [验收报告](../experiments/run_layout_route_validation_01/report.md)。


### 本次结果

两题均完成三轮，116 项 ARM 回归通过。GEMM_02 发生 blocked_ikj → packed_gemm 换路，新 best 在两次同条件新旧比较中分别快约 0.63% 和 1.07%；SOFTMAX_01 保持普通连续列路线，新 best 比旧 best 分别慢约 2.67% 和 2.39%。新旧运行与全部失败记录独立保留，online Softmax 未实现或测试。原始运行目录为 GEMM_02/run_03 和 SOFTMAX_01/run_02。

收尾发现并修复跨 attempt 的 Coder 累计计数缺口；本次 GEMM 首轮曾发起 4 次 Coder 请求（含 2 次超时），超限数据原样保留，因此其性能结果不作为同 Coder 调用预算的严格比较。详见验收报告。
