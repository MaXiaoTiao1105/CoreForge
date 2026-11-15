# 两阶段有效性修复与四题复跑

基准：553a66e；模型 gpt-5.6-sol，reasoning=high。保持 C11、相同四个 workload/容差/原始起点源码，每题独立三轮预算，ARM CPU 0 单线程。

预检覆盖编译、权威原型、原始共享库 gemm_f32 符号和一个固定种子的实际 workload 正确性；失败最多一次修复。通过后首轮正式候选评测失败另允许一次修复，修改后完整复检，整轮最多三次 Coder 调用。正确但未提速不修复。单 workload 接纳复测中候选自身失败、best 正常时也可使用该次运行修复；基线/驱动/环境错误及 best 复测失败不交给 Coder。

失败保留 compile_invalid、abi_invalid、correctness_invalid、runtime_invalid；Planner 主动 declined、Coder blocked 单独记账。修复请求只有失败源码全文及当前计划，父源码仅以 SHA 溯源。Planner 历史保留尝试机制与参数，Supervisor 保留效果与裁决。

ARM 最终通过 90 项相关回归：60 项 Harness/接纳/路线/扫描/provider/任务定义回归，16 项角色上下文，8 项单候选契约，6 项新增有效性及双阶段修复回归（其中一个测试覆盖七个编译/ABI/数值/崩溃/超时夹具）。所有诊断命令均设 8 秒上限。未重跑不相关硬件探测；原生计时由本轮正式评测验证。

代码管理：从 553a66e 创建正式分支，不包含 30642f0 的诊断提交；既有诊断脚本/原始产物移到 Git 忽略的 experiments/local/archive，保留历史报告，不改写既有 Git 历史。Mac 旧 worktree 未提交内容先备份到忽略目录，再同步正式版本。

正式运行产物使用 runs/armv8_sve_codex/GEMM_0X/validity_repair_01/，旧 independent_01 保留。模型调用、预检明细、候选源码和逐轮成本保存于运行目录；本文件只维护结果摘要。四题 API 等待可并行，目标机编译/预检/计时/接纳均通过同一文件锁串行，不并行占用测量 CPU。

## 复跑结果

四题均完成3/3轮，合计12轮。最终11轮有效，1轮 correctness_invalid；无最终 compile_invalid、abi_invalid 或 runtime_invalid。初始候选9/12通过预检；3次预检修复中2次成功、1次仍失败；本轮没有触发正式运行修复。运行修复（含候选接纳复测失败）通过回归验证。

| task | workload | 起点 ms | best ms | PyTorch ms | 本轮 speedup | 上次 speedup |
|---|---|---:|---:|---:|---:|---:|
| GEMM_02 | square_256 | 0.6918 | 0.6707 | 0.6931 | 1.033x | 1.003x |
| GEMM_03 | decode_1x4096 | 7.9657 | 2.3349 | 2.0979 | 0.899x | 0.851x |
| GEMM_04 | tall_1024x256 | 2.9734 | 2.6044 | 2.8222 | 1.084x | 1.096x |
| GEMM_05 | tail_257x319x127 | 0.4513 | 0.4513 | 0.4932 | 1.093x | 1.217x |

speedup=PyTorch/candidate。GEMM_03本轮从约7.97ms降至2.33ms，仍慢于PyTorch；GEMM_05本轮没有确认提升，保留原起点。GEMM_02/GEMM_03本轮比上次记录更快，GEMM_04/GEMM_05上次最优记录更快。两次独立三轮搜索的结果如表，不将流程修复解释为必然性能提升。

| task | 三轮结论 | 预检修复次数 | 运行修复次数 |
|---|---|---:|---:|
| GEMM_02 | confirmed_improvement / not_faster / confirmed_improvement | 0 | 0 |
| GEMM_03 | confirmed_improvement / not_faster / not_faster | 0 | 0 |
| GEMM_04 | confirmed_improvement / improvement_unconfirmed / not_faster | 1 | 0 |
| GEMM_05 | not_faster / not_faster / invalid_candidate | 2 | 0 |

GEMM_04第三轮数值错误修复成功、GEMM_05第二轮编译错误修复成功，均形成有效但未提速的结果；GEMM_05第三轮修复后最大绝对误差仍为0.684992，记录 correctness_invalid，消耗一轮且不追加搜索。该题第三轮已按前两轮无提升执行换路。

### 成本与上下文

共29个请求attempt：12 prepared、5 rejected、12 provider_failed；61次角色调用，包括12次初始Coder和3次Coder修复。启动时只覆盖大写代理变量，旧小写代理仍指向17897，造成12次连接失败；统一大小写代理变量为7897后恢复。5次Planner契约拒绝均被保留并重新启动attempt，不隐式消耗额外候选轮次。

| 角色 | 调用数 | 累计调用秒 | 输入离线估算范围 |
|---|---:|---:|---:|
| Supervisor | 29 | 419.06 | 1811–4551 |
| P2 | 5 | 582.19 | 3752–4282 |
| Coder | 12 | 1736.09 | 7596–14369 |
| P3 | 4 | 364.26 | 3898–4260 |
| P1 | 8 | 692.90 | 3230–4246 |
| Coder.repair_01 | 3 | 444.90 | 8969–11664 |

累计角色调用时间4239.39秒；逐轮Harness总耗时合计876.51秒（含锁等待、上下文组装和组织开销，排除模型调用，不含起点初始化）。这些累计时间并非实验墙钟时间，模型等待存在重叠。已知provider输入247784、输出224004 token；12次失败调用usage未知，不记作零。

| 修复请求 | 单份失败源码输入估算 | 若仍携带父源码 | 避免的估算 token |
|---|---:|---:|---:|
| GEMM_04 修复样本1 | 9146 | 13261 | 4115 |
| GEMM_05 修复样本2 | 8969 | 15480 | 6511 |
| GEMM_05 修复样本3 | 11664 | 18176 | 6512 |

以上为同一请求内容按cl100k_base重建双份源码的离线对照，未发送额外API调用，不等同于provider实测节省。所有修复请求只有一份失败源码全文。初始Coder仍保留必要父源码，预算仍是软限制；本次未截断父源码或限制输出长度。Planner.task自然语言填写导致的5次契约拒绝尚未专项修复。

### 可复现的最优源码

仅导出每题最终best源码，字节与ARM实测快照一致；所有旧/新admission源码快照SHA均核对通过。原始调用、日志、试错候选留在ARM运行目录，不进入Git。

- [GEMM_02 best](../candidates/GEMM_02_best.c)：`be3f39f3433482d0cb1fa422080d2c7f76ab4dfe7e9041237765ba5d280de72d`。
- [GEMM_03 best](../candidates/GEMM_03_best.c)：`353927c60639c98f900e5cd4f138ebe793f0f287456ecede9b3aaafc7250c10f`。
- [GEMM_04 best](../candidates/GEMM_04_best.c)：`9696af4799d175ed784827d440daafc3ef18c99de2bc43bb63f97bd056863df1`。
- [GEMM_05 best](../candidates/GEMM_05_best.c)：`a06176603bcb4bc419daaac0cba3d955599da0364a6429c02edb60569749b89d`。

主流程真实API实测提交为ade42bc。收尾补齐单workload候选在接纳复测中失败的运行修复分支，并新增候选失败/最优失败两项回归；这条分支本轮实测未触发，未因此重复运行12轮。最终90项ARM相关回归全部通过。

## 复现配置

四题原始起点 SHA：GEMM_02/GEMM_03=`4a57b9b6db309b2c2448e46091d5c338d14d90d1fbefe1e475edb52483be48a0`，GEMM_04=`1f05dda3e132f8963abdf173f9b8c01980543168fd709a4e7927f80a8740f612`，GEMM_05=`a06176603bcb4bc419daaac0cba3d955599da0364a6429c02edb60569749b89d`。使用旧 admission 中 start 对应源码，重新运行 run_gemm.py 与 accept.py 初始化新 admission，不能直接复制旧评测上下文。

随后每题调用以下入口三次（轮数由程序状态约束；每题预算显式为3）：

```bash
python3 bench/round_loop.py --provider openai --round-budget 3 \
  --task tasks/GEMM_02.py \
  --state-dir runs/armv8_sve_codex/GEMM_02/validity_repair_01/admission \
  --run-dir runs/armv8_sve_codex/GEMM_02/validity_repair_01/loop \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0
```

另外三题替换任务编号，保持各自独立目录。模型服务使用 Responses、gpt-5.6-sol/high、给定 actor header 和运行时凭据；API由ARM的7897代理访问。大小写HTTP_PROXY/HTTPS_PROXY/ALL_PROXY需一致，避免继承环境中的17897覆盖实际配置。首次启动发生的连接失败attempt均保留；未提交轮次的provider/contract失败每次启动最多尝试三次，不重置已完成轮数或接纳状态。SDK内部自动重试为0，所有已保存attempt纳入成本，失败usage未知。
