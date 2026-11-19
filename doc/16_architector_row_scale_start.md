# Architector 起点构造试点：ROW_SCALE_01

2026-11-19；基于 `0ecc9b2`；本阶段仅接入 KernelBench 固定版本 L1/12。

已实现 Architector 请求、候选评测接口、有限修复、start 冻结和 Supervisor 交接，并通过 ARM 离线 mock 验收。
**没有启动真实模型调用，没有生成真实 kernel 起点，没有新增 naive 或临时优化候选，也未运行本题正式搜索。**
模型生成质量、真实候选正确性与性能仍待单独确认后的真实调用验收。

## 入口和职责

`bench/run_task.py` 的起点来源二选一：旧 `--start-source`，或新 `--architector`。
新模式只接受 `tasks/ROW_SCALE_01.py`，当前固定生成 C++17；原有 C11/C++17 起点与其他任务入口继续保留。
`--start-only` 在冻结后停止，之后同一运行可通过 `--resume` 进入已显式指定轮数的搜索，不重新构造起点。
恢复前检查任务、轮数、冻结标记、源码快照及评测上下文；中断构造不自动重放。

Architector 唯一角色 Prompt 位于 [architector.py](../bench/architector.py) 的 `SYSTEM`。
输入包括原题语义、4096×4096 规模、FP32 连续布局、U[0,1) 输入、容差 1e-4/1e-4、源码来源、固定 ABI、
目标 ARM ISA/缓存/NUMA/工具链切片、CPU/线程配置、同条件实测 PyTorch CPU 参考耗时及评测/内存预算。
没有父版本代码、算法菜单或其他角色 Prompt。硬件未知项保留 unknown；模板以接近甚至超过 PyTorch 为目标，不以此作为接纳门槛。

输出为一份源码、算法 family/route_id/理由/适用性、预计 workspace 字节数及设计说明，或显式 blocked。
算法名采用开放字符串，由正确性、资源和固定实现约束检查实际实现；不因未登记名称拒绝候选。
修复沿用同一 family/route_id。路线名和理由用于追踪，不声称静态代码已证明两种算法等价或不同。

本试点任务标记 `OPEN_ALGORITHM_ROUTES=True`，Architector 和后续 P3 均不接收有限路线名单。
本步没有批量改写旧 GEMM/Softmax/Conv2D/Attention 的已验收路线契约；扩展到其他任务时需沿用开放契约。

## Harness 接口与冻结

L1/12 入口：

```c
void row_scale_f32(const float* A, const float* B, float* output, int N, int M);
```

C++17 使用 extern "C" 导出；A[N]、B/output[N,M]，原尺寸固定 N=M=4096。
`row_scale_driver.cpp` 的参考为 `at::mul(at::unsqueeze(A,1), B)`，保持官方 forward；候选调用前由 driver 分配输出。
双方输出分配/释放、内部 packing、转换与工作空间计入完整调用；输入生成、模型初始化、加载、文件 I/O 和进程启动不进入报告的 kernel ns。
正式任务不缩题；native driver 的 2×3 测试只用于独立检查几何/输出，不替代原尺寸参考验收。

流程为：参考测量 → Architector → 资源前检 → 编译/符号/原型/原尺寸最小正确性 → 原尺寸单次 probe → 五组正确性/九组交替 native 计时 → 独立完整复核 → 冻结。
参考原生预测量取三组中位数，仅供设计与预算；候选完整评测沿用既有九组协议。
复用既有实现和 undefined symbol 检查，候选禁止外部优化库、动态加载或执行；PyTorch 参考保留正常后端。

预检失败最多修复一次；预检通过后的完整评测/独立复核失败另可修复一次，修复后重新完整检查；合计最多三次 Architector 调用。
blocked、非法输出、provider 异常停止；不自动重试 API。参考侧故障或总评测预算耗尽直接停止，不消耗额外修复调用。
超时保存阶段和原因，不写成数值错误或算法路线被否定。

只有有效完整测量及复核后才初始化 admission 的 start/best/exploration；较慢但有效的候选也可以成为 start。
写入新 admission 后，最后原子写 `start/frozen.json`；缺少该标记时新入口不能进入 Supervisor。
失败复核的临时接纳文件留在对应 attempt，文件系统中断留痕并停止，不覆盖旧运行。

初始路线与调用成本随 admission 保存；`route_state.initialize` 直接绑定 Architector 路线。
Supervisor 首轮获得 start 的性能、版本/代码摘要、硬件及路线理由，可沿用路线或主动换路。
沿用时走 Supervisor→P1/P2→Coder；换路时仍由 P3 自主选路。现有两轮无提升换路、best 保护和显式轮数规则保留。

## 时间、资源与记账

每次显式给定起点总评测秒数与内存 MiB；`--timeout` 是每条子命令的可配置上限。
候选初次执行的进程等待上限采用以下较小值：子命令上限、剩余总评测预算、启动/I/O 余量＋max(最低执行余量，参考单次耗时×允许慢倍率)。
取得候选 probe 耗时后，再考虑它自己的耗时及 native 采样目标来安排重复测量等待空间。
默认倍率 50、最低执行余量 0.25s、进程余量 2s 都是可调整的预算策略，不是预测、性能合格线或通用推荐值；总预算和内存必须显式输入。
编译/ABI/符号阶段使用独立子命令上限，不按参考 kernel 耗时推算编译速度。

总评测预算累计参考准备、编译、预检、probe、完整测量及复核，模型等待时间另记，不因修复而重置。
子进程由 timeout 硬限制；父进程的输入生成与 I/O 在阶段边界及下一子命令前后检查剩余预算，当前没有对这些 Python 阶段实现异步硬中断。
内存前检为 8×单次逻辑体积＋候选声明 workspace；临时磁盘检查输入/输出落盘情景，并对评测进程设置、退出后恢复 RLIMIT_AS。
这些容量情景不等于实测 RSS；候选额外分配也受地址空间限制。

每次角色调用各自保存 request、原始 response、provider usage/模式、耗时及对应 source SHA；真实 token 缺失保留 unknown，不记零。
修复调用归入 `phase=start`，搜索轮数消耗为 0；编译完整日志留在运行目录，修复请求只传截断诊断及相关源码。
成功记录见 `start/construction.json`、`start/results.jsonl`、`start/frozen.json`、`admission/state.json`；报告见各自 report.md。
原题 SHA、清单 SHA、任务/参考适配源码、driver/header、画像、资源、工具链与计时协议绑定到评测上下文。

## ARM 离线验收

目标为 SSH `armv8_sve`，产物在 `experiments/local/architector_row_scale_01/`；没有写入正式 runs。
115 项相关自动检查通过，另有 1 项原生 driver 参考侧测试通过（共 116 项）；每个命令均 `timeout 10s`。
其中新 mock 测试 16 项覆盖：较慢有效起点、预检与完整评测修复、复核失败、三次调用上限、blocked、provider 异常、非法输出、资源拒绝、路线绑定、预算耗尽、冻结篡改和恢复。
其余覆盖既有接纳、策略、路线、单候选、角色、恢复入口、Conv2D 与三题静态契约。
mock 只携带不可执行占位文本和受控评测结果，不包含广播缩放候选实现；它验证状态转换，不证明真实候选通过编译或达到性能目标。

原尺寸参考侧另已执行 NativeEvaluator.baseline：CPU 0、单线程、PyTorch 2.8.0+cpu、CPU seed 42，三组为 52.638/45.609/37.486 ms，中位数 45.609 ms，进程峰值 RSS 621.1 MiB。
数据和 reference 准备、三组 native 测量与全量输出比较阶段合计约 4.289s；该次没有候选。
它是本次冷启动三组参考预测量，不替换 doc/15 的单次 Python 参考记录，也不宣称稳定性能基线。

固定 CPU 0 下整段 driver 构建曾触及 7s 编译上限，两次失败日志保留为 native_build.log/native_reference.log；随后按相同源码和优化参数拆分编译、链接，再独立运行原尺寸参考，各命令均在 10s 内完成。
源码没有通过缩题或降低优化等级绕过；真实调用前仍需确认适合当前环境的编译和整题预算。
复现命令与目的/输入/判据见实验 report.md；生产接口示例以 `bench/run_task.py --help` 为准，本阶段未执行 `--architector` 的真实 provider 路径。
