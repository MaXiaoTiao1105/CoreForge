# KernelBench L1 全题 CPU 评测接入

目标：固定上游提交 `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` 的 100 道 L1 题，提供同一套 ARM CPU 参考/候选评测入口。
本阶段不创建 naive 源码，不调用模型，不启动全量正式性能评测；候选仍由 Architector 或后续 Coder 生成。

## 统一边界

每道题的官方 `.py` 原样保存于 `tasks/kernelbench/`，载入前检查清单 SHA-256。`bench/kernelbench_tasks.py` 从官方 `Model/get_inputs/get_init_inputs` 准备 CPU FP32/int64/bool 输入、参数和 buffer；不改训练模式，不把 bool/int64 转成 float，不用 tracing/freeze/eval。默认 CPU 参考模型通过 TorchScript 保存只是为了跨进程加载；每个小样例都与同进程 eager 输出比较，生产原题还绑定官方输入/输出 shape、dtype、状态数量和清单/ABI 哈希。

候选统一导出：

```c
int coreforge_kernel(const CFTensor* inputs, int64_t n_inputs,
                     const CFTensor* state, int64_t n_state,
                     const CFTensor* outputs, int64_t n_outputs,
                     const CFScalar* scalars, int64_t n_scalars);
```

ABI 描述每个 tensor 的名字、dtype、rank、shape、连续 strides、字节数和 input/parameter/mutable-buffer/output 角色；scalar 记录固定类型和数值。候选通过 `-include bench/kernelbench_abi.h` 编译，C11/C++17 共用。模型状态、模块参数和 forward 标量配置进入同一 manifest；输出必须完整写入，返回 0。

输入与只读参数由 `mmap(PROT_READ, MAP_PRIVATE)` 提供，候选写入立即触发失败；输出在候选调用前由 Harness 分配并以 NaN/0xff 填充。每次调用前恢复可变 state buffer 和官方 parameter；状态恢复、输入准备、文件读写、进程启动在 kernel ns 之外。参考与候选使用同一个原生 driver、CPU 0、intra/inter-op=1、OMP/MKL/OpenBLAS=1。

参考输出同时与官方 eager 输出和原生 ScriptModule 输出检查。float32 使用 rtol=atol=1e-4、拒绝 NaN/Inf；int64/bool 精确比较；逐块读取避免额外整份副本。BatchNorm 计数器和 running buffer、参数状态会在检查中比较。输出 dtype、shape、大小、有限性和 state 都必须匹配。

正式计时使用官方输入分布和固定 seed：5 组正确性输入，另 1 组计时输入；计时样本奇偶交替 candidate/reference，默认 9 组取中位数。两边都先完整 warmup，再自适应迭代到目标时长；输出分配/释放和候选 scratch 计入，输入/状态 mmap、状态 reset 与输出序列化不计入。参考使用同一 native driver，不使用 Python/ctypes 计时。

2026-11-23 验收边界调整：正式接纳仅使用上述 6 组 `original` 输入，记录 `correctness_policy=official_inputs_only`。`robustness` 会改变输入值或模型参数，只能作为显式额外诊断，不再加入正式候选接纳循环。计时组数是运行配置，不是题目规格要求；可用 `--samples 3` 对几十秒一次的大算子采样。新旧协议结果分别保留，不能静默替换。

## 时间和资源

`bench/kernelbench_cpu.py` 的 `--stage evaluate` 需要显式 `--evaluation-seconds`、`--memory-limit-mib`、`--timeout`、CPU 和 samples。每个子进程有进程组超时、RLIMIT_AS、CPU affinity、线程环境；总预算在每阶段前检查。参考耗时先以 probe 实测，再用任务自己的参考时间和可配置慢倍率安排候选等待；输入大小只影响静态资源筛选，不单独推导秒数。

准备阶段的保守情景是 `3×单次逻辑体积 + 1 GiB`，加上实际 driver/候选开销；磁盘至少检查输入/输出序列化情景。原尺寸超时或资源不足写成 `blocked`，不缩题、不当作候选错误、不进入性能分母。

示例：

```bash
# 查看任意题完整契约
python3 bench/run_task.py --kernelbench-problem 82 --stage inspect

# 分阶段准备/参考/比较（每条命令外层 timeout 10s）
python3 tests/verify_kernelbench_cpu.py --stage original-prepare --first 12 --output-dir experiments/local/kb_run_01
python3 tests/verify_kernelbench_cpu.py --stage original-reference --first 12 --output-dir experiments/local/kb_run_01 --driver /path/to/kernelbench_driver
python3 tests/verify_kernelbench_cpu.py --stage original-compare --first 12 --output-dir experiments/local/kb_run_01 --driver /path/to/kernelbench_driver

# 候选完整评测（source 必须由 Architector/Coder 提供）
python3 bench/run_task.py --kernelbench-problem 12 --stage evaluate \
  --candidate /path/to/candidate.cpp --driver /path/to/kernelbench_driver \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 \
  --evaluation-seconds 120 --timeout 8 --memory-limit-mib 65536 \
  --runs-root runs/armv8_sve_codex
```

`stage semantic-prepare/semantic-reference` 使用保留原 rank/dtype 的边界输入，仅验证语义；它们明确标为 `semantic_smoke`，不能调用 `formal=True` 或产生正式成绩。正式原题只接受 `kind=original`、固定形状/dtype、官方 source/inventory/ABI identity。

## ARM 验收

目标 ARM PyTorch 2.8.0+cpu，CPU 0、单线程；每个诊断命令上限 10 秒。

- 100/100 官方 ScriptModule 编译通过。
- 100/100 语义 smoke 输入准备通过；100/100 原生 reference 输出与 eager 比较通过，覆盖 BatchNorm 状态、Conv/ConvTranspose 权重、bool mask、int64 标签/索引、LayerNorm、SDPA、loss、cumsum/cumprod。
- 40/40 operator parity（L1/01–40）中 eager 与 ScriptModule 的叶算子计数一致；其余题的同类检查脚本已实现，需在后续批次继续跑完，不把未跑部分写成通过。
- L1/10、12、13 原尺寸参考准备、原生执行和全量输出比较通过；L1/01–09、11 本次 7 秒准备阶段出现超时阻断，保留了释放字节与阶段记录。原尺寸结果只以各自 `original_result_*.json` 为准。
- 候选 ABI 的 9 项真实 ARM 测试通过：C11/C++17 入口、typed descriptor、输入/参数只读保护、未写 float/int64 输出拒绝、BatchNorm state reset、bool/int64 传递、argmax tie first-index。
- 12 项契约/比较/生命周期单元测试通过；失败候选不会写 `start/frozen.json` 或 admission，较慢但有效候选仍可完整测评。

## 当前状态与后续

现在已有 **100 道题的可审计任务契约和统一候选评测入口**，不是 100 道题都已经获得原尺寸性能结果。正式性能测试必须逐题提供候选源码；原尺寸参考还应按资源/时间预算分批完成。

受阻题按 `blocked` 保留：它们仍在题单覆盖范围内，不能静默删掉或缩小 shape。后续选题可从原尺寸参考已通过且候选 ABI 适配稳定的题开始；Architector 生成某题 start 后，直接使用 `stage evaluate`，结果与任务/硬件/source SHA 绑定。

## 全题 Architector 入口

现在 100 道题都可以构造独立 Architector 请求，任务契约、输入/状态、硬件、PyTorch 参考证据和开放算法策略会按题目重新组装；没有有限路线白名单。先查看模型请求而不调用模型：

```bash
python3 bench/run_task.py --kernelbench-problem 82 \\
  --stage architector-request --hw-profile profiles/armv8_sve_codex/hw_profile.json \\
  --cores 0 --evaluation-seconds 120 --memory-limit-mib 65536
```

真实起点入口使用 `architector-evaluate`。它调用 Architector provider，校验任务身份、C11/C++17 源码、开放路线说明和 workspace 声明，然后把唯一候选交给同一套原尺寸正确性/资源/计时 Harness；通过后写入 `start/construction.json`、`Architector.request.json`、`Architector.response.json`、`start/frozen.json` 和 `admission/state.json` 的路线记录。模型失败、资源阻断或候选无效都不会冻结 start。真实入口需要显式 `--evaluation-seconds`、`--timeout`、`--memory-limit-mib`、`--driver`、硬件画像和目标 CPU；本阶段只做 mock/契约验收，没有启动真实模型调用。

泛化验收覆盖 100/100 请求任务绑定和开放路线，mock handoff 验证候选只经统一 evaluator、路线记录随 admission 保存；ARM 上对 L1/82、L1/99 的真实请求构造也通过。原尺寸性能是否完成仍由 `architector-evaluate` 的资源和时间结果决定。

连续 workflow 入口为 `--stage workflow`：它在同一 run 目录先执行 Architector，再初始化 `loop/state.json`，随后按显式 `--round-budget` 调用 Supervisor；若 Supervisor 要求换路，则独立调用 P3，再回到 Supervisor 安排 P1/P2；随后调用 Coder 并把候选重新送入 KernelBench Harness。继续当前路线时保留旧流程的单次 Supervisor 决策，不额外调用 P3。每轮的 decision、P3 route、plan、coder 调用和结果写入同一个 loop state；mock 验收覆盖 start 与一轮 Supervisor/P2 decline、Coder 候选返回 best，以及 Supervisor→P3→Supervisor 换路路径。该入口需要真实 provider/API 才会进行真实模型搜索，本阶段没有调用模型。
