# 修复后 Opening Book 五题起点对照

状态：已完成。attention Opening Book 已按用户确认的原题输入协议完成零 API 重评；L1/82 已完成共同 reference 的 3 组并排复测。旧协议结果保留并与新协议分列。

日期：2026-11-23。首批运行代码基线 `8a54918`，原报告分支 `codex/opening-book-gates-ab`；验收调整分支 `codex/original-input-evaluation`。API 实际位于 global_out（`rtailogin`），模型 `gpt-6.1-terra/high`；候选编译、正确性、计时与 PMU 实际位于 ARM（`Altas-900-RCK-A3-4`）。

## 首批协议与用户确认的调整

每题一组 control/Opening Book，十个独立起点。两臂同一代码、硬件画像、线程、种子、原尺寸与候选门禁；请求去掉 advisory prior 和 token 预算统计后逐字段一致。control 也启用全部门禁上下文修复。每个起点最多一次 repair、整个实验最多 20 次模型调用，SDK 自动重试为 0。没有 Supervisor、P1/P2、P3、Coder 搜索轮，SCRS 未启用。

有效起点需通过源码策略、GCC、外部符号、导出入口、5 original + 1 robustness + 1 timing-seed 正确性检查、9 组交错 reference/candidate 计时。候选慢于 PyTorch 不妨碍接纳。资源配置为 CPU0 单线程、64 GiB 进程地址空间上限；前四题每 attempt 1200 秒/子步骤 180 秒，attention 每 attempt 7200 秒/子步骤 600 秒。

L1/97 的原尺寸参考预检已通过：eager 31.545 秒，native sample 32.285 秒/次、含预热的整个 sample 进程 196.748 秒，输出比较通过。它的单组逻辑 tensor payload 为 8 GiB，没有缩题。完整 task/source/ABI/profile/catalog 身份与运行次序见 protocol.json。

用户指出正式验收只需满足原题规格，确认去掉额外 robustness 门槛，并将剩余 attention 计时改为 3 组。新循环只包含 5 个原题 get_inputs 随机种子及 timing seed42，均要求 `kind=original`，记录 `correctness_policy=official_inputs_only`；robustness 仅留作显式额外诊断。旧记录完整保留，不将用户中断的旧协议运行算作候选失败。新旧计时次数不同，必须分列；对齐样本数量时只取 control 预先规定的前三组作补充分析，不替换原 9 组结果。

原 attention Opening Book repair 运行按用户要求停止，停止原因与目标进程清单保存在 protocol_change_stop.json；原 coordinator 在长 SSH 输出断开后记录的 BrokenPipeError 不是候选的数学错误。修复源码 SHA 为 `2ed2bb33c1449fce2dcadd96f0d3e1fa2a1ab2ecfee214d146a1b0a96b28c843`，未手工改动，正在新隔离目录重评；该重评 API 调用为 0，原题/容差/ABI/资源边界保持不变，总预算 4800 秒、子步骤 600 秒、3 组计时。

## 当前结果

下表 speedup 一律为同轮 reference_median / candidate_median，越大越好；毫秒为各自独立原始运行的中位数。

| 题目 | control 候选 ms / reference ms / speedup | Opening Book 候选 ms / reference ms / speedup | 调用数 C / OB |
|---|---|---|---|
| L1/10 GEMM | 2050.370 / 1058.951 / 0.516× | 1332.775 / 1070.835 / 0.803× | 1 / 2 |
| L1/40 LayerNorm | 未接纳：修复响应任务 ID 不匹配 | 108.318 / 89.134 / 0.823× | 2 / 2 |
| L1/50 Conv2D | 1182.688 / 1812.955 / 1.533× | 1737.700 / 1843.218 / 1.061× | 1 / 1 |
| L1/82 depthwise Conv2D | 680.243 / 2585.947 / 3.802× | 688.043 / 2686.931 / 3.905× | 1 / 1 |
| L1/97 attention | 52616.922 / 34424.157 / 0.654×（旧协议 9 组） | 64383.566 / 29633.601 / 0.460×（新协议 3 组） | 1 / 2（重评 0） |

## 已观察到的决策与修复

L1/10：control 采用 batch→row→column→K、八行×一向量微块；Opening Book 臂采用 column-panel→row→batch→K、八行×两向量微块，复用 B panel 且不 packing。后者首次漏掉 B 读取的列偏移 `j`，正确性误差达 47.8315；唯一一次 repair 从失败源码和错误中定位到这一点，改为传入 `b+j`，保留结构后通过完整评测。模型公开理由、源码 diff 与 ARM 反馈一致。该候选本组耗时较 control 低约 35%，但调用与 tokens 从 1 次/10,732 增为 2 次/27,879，总起点 wall time 646.35 秒增为 825.34 秒。循环顺序和微块宽度同时改变，不能把收益单独归因于缓存复用。

L1/40：Opening Book 臂先用 FP32 向量 partial sum/sumsq、最后转 double，误差 0.000520468 超限；repair 改用 double 统计量累加、SVE affine，随后接纳。control 采用 1024 元素分块归约，但 `svsub_f32_m` 实参数量错误导致编译失败；repair 响应又将任务字段写成“固定 ID 加完整描述”，被 `arch.validate` 拒绝，未执行修复稿。没有人工改 ID 或增加第三次调用。此处只能比较接纳与协议可靠性，不能据此宣称归一化算法性能优劣。

L1/50：原题为 11×11、stride4、padding2，常规 3×3 Winograd 不适用。两臂均选择 NEON im2col，无需 repair。control 按输出行构造 363×56 panel、交错 packing 四个输出通道权重，总 scratch 220,704 B；边界处理从内部位置循环中移出。Opening Book 臂采用 363×32 panel，46,464 B 可装入 64 KiB L1D，但保留逐 packed 元素边界判断、使用原权重布局。后者候选耗时反而高约 46.93%，两次 reference 只差约 1.67%。源码支持这些结构差异存在；其单独因果贡献仍需控制变量实验，不能凭 L1 fit 就预测收益。总 tokens C/OB 为 6,785/8,792。

L1/82：两臂都选择直接 depthwise SVE、零 scratch，避免完整 im2col 的约 9.6 GB 展开。control 展开四个向量，Opening Book 臂采用九 tap 空间窗口；两者首次即接纳，tokens C/OB 为 12,083/10,185。原始记录出现排序冲突：Opening Book 绝对候选时间高约 1.15%，但参考时间也高约 3.91%，因此 paired speedup 反而更高。先保留冲突，不宣称谁更快；主实验结束后使用两份原样 library 在共同 seed42 case 上并排复测，补充结果单列。

L1/97 control 首次接纳，按 head packing K，以 NEON 4×8 QK 和 4×16 PV 微内核计算，head 内稳定 softmax，复用 3 MiB scratch。7 组正确性与 9 组配对计时全部通过；API 为 1 次、6,906 tokens，完整 ARM 评测 6664.73 秒，总 wall time 6725.62 秒。它正确但慢于参考。两侧 PMU 均因 TimeoutExpired 降级 unknown，接纳结论保持 valid。

Opening Book attention 选择 64-key KV 分块、online log-sum-exp、SVE dot product 与手写指数近似，声明约 8 KiB scratch。首稿在第一组原题随机输入失败，最大误差 0.00659627；不是 robustness 导致。源码在旧最大值高于新 block 最大值时漏掉新 block 的缩放。唯一一次 repair 补上 `block_factor=exp(block_max-new_max)`，同时缩放 block 输出和 block sum；数学修改可在源码中直接核对。模型自然语言说明把触发条件说反了，不能以说明替代源码与实测。两次调用分别 17,210 和 15,131 tokens，累计模型调用已为 14；重评不追加调用。

PMU 均作为可降级的硬件诊断；前四题已接纳结果的 PMU 为 comparable。速度判断来自 native timing，不由 cycles 或 cache miss 单独决定。大题还暴露了诊断成本问题：每侧固定三批、每批三次预热及八次测量调用，而剩余预算按六批分配；单算子几十秒时批次可能超时。这是后续测量效率改进点，本组没有改协议。

## 新协议与并排复测结果

L1/97 Opening Book 的修复源码在 6 个 `get_inputs()` 原题输入（seed 1000、1007、1014、1021、1028、42）上全部通过，`correctness_policy=official_inputs_only`，没有调用 API。3 组计时的 candidate 中位数为 64,383.566 ms，reference 中位数为 29,633.601 ms，speedup 为 0.4603×；它正确但明显慢于 PyTorch。robustness 输入没有参与正式接纳，旧协议中的 robustness 结果只作为诊断保留。

L1/82 的 3 组共同 reference 复测使用同一个原尺寸 seed42 case 和两份未修改的已接纳 library。共同 reference 中位数为 2,233.817 ms；control candidate 为 459.172 ms（4.865×），Opening Book candidate 为 479.493 ms（4.659×）。因此控制变量复测显示 control 比 Opening Book 快约 4.4%，解释了旧独立运行中由 reference 漂移造成的排名冲突。

## 结论与未完成项

目前出现了更好的 GEMM 起点和更差的标准 Conv2D、attention 起点；尚不足以认定 Opening Book 稳定改善起点或降低调用成本。目录外路线能正常接纳，门禁规则已传给生成/修复角色；仍有 SVE 签名、数值精度和任务字段协议失败。固定任务 ID 应绑定到输出 schema，长归约应补充精度条件；这些是后续候选修复项，本组未修改代码或 prompt。

单组 noisy 结果不自动写入 Opening Book 实测条目。原始请求、响应、源码、SHA、失败日志与完整 Git 历史保留在三个环境各自的 experiments/local/opening_book_gates_ab_01 中；临时数据与凭据不提交。汇总数据见 results.json。
