# KernelBench L1 原题清单与试点建议

日期：2026-11-19。CoreForge 回退点：`d338b463b514c43237de20dd437aeb3752380a5c`。

**已完成 100 道原题的静态清单。建议试点顺序为 L1/12 → L1/82 → L1/40，先核实原尺寸 CPU 参考和评测成本，再决定是否让模型生成优化起点。**

机器清单：[kernelbench_l1_inventory.json](kernelbench_l1_inventory.json)。逐题保存源码哈希、输入生成和 forward 主体、实际构造参数、张量形状/类型、模型参数与 buffer、资源估算及接入缺口。所有题均为 CPU 参考待测、候选未创建、性能未测；本版没有新增生产任务、算子测试、正式 run 或付费调用。

## 1. 固定版本与评测身份

- 官方仓库：[ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench)，固定提交 `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`，L1 共 100 题；100 个文件已与该提交的 GitHub tree blob SHA 逐个核对，另保存 SHA-256。原源码与尺寸保持不变。
- 官方 v0.1 当前指向 `129232ea3c4cfa05c2dd5473bdb935d6246dc84b`；两版本 L1/12、92、97 不同。旧 L1/97 显式生成 CUDA FP16，所选版本取消显式 device/dtype，本清单按所选版本和 FP32 浮点配置估算，不混用版本。
- 使用上游题号定位，不提前分配 CoreForge 运行任务编号；既有 18 道任务与历史结果保持各自契约。
- 上游采用 MIT 许可，[许可原文](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/LICENSE)保存在 JSON 中。任务与评测说明见[固定 README](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/README.md)、[固定 eval.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/eval.py)。

CPU 适配拟使用正常 PyTorch CPU 分派、原生 host 计时和匹配线程。它与官方 GPU 评测的设备、后端、计时及 RNG 不同，结果应称为 **KernelBench L1 的 ARM CPU 适配结果**，不直接与官方 GPU 成绩比较。

## 2. 保留原题的规则与接口缺口

1. 逐题保留 get_inputs、get_init_inputs、Model.forward 的实际计算、形状、布局/stride、dtype、参数和输出语义。FP32 配置只针对浮点，bool/int64 保留；结构化随机输入、随机 scale 及相关性照原函数，不统一替换为正态分布。
2. 候选与参考使用相同初始化参数/buffer。CPU 与 GPU RNG 不保证逐位一致，后续运行冻结实际 CPU 种子。模型默认 training=True，no_grad 不等于 eval；BatchNorm 统计和 buffer 更新需保留。
3. 新 L1 计时建议计入双方完整 forward 的输出分配/释放、内部 packing、转换和 workspace；输入与模型初始化在计时外。现有 GEMM/Softmax 的 out= 驱动不计输出分配，需要为新 L1 口径衔接，旧记录不改口径。
4. 参考保留原 forward 算子序列和正常后端。例如 max(x,dim)[0] 不替换成 amin/amax 等另一参考。候选继续手写核心算子/向量数学；标准内存、标量数学和目标 intrinsics 允许。
5. 固定版官方评测器 FP32 默认 rtol=atol=1e-4，已记录；试点验收协议仍待对齐。整型索引拟精确比较。额外负值、极值、tie 等边界检查单列，不静默更换原题分布或放宽容差。
6. 统计时同时报告 100 题覆盖、纳入数、接口未完成、资源阻断与候选失败；不能只以成功题为分母。

| 当前接口的静态判断 | 原题号 | 剩余工作 |
|---|---|---|
| gemm_f32 形状/语义吻合：8题 | 1、2、4、6、7、8、9、13 | 原题适配、输入规则、参考及分配口径、资源验收 |
| conv2d_f32 单个二维方核/标量几何吻合：6题 | 50、55、63、82、84、87 | 原题适配、权重/bias 绑定、资源验收 |
| softmax_f32：1题 | 23 | 均匀输入、超宽行、分配口径、资源验收 |
| sdpa_f32：1题 | 97 | 均匀输入、D=1024、资源验收 |
| 新契约/接口/组合参考：84题 | 其余 | 逐元素、归一化、归约、scan、loss、转置/1D/3D/非方核卷积、批量/转置矩阵等 |

**16 题吻合 ABI 不等于已接入或已验收。** 当前所有题仍需原题适配器；int64/bool 序列化、stateful forward 与新算法提案也未接入。

## 3. 容量、计算和带宽分别估算

- 单次张量体积 = 输入＋模型参数/buffer＋输出的逻辑字节数，MiB=2^20 字节；不含全部中间量，不是实测峰值 RSS 或 DRAM 流量。
- 六组情景 = 6×单次体积，表示五组正确性＋一组计时均独立保留的基数。现有 correctness_inputs 一次构造五组，prepare_variant 继续保留参考输出并序列化输入。共享/流式处理可降低该基数，临时中间量/副本/driver 可增加峰值；不能把乘六当作精确 RSS。JSON 另列六组输入/状态的磁盘情景，输出文件和临时产物额外计。
- 稠密 GFLOP 只统计 GEMM、卷积与 SDPA 乘加，FMA=2。转置卷积按输入侧稠密上界，未扣裁剪边界；exp/tanh/归约等另列操作模型，不假装为零。GFLOP 不直接换算为耗时。
- 卷积完整 im2col、Attention 完整 scores 仅是算法 workspace 情景，不代表 PyTorch 实际分配。候选可选择分块降低空间，相关成本仍计时。
- 轻逐元素、部分归约和 depthwise 值得关注数据读写；指数、归一化、scan 依赖链也可能受计算限制。实际带宽、峰值内存、前向/整题耗时均未测，JSON 保留 null。尺寸本身不作为 OOM 或带宽瓶颈结论。

| 单次逻辑体积分档 | 题数 |
|---|---:|
| ≤256 MiB | 12 |
| >256 MiB 且 ≤1 GiB | 17 |
| >1 GiB | 71 |

这些阈值只用于清单分档。最大体积为 L1/45 AvgPool2D，约 16.132 GiB，六组无共享情景约 96.792 GiB。ReLU L1/19 的输入/输出达 12 GiB；L1/63 约 616.062 GFLOP、8.969 GiB；L1/97 的两次矩阵乘约 1.100 TFLOP，Q/K/V/O 共 8 GiB，完整 scores 另 1 GiB。

### ARM 只读快照

采集于 `2026-11-19T02:37:49.194434Z`（上海时间 2026-11-19 10:37）。aarch64，可见 CPU 640 个，CPU0 属于 node0；整机内存 1.966 TiB，当时 MemAvailable 1.916 TiB，项目文件系统空闲 2.098 TiB。安装包元数据为 PyTorch 2.8.0。

该快照仅读取系统和已安装源码，没有 import torch、执行算子或重新标定硬件；默认参数、初始化规则已与该源码核对。整机容量不是实验预留配额。后续要确认线程/CPU 集、NUMA、内存/磁盘限额与执行超时；诊断命令仍最多 10 秒，超时保留证据，不缩题。正式计时预算另行对齐。

## 4. 建议试点

| 顺序 | 原题完整规格 | 单次张量体积 | 选择理由 |
|---|---|---:|---|
| 1 | L1/12：A=[4096]，B=[4096,4096]，Y=A.unsqueeze(1)*B | 128.016 MiB | 约 1678 万次乘法；新增简单逐行广播接口，适合先验证导入与端到端评测 |
| 2 | L1/82：X=[16,64,512,512]，K=3，S=1，P=0，G=64，无 bias；Y=[16,64,510,510] | 2040.018 MiB | 复用现有 Conv2D ABI，约 4.794 GFLOP；检验大数据量，naive/整题超时仍未知 |
| 3 | L1/40：X/Y=[16,64,256,256]，normalized_shape=(64,256,256)，eps=1e-5，含 scale/bias | 544 MiB | 扩展归约/归一化与参数绑定；scale/bias 各 419 万元素，保留完整仿射部分 |

L1/01 仅 192 MiB，却有 137.439 GFLOP，留作后续计算压力题；L1/97 留作更晚的 Attention 压力题。先验证上述原尺寸 CPU 参考和评测成本，再决定 naive 或模型生成优化 start。当前没有创建起点、确定模型/轮数/费用或启动实验。

建议首个后续小功能限定为 L1/12 的 CPU 任务、参考、ABI 和必要正确性/计时检查；通过后再对齐起点策略。本清单不表示这一实现已完成。

## 5. 原题细节与需要复核的上游差异

- L1/12 是对角向量广播乘，不能构造稠密对角矩阵作为原题；13–15 保留对称/三角分布，16–18 的转置位于 forward 内。
- 33 为 training BatchNorm；36 沿 dim=1 做 RMS；38 除以 mean(abs(x))；40 对最后三个维度归一化。
- 50 的 num_classes 未使用，实际是 11×11/stride=4/有 bias 的卷积。59 是实际轴 [16,3,256,256,10] 和核 3×3×1。
- 73 文件名称 grouped，但 get_init_inputs 的第六项绑定到 Model.output_padding，Model.groups 保持 1；nn.ConvTranspose3d 又未传 output_padding，因此实际 G=1、OP=0。清单保留此绑定，未在 ARM 执行，不静默修成 G=4。
- 85 的 out_channels/groups 形参未用于实际模块构造；86 包含 depthwise 和 pointwise 两阶段。
- 93 mask 为 bool，95 targets 为 int64。固定版上游 _process_input_tensor 把所有 tensor 强转为 precision，95 存在参考类型风险；CPU 适配保留题面 int64，并记录与该处理器的差异。51/52 输出 int64 索引，保留 tie 行为。
- 94、96、98、99 保留随机 scale、softmax 与相关性；100 的 [32768] targets 实际沿最后维广播，不改为每行标签。

## 6. 全部 100 题

输入/输出均为原尺寸；未标注时为 FP32。输入来自原始 U[0,1)，对称/三角、mask、随机 scale、softmax 等完整变换在 JSON 的 source_contract 中。输入均按实际生成布局记录；输出 shape 是静态推导，未执行核验。

参数列为实际模块配置，完整默认值和参数/buffer 形状在 JSON；S/P/D/G/OP 分别是 stride/padding/dilation/groups/output_padding。GF 只计稠密乘加，“—”用元素数、归约或窗口模型描述，不表示无计算。

| 原题 | 输入 → 输出 | 参数/分布补充 | 单次 MiB | 稠密 GF | 接入 |
|---|---|---|---:|---:|---|
| [KernelBench L1/01 方阵 GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/1_Square_matrix_multiplication_.py) | `A[4096,4096]; B[4096,4096] → [4096,4096]` | init=[] | 192 | 137.439 | 复用 `gemm_f32` |
| [KernelBench L1/02 一般 GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/2_Standard_matrix_multiplication_.py) | `A[2048,8192]; B[8192,4096] → [2048,4096]` | init=[] | 224 | 137.439 | 复用 `gemm_f32` |
| [KernelBench L1/03 批量矩阵乘](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/3_Batched_matrix_multiplication.py) | `A[128,512,1024]; B[128,1024,2048] → [128,512,2048]` | init=[] | 1792 | 274.878 | 新契约 |
| [KernelBench L1/04 矩阵向量乘](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/4_Matrix_vector_multiplication_.py) | `A[2048,1048576]; B[1048576,1] → [2048,1]` | init=[] | 8196.008 | 4.295 | 复用 `gemm_f32` |
| [KernelBench L1/05 矩阵标量乘](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/5_Matrix_scalar_multiplication.py) | `A[65536,16384]; s=3.14 → [65536,16384]` | init=[] | 8192 | — | 新契约 |
| [KernelBench L1/06 大 K GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/6_Matmul_with_large_K_dimension_.py) | `A[256,524288]; B[524288,256] → [256,256]` | init=[] | 1024.25 | 68.719 | 复用 `gemm_f32` |
| [KernelBench L1/07 小 K GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/7_Matmul_with_small_K_dimension_.py) | `A[32768,64]; B[64,32768] → [32768,32768]` | init=[] | 4112 | 137.439 | 复用 `gemm_f32` |
| [KernelBench L1/08 非整齐 GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/8_Matmul_with_irregular_shapes_.py) | `A[8205,2949]; B[2949,5921] → [8205,5921]` | init=[] | 344.236 | 286.535 | 复用 `gemm_f32` |
| [KernelBench L1/09 窄矩阵相乘、大输出](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/9_Tall_skinny_matrix_multiplication_.py) | `A[32768,32]; B[32,32768] → [32768,32768]` | init=[] | 4104 | 68.719 | 复用 `gemm_f32` |
| [KernelBench L1/10 3D×2D 矩阵乘](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/10_3D_tensor_matrix_multiplication.py) | `A[16,1024,2048]; B[2048,768] → [16,1024,768]` | init=[] | 182 | 51.54 | 新契约 |
| [KernelBench L1/11 4D einsum](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/11_4D_tensor_matrix_multiplication.py) | `A[8,256,512,256]; B[256,768] → [8,256,512,768]` | init=[] | 4096.75 | 412.317 | 新契约 |
| [KernelBench L1/12 对角向量逐行缩放](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/12_Matmul_with_diagonal_matrices_.py) | `A[4096]; B[4096,4096] → [4096,4096]` | A 为对角向量；逐行广播 | 128.016 | — | 新契约 |
| [KernelBench L1/13 对称输入矩阵乘](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/13_Matmul_for_symmetric_matrices.py) | `A[4096,4096]; B[4096,4096] → [4096,4096]` | A/B=(R+R.T)/2 | 192 | 137.439 | 复用 `gemm_f32` |
| [KernelBench L1/14 上三角矩阵乘及取上三角](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/14_Matmul_for_upper_triangular_matrices.py) | `A[4096,4096]; B[4096,4096] → [4096,4096]` | triu(A@B)；输入上三角 | 192 | 137.439 | 新契约 |
| [KernelBench L1/15 下三角矩阵乘及取下三角](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/15_Matmul_for_lower_triangular_matrices.py) | `A[4096,4096]; B[4096,4096] → [4096,4096]` | tril(A@B)；输入下三角 | 192 | 137.439 | 新契约 |
| [KernelBench L1/16 转置 A GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/16_Matmul_with_transposed_A.py) | `A[8192,2048]; B[8192,4096] → [2048,4096]` | A.T@B | 224 | 137.439 | 新契约 |
| [KernelBench L1/17 转置 B GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/17_Matmul_with_transposed_B.py) | `A[2048,8192]; B[4096,8192] → [2048,4096]` | A@B.T | 224 | 137.439 | 新契约 |
| [KernelBench L1/18 双转置 GEMM](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/18_Matmul_with_transposed_both.py) | `A[8192,2048]; B[4096,8192] → [2048,4096]` | A.T@B.T | 224 | 137.439 | 新契约 |
| [KernelBench L1/19 ReLU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/19_ReLU.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/20 LeakyReLU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/20_LeakyReLU.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/21 Sigmoid](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/21_Sigmoid.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/22 Tanh](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/22_Tanh.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/23 Softmax](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/23_Softmax.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 复用 `softmax_f32` |
| [KernelBench L1/24 LogSoftmax](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/24_LogSoftmax.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/25 Swish](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/25_Swish.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/26 GELU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/26_GELU_.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/27 SELU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/27_SELU_.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/28 HardSigmoid](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/28_HardSigmoid.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/29 Softplus](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/29_Softplus.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/30 Softsign](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/30_Softsign.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/31 ELU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/31_ELU.py) | `x[4096,393216] → [4096,393216]` | init=[1.0] | 12288 | — | 新契约 |
| [KernelBench L1/32 HardTanh](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/32_HardTanh.py) | `x[4096,393216] → [4096,393216]` | init=[] | 12288 | — | 新契约 |
| [KernelBench L1/33 BatchNorm（training）](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/33_BatchNorm.py) | `x[64,64,512,512] → [64,64,512,512]` | {'eps': 1e-05, 'momentum': 0.1, 'affine': True, 'track_running_stats': True, 'num_features': 64} | 8192.001 | — | 新契约 |
| [KernelBench L1/34 InstanceNorm](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/34_InstanceNorm.py) | `x[112,64,512,512] → [112,64,512,512]` | {'eps': 1e-05, 'momentum': 0.1, 'affine': False, 'track_running_stats': False, 'num_features': 64} | 14336 | — | 新契约 |
| [KernelBench L1/35 GroupNorm](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/35_GroupNorm_.py) | `x[112,64,512,512] → [112,64,512,512]` | {'eps': 1e-05, 'affine': True, 'num_groups': 8, 'num_channels': 64} | 14336 | — | 新契约 |
| [KernelBench L1/36 沿通道 RMSNorm](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/36_RMSNorm_.py) | `x[112,64,512,512] → [112,64,512,512]` | dim=1；eps=1e-5 | 14336 | — | 新契约 |
| [KernelBench L1/37 全张量 Frobenius 归一化](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/37_FrobeniusNorm_.py) | `x[112,64,512,512] → [112,64,512,512]` | 全张量 Frobenius | 14336 | — | 新契约 |
| [KernelBench L1/38 均值绝对值归一化](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/38_L1Norm_.py) | `x[32768,65535] → [32768,65535]` | mean(abs(x),dim=1) | 16383.75 | — | 新契约 |
| [KernelBench L1/39 L2 行归一化](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/39_L2Norm_.py) | `x[32768,65535] → [32768,65535]` | norm(p=2,dim=1) | 16383.75 | — | 新契约 |
| [KernelBench L1/40 LayerNorm](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/40_LayerNorm.py) | `x[16,64,256,256] → [16,64,256,256]` | {'eps': 1e-05, 'elementwise_affine': True, 'bias': True, 'normalized_shape': [64, 256, 256]} | 544 | — | 新契约 |
| [KernelBench L1/41 MaxPool1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/41_Max_Pooling_1D.py) | `x[64,192,65536] → [64,192,65523]` | K=8; S=1; P=4; D=3 | 6143.391 | — | 新契约 |
| [KernelBench L1/42 MaxPool2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/42_Max_Pooling_2D.py) | `x[32,64,512,512] → [32,64,511,511]` | K=4; S=1; P=1; D=1 | 4088.008 | — | 新契约 |
| [KernelBench L1/43 MaxPool3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/43_Max_Pooling_3D.py) | `x[16,32,128,128,128] → [16,32,62,62,62]` | K=3; S=2; P=1; D=3 | 4561.484 | — | 新契约 |
| [KernelBench L1/44 AvgPool1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/44_Average_Pooling_1D.py) | `x[64,128,65536] → [64,128,65537]` | K=8; S=1; P=4; count_include_pad=True | 4096.031 | — | 新契约 |
| [KernelBench L1/45 AvgPool2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/45_Average_Pooling_2D.py) | `x[16,64,2048,2048] → [16,64,186,186]` | K=11; S=11; P=0; count_include_pad=True | 16519.141 | — | 新契约 |
| [KernelBench L1/46 AvgPool3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/46_Average_Pooling_3D.py) | `x[16,32,128,128,256] → [16,32,64,64,128]` | K=3; S=2; P=1; count_include_pad=True | 9216 | — | 新契约 |
| [KernelBench L1/47 Sum（keepdim）](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/47_Sum_reduction_over_a_dimension.py) | `x[128,4096,4095] → [128,1,4095]` | dim=1；keepdim=True | 8192 | — | 新契约 |
| [KernelBench L1/48 Mean](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/48_Mean_reduction_over_a_dimension.py) | `x[128,4096,4095] → [128,4095]` | dim=1 | 8192 | — | 新契约 |
| [KernelBench L1/49 Max 值](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/49_Max_reduction_over_a_dimension.py) | `x[128,4096,4095] → [128,4095]` | max(dim=1)[0] | 8192 | — | 新契约 |
| [KernelBench L1/50 11×11 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/50_conv_standard_2D__square_input__square_kernel.py) | `x[256,3,224,224] → [256,96,55,55]` | 3→96; K=11; S=4; P=2; D=1; G=1; bias=1 | 430.727 | 53.973 | 复用 `conv2d_f32` |
| [KernelBench L1/51 Argmax 索引](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/51_Argmax_over_a_dimension.py) | `x[128,4096,4095] → [128,4095]:int64` | int64 argmax(dim=1) | 8193.999 | — | 新契约 |
| [KernelBench L1/52 Argmin 索引](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/52_Argmin_over_a_dimension.py) | `x[128,4096,4095] → [128,4095]:int64` | int64 argmin(dim=1) | 8193.999 | — | 新契约 |
| [KernelBench L1/53 Min 值](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/53_Min_reduction_over_a_dimension.py) | `x[128,4096,4095] → [128,4095]` | min(dim=1)[0] | 8192 | — | 新契约 |
| [KernelBench L1/54 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/54_conv_standard_3D__square_input__square_kernel.py) | `x[16,3,64,64,64] → [16,64,62,62,62]` | 3→64; K=[3, 3, 3]; S=1; P=0; D=1; G=1; bias=0 | 978.989 | 39.536 | 新契约 |
| [KernelBench L1/55 非方输入 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/55_conv_standard_2D__asymmetric_input__square_kernel.py) | `x[8,64,512,1024] → [8,128,510,1022]` | 64→128; K=[3, 3]; S=1; P=0; D=1; G=1; bias=0 | 3060.297 | 614.856 | 复用 `conv2d_f32` |
| [KernelBench L1/56 非方核 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/56_conv_standard_2D__asymmetric_input__asymmetric_kernel.py) | `x[8,64,512,256] → [8,128,508,250]` | 64→128; K=[5, 7]; S=[1, 1]; P=[0, 0]; D=[1, 1]; G=1; bias=0 | 753.188 | 582.615 | 新契约 |
| [KernelBench L1/57 转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/57_conv_transposed_2D__square_input__square_kernel.py) | `x[8,64,1024,1024] → [8,64,1026,1026]` | 64→64; K=3; S=1; P=0; D=1; G=1; bias=0; OP=0 | 4104.148 | 618.475 | 新契约 |
| [KernelBench L1/58 转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/58_conv_transposed_3D__asymmetric_input__asymmetric_kernel.py) | `x[16,32,16,32,64] → [16,16,18,36,70]` | 32→16; K=[3, 5, 7]; S=[1, 1, 1]; P=[0, 0, 0]; D=1; G=1; bias=0; OP=[0, 0, 0] | 108.502 | 56.371 | 新契约 |
| [KernelBench L1/59 3×3×1 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/59_conv_standard_3D__asymmetric_input__square_kernel.py) | `x[16,3,256,256,10] → [16,64,254,254,10]` | 3→64; K=[3, 3, 1]; S=1; P=0; D=1; G=1; bias=0 | 2640.163 | 35.675 | 新契约 |
| [KernelBench L1/60 非方核 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/60_conv_standard_3D__square_input__asymmetric_kernel.py) | `x[16,3,64,64,64] → [16,64,62,60,58]` | 3→64; K=[3, 5, 7]; S=1; P=0; D=1; G=1; bias=0 | 890.889 | 139.191 | 新契约 |
| [KernelBench L1/61 转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/61_conv_transposed_3D__square_input__square_kernel.py) | `x[8,48,64,64,64] → [8,48,66,66,66]` | 48→48; K=[3, 3, 3]; S=1; P=0; D=1; G=1; bias=0; OP=0 | 805.374 | 260.919 | 新契约 |
| [KernelBench L1/62 5×9 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/62_conv_standard_2D__square_input__asymmetric_kernel.py) | `x[8,32,512,512] → [8,64,508,504]` | 32→64; K=[5, 9]; S=1; P=0; D=1; G=1; bias=0 | 756.414 | 377.535 | 新契约 |
| [KernelBench L1/63 3×3 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/63_conv_standard_2D__square_input__square_kernel.py) | `x[16,16,1024,1024] → [16,128,1022,1022]` | 16→128; K=[3, 3]; S=1; P=0; D=1; G=1; bias=0 | 9184.102 | 616.062 | 复用 `conv2d_f32` |
| [KernelBench L1/64 转置 Conv1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/64_conv_transposed_1D.py) | `x[64,128,65536] → [64,128,65538]` | 128→128; K=3; S=1; P=0; D=1; G=1; bias=0; OP=0 | 4096.25 | 412.317 | 新契约 |
| [KernelBench L1/65 非方核转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/65_conv_transposed_2D__square_input__asymmetric_kernel.py) | `x[8,64,512,512] → [8,64,514,518]` | 64→64; K=[3, 7]; S=1; P=0; D=1; G=1; bias=0; OP=0 | 1032.352 | 360.777 | 新契约 |
| [KernelBench L1/66 非方输入/核 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/66_conv_standard_3D__asymmetric_input__asymmetric_kernel.py) | `x[8,3,16,128,128] → [8,64,14,124,122]` | 3→64; K=[3, 5, 7]; S=[1, 1, 1]; P=[0, 0, 0]; D=[1, 1, 1]; G=1; bias=0 | 437.733 | 68.316 | 新契约 |
| [KernelBench L1/67 Conv1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/67_conv_standard_1D.py) | `x[32,64,131072] → [32,128,131070]` | 64→128; K=3; S=1; P=0; D=1; G=1; bias=0 | 3072.062 | 206.155 | 新契约 |
| [KernelBench L1/68 非方核转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/68_conv_transposed_3D__square_input__asymmetric_kernel.py) | `x[16,32,64,64,64] → [16,64,66,68,68]` | 32→64; K=[3, 5, 5]; S=[1, 1, 1]; P=[0, 0, 0]; D=1; G=1; bias=0; OP=[0, 0, 0] | 1704.711 | 1288.49 | 新契约 |
| [KernelBench L1/69 非方输入/核转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/69_conv_transposed_2D__asymmetric_input__asymmetric_kernel.py) | `x[64,64,128,256] → [64,128,130,260]` | 64→128; K=[3, 5]; S=[1, 1]; P=[0, 0]; D=[1, 1]; G=1; bias=0; OP=[0, 0] | 1568.719 | 515.396 | 新契约 |
| [KernelBench L1/70 转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/70_conv_transposed_3D__asymmetric_input__square_kernel.py) | `x[8,48,96,96,96] → [8,24,98,98,98]` | 48→24; K=[3, 3, 3]; S=1; P=0; D=1; G=1; bias=0; OP=0 | 1985.468 | 440.301 | 新契约 |
| [KernelBench L1/71 非方输入转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/71_conv_transposed_2D__asymmetric_input__square_kernel.py) | `x[8,32,512,1024] → [8,32,514,1026]` | 32→32; K=3; S=1; P=0; D=1; G=1; bias=0; OP=0 | 1027.039 | 77.309 | 新契约 |
| [KernelBench L1/72 分组转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_.py) | `x[8,32,12,24,48] → [8,32,24,48,96]` | 32→32; K=[3, 5, 7]; S=[2, 2, 2]; P=[1, 2, 3]; D=1; G=4; bias=0; OP=[1, 1, 1] | 121.603 | 5.945 | 新契约 |
| [KernelBench L1/73 转置 Conv3D（实际 groups=1）](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/73_conv_transposed_3D_asymmetric_input_square_kernel__strided_padded__grouped.py) | `x[4,32,32,64,128] → [4,32,63,127,255]` | 32→32; K=[3, 3, 3]; S=2; P=1; D=1; G=1; bias=0; OP=0；见绑定说明 | 1124.324 | 57.982 | 新契约 |
| [KernelBench L1/74 空洞转置 Conv1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/74_conv_transposed_1D_dilated.py) | `x[32,32,131072] → [32,64,131084]` | 32→64; K=5; S=1; P=0; D=3; G=1; bias=0; OP=0 | 1536.133 | 85.899 | 新契约 |
| [KernelBench L1/75 分组空洞转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/75_conv_transposed_2D_asymmetric_input_asymmetric_kernel_strided__grouped____padded____dilated__.py) | `x[16,32,128,256] → [16,64,257,766]` | 32→64; K=[3, 5]; S=[2, 3]; P=[1, 2]; D=[2, 1]; G=4; bias=0; OP=0 | 833.021 | 8.053 | 新契约 |
| [KernelBench L1/76 空洞/步长 Conv1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/76_conv_standard_1D_dilated_strided__.py) | `x[64,64,524280] → [64,128,174758]` | 64→128; K=3; S=3; P=0; D=4; G=1; bias=0 | 13653.156 | 549.741 | 新契约 |
| [KernelBench L1/77 空洞/步长转置 Conv3D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__.py) | `x[16,32,16,32,32] → [16,64,33,65,65]` | 32→64; K=[3, 3, 3]; S=2; P=1; D=2; G=1; bias=0; OP=0 | 576.84 | 28.991 | 新契约 |
| [KernelBench L1/78 padding 转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/78_conv_transposed_2D_asymmetric_input_asymmetric_kernel___padded__.py) | `x[8,32,512,1024] → [8,32,512,1024]` | 32→32; K=[3, 7]; S=[1, 1]; P=[1, 3]; D=1; G=1; bias=0; OP=0 | 1024.082 | 180.389 | 新契约 |
| [KernelBench L1/79 空洞/步长转置 Conv1D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__.py) | `x[16,32,131072] → [16,64,262145]` | 32→64; K=3; S=2; P=1; D=2; G=1; bias=0; OP=0 | 1280.027 | 25.77 | 新契约 |
| [KernelBench L1/80 空洞非方核 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__.py) | `x[8,32,512,512] → [8,64,508,496]` | 32→64; K=[5, 9]; S=1; P=[2, 4]; D=[2, 3]; G=1; bias=0 | 748.477 | 371.542 | 新契约 |
| [KernelBench L1/81 空洞/步长转置 Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py) | `x[16,32,64,128] → [16,64,318,638]` | 32→64; K=3; S=5; P=1; D=2; G=1; bias=0; OP=0 | 808.586 | 4.832 | 新契约 |
| [KernelBench L1/82 Depthwise 3×3](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/82_conv_depthwise_2D_square_input_square_kernel.py) | `x[16,64,512,512] → [16,64,510,510]` | 64→64; K=3; S=1; P=0; D=1; G=64; bias=0 | 2040.018 | 4.794 | 复用 `conv2d_f32` |
| [KernelBench L1/83 Depthwise 3×1](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/83_conv_depthwise_2D_square_input_asymmetric_kernel.py) | `x[64,8,512,512] → [64,8,510,512]` | 8→8; K=[3, 1]; S=1; P=0; D=1; G=8; bias=0 | 1022 | 0.802 | 新契约 |
| [KernelBench L1/84 非方输入 Depthwise](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/84_conv_depthwise_2D_asymmetric_input_square_kernel.py) | `x[64,128,256,512] → [64,128,254,510]` | 128→128; K=[3, 3]; S=1; P=0; D=1; G=128; bias=0 | 8144.129 | 19.101 | 复用 `conv2d_f32` |
| [KernelBench L1/85 Depthwise 3×7](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/85_conv_depthwise_2D_asymmetric_input_asymmetric_kernel.py) | `x[32,128,128,256] → [32,128,126,250]` | 128→128; K=[3, 7]; S=[1, 1]; P=[0, 0]; D=[1, 1]; G=128; bias=0 | 1004.198 | 5.419 | 新契约 |
| [KernelBench L1/86 Depthwise＋pointwise](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/86_conv_depthwise_separable_2D.py) | `x[16,64,512,512] → [16,128,512,512]` | 64→64; K=3; S=1; P=1; D=1; G=64; bias=0; 64→128; K=1; S=1; P=0; D=1; G=1; bias=0 | 3072.033 | 73.551 | 新契约 |
| [KernelBench L1/87 Pointwise Conv2D](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/87_conv_pointwise_2D.py) | `x[16,64,1024,1024] → [16,128,1024,1024]` | 64→128; K=1; S=1; P=0; D=1; G=1; bias=0 | 12288.031 | 274.878 | 复用 `conv2d_f32` |
| [KernelBench L1/88 MinGPT tanh GELU](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/88_MinGPTNewGelu.py) | `x[8192,8192] → [8192,8192]` | 固定 tanh GELU 公式 | 512 | — | 新契约 |
| [KernelBench L1/89 Cumsum](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/89_cumsum.py) | `x[32768,32768] → [32768,32768]` | dim=1 | 8192 | — | 新契约 |
| [KernelBench L1/90 Cumprod](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/90_cumprod.py) | `x[32768,32768] → [32768,32768]` | dim=1；乘积可能下溢 | 8192 | — | 新契约 |
| [KernelBench L1/91 反向 Cumsum](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/91_cumsum_reverse.py) | `x[32768,32768] → [32768,32768]` | 反向 cumsum；dim=1 | 8192 | — | 新契约 |
| [KernelBench L1/92 Exclusive Cumsum](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/92_cumsum_exclusive.py) | `x[32768,32768] → [32768,32768]` | exclusive；dim=1 | 8192 | — | 新契约 |
| [KernelBench L1/93 Masked Cumsum](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/93_masked_cumsum.py) | `x[32768,32768]; mask[32768,32768]:bool → [32768,32768]` | bool Bernoulli(0.5) mask | 9216 | — | 新契约 |
| [KernelBench L1/94 MSE](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/94_MSELoss.py) | `predictions[32768,32768]; targets[32768,32768] → scalar` | prediction=rand×随机 scale | 8192 | — | 新契约 |
| [KernelBench L1/95 CrossEntropy](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/95_CrossEntropyLoss.py) | `predictions[32768,4096]; targets[32768]:int64 → scalar` | int64 target；cross_entropy mean | 512.25 | — | 新契约 |
| [KernelBench L1/96 SmoothL1](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/96_HuberLoss.py) | `predictions[32768,32768]; targets[32768,32768] → scalar` | smooth_l1_loss；beta=1；mean | 8192 | — | 新契约 |
| [KernelBench L1/97 SDPA](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/97_ScaledDotProductAttention.py) | `Q[32,32,512,1024]; K[32,32,512,1024]; V[32,32,512,1024] → [32,32,512,1024]` | U[0,1)；D=1024；无 mask；dropout=0 | 8192 | 1099.512 | 复用 `sdpa_f32` |
| [KernelBench L1/98 KLDiv batchmean](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/98_KLDivLoss.py) | `predictions[16384,16384]; targets[16384,16384] → scalar` | softmax→log(pred)→KL batchmean | 2048 | — | 新契约 |
| [KernelBench L1/99 TripletMargin](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/99_TripletMarginLoss.py) | `anchor[32768,8192]; positive[32768,8192]; negative[32768,8192] → scalar` | {'margin': 1.0, 'p': 2.0, 'eps': 1e-06, 'swap': False, 'size_average': None, 'reduce': None, 'reduction': 'mean'} | 3072 | — | 新契约 |
| [KernelBench L1/100 Hinge（最后维广播）](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/100_HingeLoss.py) | `predictions[32768,32768]; targets[32768] → scalar` | target=[32768]，±1，最后维广播 | 4096.125 | — | 新契约 |


## 7. 本版核对与未完成项

已静态核对：100/100 上游 blob、逐题 SHA、编号 1–100 唯一完整、输入/输出/状态字节数、参数实际绑定、JSON/Markdown 与试点引用；ARM 已安装模块签名与初始化源码仅用于核验默认值。文档检查使用 `git diff --check` 和 JSON 解析，临时提取/检查脚本与目标端记录保存在忽略的 experiments/local/kernelbench_l1_inventory_01/。

未完成：原尺寸 CPU 参考执行、算子正确性、实测内存/耗时/带宽、任务适配与候选、起点生成和开放算法搜索；对应状态均未运行或为 null。文档核对不作为算子验收。

默认实现参考：[PyTorch v2.8.0 Conv](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/conv.py)、[Normalization](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/normalization.py)、[Pooling](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/pooling.py)、[CrossEntropy](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.cross_entropy.html)。
