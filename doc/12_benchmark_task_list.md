# CoreForge 统一评测题单

更新日期：2026-11-18。**Conv2D 和纯 SDPA Attention 各五题已通过 ARM 离线验收。**

本题单统一保存 4 道 GEMM、4 道 Softmax，以及5 道 Conv2D、5 道纯 SDPA Attention，共 18 道独立题目。已有 8 题保留实际任务编号、规格和验收历史；十道新题均有固定任务编号。旧 `GEMM_01` 是包含同样四个 GEMM workload 的历史聚合入口，不另算一道题。

目标是用少量题目覆盖不同的计算与访存结构，并让每题都有明确出处或明确的工程设计理由。它不是四类算子的完整工业覆盖，也不代表在运行整个 KernelBench、oneDNN 或 PyTorch benchmark 套件。

## 1. 来源、参考实现与候选的区别

- **题目来源**决定计算语义、shape 及参数的出处。来源包括 PyTorch 官方 CPU microbenchmark、oneDNN 的模型形状/参数测试，以及项目自建的工程样例。
- **性能参考**统一是目标 ARM 上 PyTorch CPU 的正常后端分派；不强制关闭其优化库。
- **候选实现**由本项目手写 C++17 / C11，禁止 BLAS、oneDNN、ACL、SLEEF、SVML 等外部优化库；允许标准内存工具、标量数学与目标支持的 intrinsics。采用 oneDNN 的题目形状不表示允许候选调用 oneDNN。
- 本版全部题目为 FP32、前向、单线程优先。多线程是后续运行配置；BF16/FP16、其他外部布局、反向与融合模块不在本版题单中暗自加入。

### 固定来源索引

| 标识 | 固定来源及定位 | 实际提供的依据 |
|---|---|---|
| P1 | PyTorch **v2.8.0**：[configs.py](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/operator_benchmark/pt/configs.py)、[conv_test.py](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/operator_benchmark/pt/conv_test.py) | Conv2D / pointwise 的 short、long 配置，明确包含 device=cpu；forward 使用 nn.Conv2d，默认 bias=True |
| P2 | PyTorch **v2.8.0**：[softmax_test.py](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/operator_benchmark/pt/softmax_test.py) | `softmax_two_dims_configs` 中 `[128,128,1]`、`[32,1024,1]`、`[700,23258,1]` |
| D1 | oneDNN **9f896275a46d62f266761cee6a7cc95c3ee4237f**：[shapes_mobilenet_dw](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/inputs/conv/shapes_mobilenet_dw) | MobileNet depthwise 各层的尺寸与卷积几何参数 |
| D2 | 同一 oneDNN 提交：[shapes_dilated](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/inputs/conv/shapes_dilated) | 分组、空洞等参数测试；本版选 `dilated_conv:23` |
| D3 | 同一 oneDNN 提交：[shapes_transformer](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/inputs/sdpa/shapes_transformer) | Encoder-style、LLaMA-2-7B-style prefill/decode 的 SDPA 形状 |
| D4 | 同一 oneDNN 提交：[shapes_llm](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/inputs/sdpa/shapes_llm) | LLaMA-3-8B-style GQA decode 形状；名称按上游标注，不表示运行完整模型 |
| D5 | 同一 oneDNN 提交：[shapes_basic](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/inputs/sdpa/shapes_basic)、[driver_sdpa.md](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/doc/driver_sdpa.md) | 非方阵 `Mha-B1-H2-D64-Q64-KV513` 形状，以及广播加性 mask 的接口 |
| D6 | 同一 oneDNN 提交：[driver_softmax.md](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/doc/driver_softmax.md) | 文档中的 `FWD_D, f32, axis=1, 256x1000` 示例 |
| L1 | 本项目 [GEMM_01.py](../tasks/GEMM_01.py) 与 [独立任务归档](../experiments/independent_gemm_tasks_01/README.md)，已有成果基线 **5539a92** | 既有四个 GEMM 工程样例的实际规格；没有追溯到外部原题，不补称为某工业模型原尺寸 |

oneDNN 形状文件不是完整固定的运行配置，dtype、layout、bias/mask 等选项需要一起指定。特别是其 [SDPA 驱动源码](https://github.com/uxlfoundation/oneDNN/blob/9f896275a46d62f266761cee6a7cc95c3ee4237f/tests/benchdnn/sdpa/sdpa.cpp) 明确在 CPU engine 下跳过；本版 Attention 因而标为**上游形状的 CPU 移植**，不称为 oneDNN 官方 CPU 原题。

## 2. GEMM：已有四题，规格保持不变

共同语义为 `C[M,N] = A[M,K] @ B[K,N]`，FP32、连续 row-major，无转置、bias 或激活。输入/输出分别为 `[M,K]`、`[K,N]`、`[M,N]`；参考为原生 `at::mm_out`。

| 任务 | M / N / K | 为什么选这个场景 | 来源与工业依据的边界 |
|---|---|---|---|
| [GEMM_02](../tasks/GEMM_02.py) | 256 / 256 / 256 | 规则方阵，观察常规分块、打包与微内核的基础收益 | L1：项目自建工程基线；不声明是某公开 benchmark 的原题 |
| [GEMM_03](../tasks/GEMM_03.py) | 1 / 4096 / 4096 | 单行矩阵乘，模拟 decode 中向量乘权重矩阵的结构，与大 batch GEMM 的复用不同 | L1：decode-style 结构样例；未绑定具体模型层或工业库原始用例 |
| [GEMM_04](../tasks/GEMM_04.py) | 1024 / 256 / 256 | 长矩形，覆盖非方阵的复用、缓存及分块方向 | L1：项目自建矩形样例，不补造外部出处 |
| [GEMM_05](../tasks/GEMM_05.py) | 257 / 319 / 127 | 不整齐的三个维度，检查分块和向量尾部，不让成绩只依赖对齐尺寸 | L1：工程边界题，不宣称对应一个典型工业模型 |

沿用现有容差 `rtol=1e-4, atol=1e-5`，输入为现有任务生成的正态随机数乘 0.1。原始输入规则、任务 SHA、naive 源码和正式结果不因题单整理而修改。

## 3. Softmax：已有四题，规格保持不变

共同语义为 `Y = softmax(X, dim=1)`，X/Y 均为二维连续 row-major FP32，不原地覆盖；参考为原生 `at::softmax_out(dim=1)`。

| 任务 | X / Y shape | 为什么选这个场景 | 来源与改编 |
|---|---|---|---|
| [SOFTMAX_01](../tasks/SOFTMAX_01.py) | `[128,128]` | 多行短归约，观察固定开销及行间处理 | P2：保留来源尺寸和 dim=1 |
| [SOFTMAX_02](../tasks/SOFTMAX_02.py) | `[32,1024]` | 较少行、较宽归约，与短行的向量化/归约平衡不同 | P2：保留来源尺寸和 dim=1 |
| [SOFTMAX_03](../tasks/SOFTMAX_03.py) | `[256,1000]` | 中等行数、非 2 的幂归约宽度，覆盖尾部与归约 | D6：保留文档示例的形状、FP32 和 axis=1 |
| [SOFTMAX_04](../tasks/SOFTMAX_04.py) | `[700,23258]` | 很宽的归约及较大工作集，覆盖访存与数值累加压力 | P2：保留来源尺寸和 dim=1；已有时段漂移记录必须单独说明 |

沿用容差 `rtol=2e-5, atol=2e-6`，以及有限、非负、每行归一化的现有检查。来源的随机填充不替代 CoreForge 已有的五组正确性输入：普通随机、等值、正负大值、明显峰值和宽范围随机；详见 [既有来源说明](07_softmax_workloads.md) 与 [任务契约](../tasks/_single_softmax_task.py)。

最新八题实测见 [naive C++ 归档](../experiments/naive_cpp_four_round_01/report.md) 和 [results.json](../experiments/naive_cpp_four_round_01/results.json)。这些是已完成成果，SOFTMAX_04 的正式测量与独立漂移补测不得混合替换。

## 4. Conv2D：五道评测任务

共同语义是 PyTorch Conv2D 的二维 cross-correlation（不翻转权重），零填充、前向推理；无 BN、激活、残差、转置卷积或反向。X/Y 是连续 NCHW FP32，W 是连续 `[Cout,Cin/G,Kh,Kw]` FP32，bias 若存在则为 `[Cout]` FP32。参数 K/S/P/D/G 分别为 kernel / stride / 对称 padding / PyTorch dilation / groups；表中单个数表示高宽相同。

| 任务 | 场景 | X → Y（NCHW） | K / S / P / D / G | bias | 为什么选、来源及变更 |
|---|---|---|---|---|---|
| CONV2D_01 | 普通 3×3 | `[1,256,16,16] → [1,256,14,14]` | 3 / 1 / 0 / 1 / 1 | 有 | P1 `conv_2d_configs_short` 的 CPU 原配置；覆盖空间滑窗与通道归约，可与 pointwise 区分；尺寸和默认 bias 均保留 |
| CONV2D_02 | 1×1 pointwise | `[1,256,16,16] → [1,256,16,16]` | 1 / 1 / 0 / 1 / 1 | 有 | P1 `conv_2d_pw_configs_short` 的 CPU 原配置；覆盖通道混合和 GEMM 式复用；不能只用这题代表空间卷积 |
| CONV2D_03 | batch＋下采样 | `[4,128,32,32] → [4,256,15,15]` | 3 / 2 / 0 / 1 / 1 | 有 | P1 `conv_2d_configs_long` 中 IC128/OC256/S2 的原组合；覆盖 batch>1、stride=2 和输出边界，未缩小尺寸 |
| CONV2D_04 | MobileNet depthwise | `[1,32,112,112] → [1,32,112,112]` | 3 / 1 / 1 / 1 / 32 | 无 | D1 `mobilenet:conv2_1/dw`；保留模型相关形状与几何参数，覆盖低通道复用、较大空间访问和 padding；补选 FP32/NCHW/无 bias/推理配置 |
| CONV2D_05 | grouped＋dilated | `[2,192,11,11] → [2,128,7,7]` | 3 / 1 / 1 / 3 / 2 | 无 | D2 `dilated_conv:23` 原形状；覆盖分组映射、空洞寻址和较小非整齐空间；属于工业库参数测试，不称某模型层原尺寸；补选 FP32/NCHW/无 bias/推理配置 |

五题都保留来源尺寸，不需要批准缩小 KernelBench 或 ResNet batch。D1/D2 原文件只固定形状与几何参数；本版把完整运行选项固定为 `FWD_I, dt=f32, bias=none, plain NCHW input/output, plain OIHW weight, post-ops=none`，不假称复制了来源的一套完整默认运行。D2 的 `dh2` 是 oneDNN 的空洞计数，对应 PyTorch dilation=3，输出 7×7 与此换算一致。

参考调用：`F.conv2d(X,W,bias,stride=S,padding=P,dilation=D,groups=G)`，原生驱动调用 `at::conv2d`。验收容差统一为 `rtol=1e-4, atol=1e-5`；实现验收时同时记录最大误差，不因候选失败自动放宽。

随机输入规则是 CoreForge 提案：X 用 `[0,1)` 均匀 FP32；W 用 `[-1/sqrt(fan_in),1/sqrt(fan_in)]` 均匀 FP32；有 bias 时使用相同区间，`fan_in=(Cin/G)*Kh*Kw`。P1 与默认 nn.Conv2d 的范围一致；D1/D2 不宣称复现 oneDNN 的原始填充器。边界验收另覆盖零输入、非零 bias、padding、stride、group 隔离与 dilation。

## 5. Attention：五道评测任务

范围固定为**纯 SDPA 核心**：`O = softmax(QK^T / sqrt(D) + M) V`，softmax 沿 KV 序列维归约；不包含 QKV/输出投影、可学习 bias、RoPE、ALiBi、softcap、残差、LayerNorm 或反向；dropout_p=0。mask 只是 attention 分数的遮挡，不是投影 bias。

配置记为 `(B,Hq,Hkv,Lq,Lkv,D)`。Q=`[B,Hq,Lq,D]`，K/V=`[B,Hkv,Lkv,D]`，O=`[B,Hq,Lq,D]`；Dq=Dk=Dv；外部全部是独立连续 BHLD FP32。

| 任务 | 场景 | `(B,Hq,Hkv,Lq,Lkv,D)` | mask / causal / GQA | 为什么选、来源及变更 |
|---|---|---|---|---|
| ATTENTION_01 | Encoder 非因果 MHA 核心 | `(1,12,12,384,384,64)` | mask=None；causal=false；GQA=false | D3 encoder 12-head 原形状；覆盖双向、方阵、多头 SDPA。保留尺寸，移植 CPU 与 K 外部布局 |
| ATTENTION_02 | Causal prefill 核心 | `(1,32,32,512,512,128)` | 左上对齐下三角；causal=true；GQA=false | D3 LLaMA-2-7B prompt 512 原形状；覆盖因果屏蔽、较宽 head 和较大中间矩阵。causal 是本版明确选定的 driver 选项；不含完整 LLaMA 模型 |
| ATTENTION_03 | MHA 单 token decode 核心 | `(1,32,32,1,513,128)` | mask=None；全部 513 个 KV 有效；causal=false；GQA=false | D3 decode 513 原形状；单 query、大 KV 访问、奇数 KV 尾部，与 prefill 的复用不同。只读已准备好的 KV，不含 cache 更新 |
| ATTENTION_04 | GQA 单 token decode 核心 | `(1,32,8,1,385,128)` | mask=None；全部 KV 有效；causal=false；GQA=4:1 | D4 `Llama3-8B-Decode-385` 原形状；覆盖现代 LLM 的 KV-head 共享。每相邻 4 个 query heads 共用一个 KV head，不在计时外扩展 KV |
| ATTENTION_05 | 非方阵＋padding mask | `(1,2,2,64,513,64)` | FP32 加性 mask `[1,1,1,513]`，前497项0、末16项 -inf；causal=false；GQA=false | D5 `Mha-B1-H2-D64-Q64-KV513` 原形状，覆盖 Lq≠Lkv、广播 mask 与奇数尾部；**末16项屏蔽是 CoreForge 选定规则，不是来源既定输入**。是 cross-attention 形状测试，不宣称来自某完整跨模态模型 |

五题均未缩小来源尺寸，但属于 CPU 移植：oneDNN 原 driver 的 K 采用 `[B,Hkv,D,Lkv]`，本版改成 PyTorch SDPA 常用的连续 `[B,Hkv,Lkv,D]`。FP32、causal 和 mask 选项是本版明确选择；不能把 shape 文件当作固定了所有选项的 CPU 原题。

ATTENTION_03/04 不能直接设 `is_causal=True`：当 Lq=1 时，PyTorch 默认左上对齐 causal 只留下第一个 key，不符合当前 token 可访问全部已有 KV 的语义。ATTENTION_05 每行至少有497个可见 key，不包含全 mask 行。

参考为 PyTorch CPU 的正常 `F.scaled_dot_product_attention` / 原生 `at::scaled_dot_product_attention`，`dropout_p=0.0, scale=None`，其余选项严格按上表；GQA 使用 `enable_gqa=True`。PyTorch v2.8.0 [正常 math 路径源码](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/attention.cpp) 含 GQA 的 KV 扩展处理；若正常分派内部使用该路径，其代价计入参考。不得为性能比较人工强制选择慢路径或在计时外替它扩展 KV。目标 ARM 的实际可用性与分派需在实现验收时验证；遇到不支持要报告阻断，不静默改成非 GQA。

验收容差为 `rtol=1e-4, atol=1e-5`；Q/K/V 用独立标准正态 FP32，属于 CoreForge 输入生成规则，不宣称复现 oneDNN 填充器。还需检查输出有限、全零 V、稳定 softmax、大分值、因果未来位置隔离、padding key 隔离及 GQA head 映射；小尺寸 FP64 分解只作正确性交叉检查，不作性能基线。

## 6. 资源估算与未选 KernelBench 原题的理由

下表为解析 shape 得到的单次前向估算，**不是 ARM 耗时实测或超时保证**。FMA 按2 FLOPs；Conv 忽略 bias 加法，SDPA 只统计两次稠密矩阵乘，不含 exp/归约/mask；因果实现可以跳过三角区，所以仍用稠密量作统一上界尺度。MiB=2^20字节。

| 新题 | GFLOP | 输入＋权重/偏置＋输出 MiB（Attention 为 Q/K/V/O） | 单份完整 scores MiB |
|---|---:|---:|---:|
| CONV2D_01 | 0.2312 | 2.692 | — |
| CONV2D_02 | 0.03355 | 0.751 | — |
| CONV2D_03 | 0.5308 | 4.005 | — |
| CONV2D_04 | 0.007225 | 3.064 | — |
| CONV2D_05 | 0.02168 | 0.647 | — |
| ATTENTION_01 | 0.4530 | 4.500 | 6.750 |
| ATTENTION_02 | 4.2950 | 32.000 | 32.000 |
| ATTENTION_03 | 0.008405 | 16.063 | 0.0626 |
| ATTENTION_04 | 0.006308 | 3.039 | 0.0470 |
| ATTENTION_05 | 0.01681 | 0.5635；mask 另0.0020 | 0.2505 |

实际峰值还包括正确性参考副本、库 workspace、候选中间空间；同时保存 scores 与 probabilities 时可能有两份矩阵。每个种子可顺序验证，不需要五份输入同时常驻。Conv 的 im2col、packing、内部布局转换与 workspace 分配/释放必须计入完整调用。

KernelBench 固定版本 **423217d9fda91e0c2d67e4a43bf62f96f6d104f1** 也包含可用语义，但本版不强行把全部题目换成其原尺寸：

- [L1/63 标准卷积](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/63_conv_standard_2D__square_input__square_kernel.py)：X=`[16,16,1024,1024]`、Cout=128，约616 GFLOP、X/W/Y约8.97 GiB；本版用官方 CPU 配置先覆盖同类基础空间卷积。
- [L1/97 SDPA](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/97_ScaledDotProductAttention.py)：Q/K/V=`[32,32,512,1024]`，每头D=1024，约1.10 TFLOP、Q/K/V为6 GiB；本版选多个结构有差异、规模较适中的有出处形状。实际时间差未经 ARM 实测，不能把 FLOP 比直接当耗时比。
- [L3/43 MinGPT](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level3/43_MinGPTCausalAttention.py) 包含投影；[L3/50 ReLU Attention](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level3/50_ReLUSelfAttention.py) 使用 ReLU 代替 softmax，计算范围/数学语义不同于本版纯 SDPA，不能删减后仍按原题命名。

这不是因输入大而排除整个 KernelBench，也不是说其题目没有代表性。本版先形成可解释的18题；大尺寸压力题、非方核卷积、channels_last、BF16/FP16、完整 MHA/Transformer 与更长上下文留到独立扩展，不在当前五题限制下混入。

## 7. 实施与验收约定

1. 用户确认了十道新题的编号、语义、参数、容差和 CPU 移植选项。
2. 确认后按一个边界清楚的小功能推进：先 Conv2D，再 Attention；每类先完成一题端到端任务契约、固定 extern C ABI、真正手写 naive C++、PyTorch CPU 原生参考和必要测试，再逐题补齐其余已确认场景，不一次铺开两类实现。
3. 验收同时覆盖题目完整 shape 和必要的小尺寸边界；不能只用小尺寸通过就称原题已验收。输出分配、返回值生命周期及完整计时边界须一致，不把人为额外拷贝只加到参考一侧。
4. 编译、正确性与性能只在 ARM 做。诊断代码独立放 experiments/local/，每条诊断命令最多10秒；若完整 shape 超时，保留阻断证据，与用户重新确认评测超时或尺寸，不静默改题。
5. 五种子正确性、九组计时、反序双次确认、源码/反馈 SHA 绑定、角色隔离、显式预算、修复限额和不可变 best 继续沿用。不得把历史 start/best 当新算子的 naive。
6. 真实模型实验前展示 naive 源码与验收样例，确认并冻结 task/source SHA。模型仍拟沿用 gpt-6.1-terra/high；API、正式题数及轮数由用户另行确认。本题单不授权付费运行，不修改旧 run，不合并 main。

## 8. ARM 离线验收

十题均使用原尺寸、ARM CPU 0 单线程、PyTorch 2.8.0+cpu 和 C++17。每题通过编译、符号、ABI、最小正确性预检和五种子正确性检查。下表为九组交替测量的中位数。双方在调用内分配和释放输出，内部转换及工作空间计入耗时。

| 任务 | naive C++ ms | PyTorch CPU ms | 最大绝对误差 |
|---|---:|---:|---:|
| [CONV2D_01](../tasks/CONV2D_01.py) | 283.598454 | 4.104474 | 2.801e-6 |
| [CONV2D_02](../tasks/CONV2D_02.py) | 124.522912 | 0.726362 | 4.768e-7 |
| [CONV2D_03](../tasks/CONV2D_03.py) | 654.661372 | 9.268312 | 2.861e-6 |
| [CONV2D_04](../tasks/CONV2D_04.py) | 7.035756 | 1.841742 | 2.980e-7 |
| [CONV2D_05](../tasks/CONV2D_05.py) | 24.178131 | 0.611150 | 1.669e-6 |
| [ATTENTION_01](../tasks/ATTENTION_01.py) | 79.453122 | 14.674786 | 5.960e-7 |
| [ATTENTION_02](../tasks/ATTENTION_02.py) | 404.013579 | 120.590534 | 1.371e-6 |
| [ATTENTION_03](../tasks/ATTENTION_03.py) | 1.595705 | 0.540641 | 4.843e-7 |
| [ATTENTION_04](../tasks/ATTENTION_04.py) | 1.189944 | 2.641152 | 3.874e-7 |
| [ATTENTION_05](../tasks/ATTENTION_05.py) | 2.929862 | 0.590120 | 4.768e-7 |

手写起点见 [直接卷积](../candidates/conv2d_naive.cpp) 和 [SDPA 点积、稳定 softmax 与加权求和](../candidates/attention_naive.cpp)。分派探测观察到 GQA 使用 PyTorch CPU math 路径，其余四道 SDPA 使用 CPU flash attention 路径。CONV2D_03 候选 PMU 采集超时，记录为 `unknown`，该题的正确性和九组计时均通过。

每类首题通过 `bench/run_task.py` 的本地 mock，覆盖起点接纳、角色请求、P3 绑定、限额内编译修复及 best 快照核验。Conv2D 首题还覆盖预算内换路。ARM 共通过 177 项自动测试，包含反序双次确认、修复限额及 GEMM/Softmax 回归。已有任务、原生驱动、naive 源码和八题结果归档与 `aa61ab9` 一致。

ARM 原始记录在 `experiments/local/operator_acceptance_01/`，包含 `results.jsonl`、预检、mock 记录和十题 SHA 校验 `audit.json`。下方命令复现单题评测，`--run-dir` 使用新目录。

```sh
python3 bench/run_gemm.py --task tasks/CONV2D_01.py \
  --candidate candidates/conv2d_naive.cpp \
  --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 --timeout 8 \
  --run-dir experiments/local/conv2d_01_reproduction
```

正式模型实验的 API、显式轮数和 task/source SHA 冻结待用户确认。
