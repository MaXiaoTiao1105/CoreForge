# Conv2D / Attention 场景候选与新会话入口

核验日期：2026-11-18。当前已验收 GEMM/Softmax，尚未实现 Conv2D/Attention。本文件是下一阶段的来源调查和对齐材料，未注册新任务、实现新 kernel 或启动模型测试。

## 场景来源与建议

建议先做一个 Conv2D，再做一个 Attention，各自完成任务契约、naive C++、原生 CPU 参考、正确性和完整计时后，再讨论真实模型轮数。目标仍是在固定预算内尽可能超过匹配的 PyTorch CPU；是否提速由实测决定，不把提速作为框架正确性的必要条件。

### Conv2D：优先使用 PyTorch 2.8.0 官方 CPU microbenchmark

来源：[configs.py 的 Conv2D / Pointwise 配置](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/operator_benchmark/pt/configs.py#L50) 与 [conv_test.py 的实际 forward](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/operator_benchmark/pt/conv_test.py#L49)。配置明确包含 device=cpu，与当前安装的 PyTorch 2.8.0 版本一致。

| 候选（待确认） | 输入 N,C,H,W | 输出通道 | kernel | stride / pad / groups | 输出 N,C,H,W | 来源 |
|---|---|---:|---|---|---|---|
| C1：空间卷积 | 1,256,16,16 | 256 | 3×3 | 1 / 0 / 1 | 1,256,14,14 | conv_2d_configs_short 原配置的 CPU 分支 |
| C2：逐点卷积 | 1,256,16,16 | 256 | 1×1 | 1 / 0 / 1 | 1,256,16,16 | conv_2d_pw_configs_short 原配置的 CPU 分支 |

两题均保留原 nn.Conv2d 的 bias=True、dilation=1、zero padding、FP32、连续 NCHW 输入和 OIHW 权重，前向推理、不计算梯度。不能漏掉 bias 而仍称完全沿用原语义。建议 C1 作为首题；C2 可用于复用 GEMM 能力和回归，但不能只测 C2 就声称覆盖空间卷积。

下一会话需对齐 C ABI、输入/权重/bias 的生成范围和种子、rtol/atol、输出/临时空间责任，以及原生 ATen CPU 调用（可从 at::conv2d 对齐 Python nn.Conv2d）。不应随意强制 PyTorch 退回慢后端；确认运行时线程和实际调用边界。候选的 im2col、packing、内部布局转换和分配/释放均计入；若做预打包模式，必须另立双方一致的任务契约。

### Attention：明确 KernelBench 原题与 CPU 改编

固定来源版本：KernelBench `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`。

- [level1/97_ScaledDotProductAttention.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/97_ScaledDotProductAttention.py)：直接调用 functional.scaled_dot_product_attention，Q/K/V 各为 `[32,32,512,1024]`；最后一维 1024 是每头维度。文件 SHA-256：`a07ca5135657c2ea29f7b7a66ec1815560858ad69fa88221bfc0f82bd5648091`。
- [level3/43_MinGPTCausalAttention.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level3/43_MinGPTCausalAttention.py)：是带 QKV / 输出投影和 bias 的完整 causal 模块，B=128、T=512、C=768、heads=8、max_seqlen=1024，两处 dropout=0。它不是纯 SDPA，不能去掉投影后仍称原题。文件 SHA-256：`9d280c98c015edca0e7e521594380f9def43fdea7bbd95f5f71ff83689632900`。

level1/97 原尺寸仅 Q/K/V 就约 6 GiB（FP32），显式 scores 另约 1 GiB，算术量约 1.10 TFLOP；这些是按 shape 计算的容量/算术估算，不是 ARM 实测。当前单核朴素起点不宜未经可行性检查直接跑原题；KernelBench 的 GPU 评测结果也不能移作本项目 CPU 成绩。

如用户允许缩小尺寸，可提出以下 **KernelBench 97 语义的 CPU 改编候选**，不能标成原题原尺寸结果：

| 候选（待确认） | Q / K / V shape `[B,H,L,D]` | 因果 / mask / dropout | 用途 |
|---|---|---|---|
| A1 | [1,4,128,64] | false / none / 0 | 先验收纯 SDPA 的小任务与完整闭环 |
| A2 | [1,8,512,64] | false / none / 0 | A1 通过后再检查较长序列与中间矩阵成本 |

建议纯 SDPA 先行：`softmax(QKᵀ / sqrt(D))V`，FP32，连续独立 Q/K/V，无投影、无残差、无 LayerNorm。参考是 PyTorch CPU SDPA 的正常分派，额外朴素/高精度实现仅用于正确性交叉检查；不得把人工分解后更慢的 PyTorch 路径冒充其最快默认 CPU 实现。若选完整模块则必须连同投影等全部纳入 ABI、计时和校验。mask/causal/GQA、非连续布局和其他 dtype 留待明确的后续任务。

本次检查的 [PyTorch benchmarks/transformer/sdpa.py](https://github.com/pytorch/pytorch/blob/main/benchmarks/transformer/sdpa.py) 默认设备为 CUDA，实际前/反向基准调用 CUDA profiling 计时；不能仅因存在通用 Timer 函数就称它是官方 CPU benchmark。本次未完成官方 CPU Attention 场景的全面检索；新会话可继续找更合适的官方 CPU 原场景，优先避免改 shape。上表是备选，不是场景已经定案。

## 实现和验收边界

1. 先把每题来源链接/版本、原始与改编差异、完整语义、shape/dtype/布局、种子/容差、CPU 参考和计时范围列清，与用户确认；之后才绑定稳定任务号 CONV2D_01 / ATTENTION_01。不要抢先批量接入两个算子或注册不可用路线。
2. 新算子起点由朴素循环手写 C++17，不调用任何外部优化算子库；基础标准内存/标量数学与 NEON/SVE intrinsics 仍允许。naive 源码先供用户审阅，再冻结 SHA。不得从现有 GEMM/Softmax best 或历史 run 拼出“naive”。模型后续可手写优化或复用本项目手写组件，但不能调用外部库。
3. 每次只实现一个边界清楚的小功能，固定 extern C ABI、预检和错误反馈；在 ARM 做必要的边界/尾部/语义正确性和已有 GEMM/Softmax 相关回归，再提交推送独立 codex/ 分支。诊断脚本不提交，正式功能与必要测试提交。
4. 正式模型运行前再确认任务数、轮数、模型/推理强度和服务配置，不根据历史默认启动付费调用。新 run 独立 start/admission/loop，不改旧预算；角色隔离、每轮单计划单候选、五种子正确性、九次计时、反序双次确认、修复限额、换路和 best 保护不变。诊断实验单条命令限 10 秒，正式运行按明确配置执行。

## 可复制的新会话 prompt

```text
继续 CoreForge 的 Conv2D / Attention 扩展。先阅读项目 AGENTS.md、README.md、doc/09_algorithm_routes_and_roadmap.md、doc/11_conv2d_attention_handoff.md，以及 experiments/naive_cpp_four_round_01/report.md 和 results.json，核对实际 Git/worktree/ARM 状态。

查看目录 /Users/fzy/Desktop/CoreForge（保持 detached）；开发 worktree /Users/fzy/.codex/worktrees/independent-gemm-workloads/CoreForge。最新成果在 codex/naive-results-and-expansion；从它的实际最新已验收提交另开 codex/ 功能分支，保留累计代码，不从旧 main 开始。ARM 目标 armv8_sve_codex，当前可用 SSH 别名 armv8_sve；目录 /mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge。编译/性能只在 ARM 做。

已完成 GEMM/Softmax C++17 手写 naive 起点八题各四轮，8/8 有确认提升，6/8 超过 PyTorch CPU；SOFTMAX_04 正式结果与漂移补测分列。Conv2D/Attention 尚未实现。现在先查找并核实 KernelBench 或 PyTorch 官方 CPU benchmark 的合适场景，给出原始链接/固定版本、完整计算语义、shape/dtype/布局、参数、bias/mask/dropout/投影范围、CPU 参考调用和资源估算。先看 11 中候选，也继续找有明确 CPU 配置的 Attention 来源；如缩小 KernelBench shape，必须标成 CPU 改编并让我确认。

请先用不超过三句话说明目标、动作、交付并等待确认；确认后开展场景检索和短可行性检查，提出最小的下一步（建议一题 Conv2D，再一题纯 SDPA），和我对齐任务契约、容差、C ABI、朴素 C++ 源码及验收样例，场景确认后才实现。不要本轮直接铺开全部题目或启动付费模型。

起点必须是真正 naive 手写循环，不是历史 run 的 start/best。候选禁止 BLAS/oneDNN/ACL/SLEEF/SVML 等外部优化库；标准标量数学/内存工具及 intrinsics 允许。PyTorch CPU 参考保留正常优化后端。双方线程/CPU/完整计时范围匹配，packing、内部转换和 workspace 成本不能藏在计时外。

按“小步实现→ARM 必要测试与回归→Git 提交推送”推进，不合并 main。诊断脚本放独立 experiments/local/，不提交，单条诊断命令最多 10 秒。正式运行的轮数和服务配置稍后由我确认提供；保留旧 run，新运行独立状态，不改旧预算。保持角色隔离、源码/反馈 SHA 绑定、每轮单候选、正确性、反序双次确认、预算、限额修复和 best 保护；目标是有限轮次内尽可能超过该场景 PyTorch CPU，结论依据实测，不要求每题必须提速。
```
