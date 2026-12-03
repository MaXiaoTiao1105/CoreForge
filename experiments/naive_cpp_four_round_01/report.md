# 从 naive C++ 出发：八题各四轮实测

状态：全部完成。八个起点均为用户确认的 naive C++，没有使用历史 run 的 start/best。候选核心算法手写，外部优化库禁用。

## 配置与起点

- GEMM_02–05 使用 tests/fixtures/candidates/gemm_naive.cpp：直接 i/j/k 点积；Softmax_01–04 使用 tests/fixtures/candidates/softmax_naive.cpp：标量 max→expf→sum→归一化。两个算子各自共享一份 naive 源码，任务形状分别独立。
- GEMM SHA：9ab44dc420c5cfe994628d61520044badaee5f6169d5d4937b39e979e46baeaa；Softmax SHA：24fdcd3f47f304512429b62884f4afb5d759467a81bcd5e85b12d050d742bc2c。每次启动检查源码及任务 SHA，接纳状态再检查 start 引用。
- ARM armv8_sve_codex，CPU 0，单线程，g++/C++17，-O3/-march=native，PyTorch CPU 2.8.0；调用配置 gpt-6.1-terra/high，每题明确四轮，评测子进程超时8秒，模型超时600秒。
- 固定代码 ab8d8fe，前序手写约束及 naive 起点提交 e3eb5df。naive 指源码结构；保留相同编译器优化，不人为禁止自动向量化。
- run_batch.py 将 execution_configuration.json 中的明确 task/start-source/round-budget/hw-profile/cores/timeout 传给正式 bench/run_task.py；八题顺序运行，各自新建 start/admission/loop。凭据只经 stdin/environment 注入。
- 候选允许基础标准内存工具、标量数学函数以及直接 NEON/SVE intrinsic；拒绝外部算子/向量数学库、外部头文件、动态加载与外部执行。PyTorch只作Harness参考。源码与编译后外部符号均检查；这些检查不等于对独立作者身份或算法语义的形式化证明。

## 实测结果

相对 naive=start/best；相对 PyTorch=与该 best 匹配测量的 PyTorch/best。双次确认针对旧 best；PyTorch比值来自同次完整算子测量。

| 任务 | 新 run | naive ms | best ms | 相对 naive | 相对 PyTorch | 确认提升轮数 |
|---|---|---:|---:|---:|---:|---:|
| GEMM_02 | [run_10](../../runs/armv8_sve_codex/GEMM_02/run_10/report.md) | 12.698106 | 0.712583 | 17.820× | 0.980× | 2/4 |
| GEMM_03 | [run_04](../../runs/armv8_sve_codex/GEMM_03/run_04/report.md) | 64.359941 | 2.328061 | 27.645× | 0.916× | 2/4 |
| GEMM_04 | [run_04](../../runs/armv8_sve_codex/GEMM_04/run_04/report.md) | 51.195612 | 2.706390 | 18.917× | 1.097× | 1/4 |
| GEMM_05 | [run_04](../../runs/armv8_sve_codex/GEMM_05/run_04/report.md) | 5.930720 | 0.435849 | 13.607× | 1.032× | 2/4 |
| SOFTMAX_01 | [run_04](../../runs/armv8_sve_codex/SOFTMAX_01/run_04/report.md) | 0.063338 | 0.020238 | 3.130× | 1.874× | 3/4 |
| SOFTMAX_02 | [run_03](../../runs/armv8_sve_codex/SOFTMAX_02/run_03/report.md) | 0.124234 | 0.034475 | 3.604× | 2.072× | 4/4 |
| SOFTMAX_03 | [run_03](../../runs/armv8_sve_codex/SOFTMAX_03/run_03/report.md) | 0.949490 | 0.272794 | 3.481× | 2.122× | 3/4 |
| SOFTMAX_04† | [run_03](../../runs/armv8_sve_codex/SOFTMAX_04/run_03/report.md) | 63.881854 | 35.057405 | 1.822× | 2.063× | 3/4 |

† SOFTMAX_04 有明显时段漂移：正式前段PyTorch约37ms、后段约72ms，两次最终确认均约2.06×PyTorch，但跨时段naive/best=1.822×不能当成同等条件下的优化倍率。保持原run、best和预算不变，另做九组naive/best/PyTorch交替短复测，每条命令限10秒，无模型调用。
九组全部保留（包括首组整体变慢的样本）并全部通过输出检查；中位数 naive 61.751005 ms、best 18.328798 ms、PyTorch 36.876446 ms，相对naive 3.369×、相对PyTorch 2.012×。这是同一批邻近时段的补充诊断，不替换正式测量/五种子正确性或双次确认。漂移具体原因未定位，不能据此断言频率或共享资源中的某一项。全部 27 个补测样本也归档于 [results.json](results.json) 的 supplementary_drift；原记录仍在目标环境 drift/summary.json。

32轮结果：{'confirmed_improvement': 20, 'not_faster': 11, 'improvement_unconfirmed': 1}。八题均从naive获得确认提升；GEMM_02、GEMM_03最终仍慢于PyTorch，其他六题测得超过。

有后续收益，也有停滞：GEMM_02/03/05主要收益在前两轮，GEMM_04只首轮确认；Softmax_01/03第四轮仍确认提升，Softmax_02四轮连续确认。不能预设增加轮数会持续进步。

## 数据是否采准、传到、用上

审计计数：{'fixed_budget': 8, 'approved_naive_start': 8, 'approved_naive_copy': 8, 'four_completed_rounds': 8, 'cpp_compiler_flags': 8, 'immutable_cpp_snapshot': 40, 'snapshot_source_policy': 40, 'actual_request_budget': 128, 'actual_model': 128, 'actual_handwritten_policy': 128, 'evidence_pointer_resolves': 865, 'planner_role_isolation': 47, 'role_perf_source_sha': 47, 'counter_source_sha': 47, 'coder_full_source_sha': 34, 'coder_response_language': 34, 'frozen_code_commit': 32, 'measurement_policy': 32, 'measurement_external_symbols': 32, 'gated_counter_protocol': 64, 'counter_median_recomputed': 256, 'double_confirmation_order': 20, 'both_confirmations_faster_correct': 40, 'loser_preserves_best': 12, 'repair_quota': 32, 'coder_call_cap': 32}；failures为空。父源码SHA、Coder全文SHA、角色请求预算/手写边界、perf的源绑定和原始批次计数重算均通过。Planner/P3没有获得全局计时或接纳裁决。计数核验验证记录、范围和计算，不是对PMU物理事件的校准或因果证明。

具体追踪实例：

- GEMM_02：模型从naive的跨步B读取及匹配计数提出packed B+6×2 SVE微核；Coder落实，编译器内部错误经一次修复后确认提速。第二轮加宽至6×4继续确认，第三轮两步K展开却不更快。实现了假设测试，也保留失败结果。
- GEMM_03：第一轮K块32、四SVE向量块带来收益；第二轮根据父代码每块跨32行访问及B/C工作集，改为K块4并顺序展开，完整调用降至约2.328ms。后两轮未确认，最终仍未超过PyTorch。
- GEMM_04：调用内B打包+4×8 NEON微核确认提速；第二轮尝试SVE加宽、第三轮移除packing等替代方案均无确认收益。ISA更新或省去分配本身不保证更快。
- GEMM_05：第二轮将完整块从4行×2向量扩大到4行×4向量，Coder保留尾部与调用内packing并落实，确认提升；随后移除packing未更快。
- Softmax_01：从标量expf到手写SVE指数/归约；第二轮两路累加和行末非有限判断确认，跨行gather/scatter试验失败，第四轮仅调整归一化展开又确认。
- Softmax_02：NEON→SVE→两行交错→把重复指数范围检查移出循环，四轮均确认；从源码与计数得到具体改动并落实，不只列出证据引用。
- Softmax_03：第二轮最大值遍四路展开无收益；第三轮从该best出发，将指数遍四路改两路确认收益，第四轮继续确认。寄存器压力是否为原因没有直接证明。

因此，数据确实进入请求并影响了计划、实现和后续评估；模型也会提出不成立的假设。数值近似只声称通过指定任务五组正确性检查和容差，不声称对任意输入的数学证明。

## 调用、重试与成本

| 任务 | 实际调用 | input tokens | output tokens | total tokens | 模型累计秒 |
|---|---:|---:|---:|---:|---:|
| GEMM_02 | 17 | 128,549 | 23,466 | 152,015 | 475.1 |
| GEMM_03 | 14 | 97,956 | 17,857 | 115,813 | 353.0 |
| GEMM_04 | 16 | 117,942 | 21,905 | 139,847 | 430.0 |
| GEMM_05 | 18 | 142,467 | 25,371 | 167,838 | 508.2 |
| SOFTMAX_01 | 19 | 136,818 | 24,352 | 161,170 | 483.8 |
| SOFTMAX_02 | 16 | 117,065 | 25,105 | 142,170 | 493.3 |
| SOFTMAX_03 | 14 | 95,631 | 17,993 | 113,624 | 352.7 |
| SOFTMAX_04 | 14 | 99,868 | 24,945 | 124,813 | 479.3 |
| 合计 | 128 | 936,296 | 180,994 | 1,117,290 | 3575.4 |

正式成功批次墙钟 106.40 分钟；模型调用累计 59.59 分钟。其余包含编译、正确性、完整计时、双次确认、perf及编排，不全是重试。第三方实际账单未知，不推算美元费用。

接口错误重试、provider自动重试、重复阶段调用、额外attempt及未知usage均为0；每轮attempt_01。两次额外Coder预检修复分别为GEMM_02的GCC内部错误、Softmax_01的错误intrinsic名称，均修复成功，未增加候选轮数。其余为正常分角色调用及换路探索。

额外修复明细：[{"task": "GEMM_02", "role": "Coder.repair_01", "tokens": 10495, "seconds": 43.95088698109612}, {"task": "SOFTMAX_01", "role": "Coder.repair_01", "tokens": 8590, "seconds": 28.532056426163763}]。

上一批使用历史GEMM优化起点，不作为本批naive收益的对照。 本批 128 次/1,117,290 tokens，上一批 137 次/1,347,618 tokens，token变化 -17.09%。起点、上下文和路线不同且两批接口重试都为0，差异不能归因于消除重试。

## 验证与完整性

准备阶段59项ARM相关回归及八题完整形状预检通过。正式启动时发现新诊断字段被放入严格compile记录导致接纳拒绝，随后将其移到独立implementation字段，保持原接纳规则；新增实际编译记录→接纳验证回归，30项相关ARM检查通过，修复提交ab8d8fe。

该失败启动为GEMM_02/run_09，发生在任何角色调用之前，模型token消耗为0。run_09、failed_launch_01.json、原日志完整保留；成功测试使用新run_10，无覆盖、无旧预算变更。此启动失败和修复耗时不计入上表成功批次墙钟，但原始记录可查。

完整性：3015个原有文件和7个失败启动文件哈希未变；八个naive起点逐字节匹配确认文件。每轮一个评测配置，修复限额、32轮预算、双次确认及best保护通过审计。

原始请求、响应、编译日志、全部候选和接纳状态保留在各新 run，仍按目标环境保存且不提交。此次经用户确认归档本报告、results.json 和 best/ 八份最终源码；诊断脚本仍单独放在忽略的 experiments/local/，不进入 Git。生产修复及其回归测试已提交，main 未改。

复核（ARM仓库根目录，每条诊断命令限10秒）：

```sh
timeout 10s python3 experiments/local/naive_cpp_batch_01/audit_batch.py /mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge
timeout 10s python3 experiments/local/naive_cpp_batch_01/verify_batch.py
```

本批证明该工作流在这八个实例上能从naive生成有确认收益的手写实现，六题测得超过PyTorch。它没有隔离证明预算措辞、C++或反馈机制各自的因果收益，也没有证明优于旧分支；本批没有同模型同起点的流程消融对照。结果表和所有失败记录一起保留。

## 本次 Git 归档与参考计时边界

[results.json](results.json) 保存冻结配置、逐轮结果、接纳比较、初始/最终正确性和九次计时原样摘录、调用成本、源码 SHA、完整性审计计数及补测样本。[best/](best/) 保存八份实测 best 的逐字节副本，文件名为任务编号；它们是正式运行的产物，不是诊断脚本。任务文件与 naive 源码已在生产代码中提交。原始请求/响应、全部失败尝试和编译产物仍留在目标环境；归档不是完整原始运行的替代品。

比较对象确实是 PyTorch 2.8.0 的 CPU 实现：GEMM 调用 [at::mm_out](../../bench/gemm_driver.cpp)，Softmax 调用 [at::softmax_out(dim=1)](../../bench/softmax_driver.cpp)。同一原生驱动、FP32、同形状/容差、CPU 0 和单线程，排除 Python 调度，双方输出缓冲均在计时前准备；候选自身的 packing、内部 workspace 分配、计算和释放计入完整调用。PyTorch 可以使用其链接的优化 CPU 后端，候选不得调用外部优化算子或向量数学库；不能仅根据链接库或 ISA 名称推定某次实际使用的微内核。

复现正式运行需先在 ARM 恢复依赖及目标画像，并由用户提供有效服务配置；凭据只经环境注入。以下为每题四轮的正式入口示例，会递增创建全新 run，不续写本批状态，也不共享 admission：

```sh
CORE_FORGE_OPENAI_MODEL=gpt-6.1-terra CORE_FORGE_OPENAI_REASONING_EFFORT=high python3 bench/run_task.py --task tasks/GEMM_02.py --start-source tests/fixtures/candidates/gemm_naive.cpp --round-budget 4 --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 --timeout 8
```

其余三道 GEMM 分别使用对应 task；四道 Softmax 使用对应 task 和 tests/fixtures/candidates/softmax_naive.cpp。正式运行按显式预算执行；上面的审计命令属于诊断，单条仍限 10 秒。新一轮付费实验需重新确认配置；本次文档归档没有调用模型或改动旧 run。
