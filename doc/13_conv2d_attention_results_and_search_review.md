# Conv2D、SDPA 结果与搜索过程评估

本次整理五题 Conv2D 的 run_01 与五题 Attention 的重新运行 run_02，每题四轮，共 40 轮，模型为 gpt-6.1-terra / high。两批都从已冻结的手写 naive C++ 出发。具体形状、语义与容差遵循统一题单，Attention 保持纯 SDPA。结果和逐轮机器证据见 [四轮结果归档](../experiments/conv2d_attention_four_round_01/report.md)。

## 如何查看记录

Mac 的 `runs/armv8_sve_codex/` 延续原有目录。进入题目，再进入 run，即可查看 start、admission、loop、report.md、summary.json。start 保存起点及初始评测，admission 保存不可变候选与 best，loop 保存逐轮计划、模型原始请求和响应、源码、预检及实测。

Conv2D_01–05 各有 run_01，Attention_01–05 各有 run_01 和 run_02。旧 Attention 批次在用户要求重跑时停止，其中 ATTENTION_02 只完成两轮，ATTENTION_05 尚未完成第一轮。旧运行保留原始中断状态。本次结果采用完整的 run_02。

ARM 与 Mac 的 2063 个原始文件逐个 SHA-256 一致，合计 40,505,437 字节。每个本地 run 新增 source_manifest.json 保存校验清单，原模型请求、响应和源码保持原样，元数据中的 ARM 绝对路径也保留。查看从本地相对链接开始，恢复执行仍使用 ARM 原目录。

Git 保存精简报告、逐轮证据摘要和十份 best 源码。完整运行及批次脚本在忽略的 runs/ 和 experiments/local/，不会随 Git clone 自动取得。

## 实际开放的算法范围

当前 `bench/algorithm_routes.py` 为 Conv2D 开放 `conv2d_direct`、`conv2d_im2col`，为 Attention 开放 `sdpa_standard`、`sdpa_online`。P3 从这些已登记路线选择，Supervisor 在选路后安排 P1/P2，Planner 的路线字段须与 Harness 绑定结果一致。

Winograd 和 FFT 在此前 README 的路线图中出现，但没有登记进当前 Conv2D 路线集合。它们没有参加本批选路，尚不能评估模型在这些算法之间作选择的能力。这里存在路线图与可执行范围的差距，应在下一阶段对齐时明确。

Attention 的 online 候选按块维护运行最大值、归一化量和未归一化输出，合并块时重缩放输出，只保存当前分数块。对源码的检查支持其属于 FlashAttention 所使用的分块在线稳定归一化思路。本批实现面向 CPU 的手写 SVE/NEON，不足以归类为对某一 FlashAttention 版本的完整复现。仅将标准核换成 SVE 或改变块大小，也不算算法家族切换。

初始 naive 尚未绑定 P3 路线，首轮选定 online 属于首次选路。下面的换路次数从第二轮起按 route_id 的变化统计。

## 四轮路线与结果

每格按第一至第四轮顺序列出。标记“提升”表示相对当时重新测量的 best 获得双次反序确认，“未确认”表示提升未通过双次确认，“未更快”表示实测未胜出。

| 题目 | 四轮路线 | 四轮结果 | 最终 best 路线 |
|---|---|---|---|
| CONV2D_01 普通 3×3 | im2col → im2col → direct → im2col | 提升、未更快、未更快、提升 | im2col |
| CONV2D_02 pointwise | direct → direct → direct → im2col | 提升、未更快、未更快、未更快 | direct |
| CONV2D_03 batch stride=2 | im2col → im2col → direct → im2col | 提升、未更快、未更快、提升 | im2col |
| CONV2D_04 depthwise | direct → direct → direct → direct | 提升、未更快、提升、未更快 | direct |
| CONV2D_05 分组空洞卷积 | im2col → im2col → direct → im2col | 提升、未更快、未更快、未更快 | im2col |
| ATTENTION_01 Encoder | standard → standard → online → standard | 提升、提升、未确认、未更快 | standard |
| ATTENTION_02 causal prefill | online → online → standard → standard | 提升、未更快、提升、未更快 | standard |
| ATTENTION_03 MHA decode | standard → standard → standard → standard | 提升、提升、未确认、提升 | standard |
| ATTENTION_04 GQA decode | standard → online → online → online | 提升、未更快、提升、提升 | online |
| ATTENTION_05 padding mask | standard → standard → online → online | 未确认、提升、未更快、未更快 | standard |

共发生 12 次换路，Conv2D 七次、Attention 五次，8/10 题实际比较了两条登记路线。P3 调用 22 次，包含十次首次选路和十二次换路。

其中 CONV2D_02 在第二、第三轮连续无提升后，第四轮执行强制换路。其余十一次为 Supervisor 提前换路。ATTENTION_05 在最后一轮结束时达到连续两轮无提升，预算已耗尽，按规则直接结束。CONV2D_04 与 ATTENTION_03 没有触发强制换路，两题前段持续有确认收益，合法地保留当前路线。

## 决策与实现的对应关系

**普通 3×3 和 batch stride=2 展示了完整的跨算法比较。** 首轮 P3 选择 im2col，Planner 设计窗口面板展开、权重打包和手写 NEON 微核。第二轮尝试 SVE 版本，实测未胜出。第三轮切直接卷积，源码直接读取空间窗口，删除输入 patch 展开，仍可保留调用内权重打包。直接路线未胜出后，第四轮返回已保护的 im2col best，分别优化固定行段展开、逐面板生成消费，均获确认改善。收益来自返回路线后的新实现，不能归因于换路动作本身。

**pointwise 的路线标签区分度较弱。** 1×1 窗口可直接把 NCHW 输入视为矩阵。第四轮虽从 direct 改成 im2col，计划和源码允许 patch 直接别名输入，主要新成本是权重打包，核心计算仍是矩阵乘式累加。这一轮有合法路线切换，但对该特例不宜解读为根本不同的卷积算法。第四轮没有更新 best。

**depthwise 的收益来自路线内优化。** 首轮使用宽度方向 SVE，第三轮复用相邻两输出行的输入加载并获确认。第二轮双宽度展开和第四轮累加链拆分均未确认更快。这说明模型有利用真实失败记录调整方向，SVE、更宽分块等建议仍需实测判断。

**Encoder 的 online 候选确实改变了归一化算法。** 第三轮使用 4-query、64-key 分块，维护在线最大值、归一化量和加权输出，未物化完整查询分数行。两次确认结果方向不一致，未接纳。第四轮回到 standard best 并增大 query 块，仍未更新 best。最终交付第二轮的标准实现，保护逻辑生效。

**causal prefill 展示了 online 向 standard 的反向选择。** 首轮从 naive 重新实现在线分块，第二轮重排 V 更新未胜出。第三轮切到按 query 块物化全部可见 key 的分数，执行独立稳定 softmax 和 PV，确认改善。在线归一化能够减少中间存储，但本题最终 standard 更快，不能预设 FlashAttention 思路必胜。

**GQA 是保留暂时较慢探索版本后继续获得收益的实例。** 第二轮把四个共享 KV 的 query heads 一起计算，使用 32-key 在线块，未胜过 standard best。第三轮以该 exploration 为父版本，将 key 块改到 128，确认改善；第四轮改到 256 再获改善。源码中的 running maximum、normalizer、输出重缩放和共享 KV 加载与计划相符。最终 best 为 online，但每次块大小变化都只是路线内调整。

**padding mask 也保留了失败探索。** 首轮标准四查询分块未确认，第二轮从 exploration 加入手写 SVE 指数近似并确认。第三、四轮分别测试逐 key 在线更新、16-key 块内归约，都未胜过 standard best。两轮 online 失败消耗预算，最终源码保持第二轮成果。

上述对应关系由每轮 Supervisor/P3/Planner 原始响应、绑定父 SHA、候选源码与 Harness 接纳结果联合核对。results.json 的 round_evidence 提供逐轮追踪，原始请求位于对应 run 的 loop/requests_round_NN/attempt_NN/。

## 当前决策质量与限制

工作流能完成首次选路、路线内优化、跨路线比较、失败探索继续和 best 回退。40 轮合计十九次确认提升、十八次未更快、三次未确认，没有把未胜出的末轮候选直接覆盖 best。四十轮中没有正式算子无效候选结局，预检修复记录保留。

模型使用了工作负载结构、父版本代码、确认反馈和绑定源码的 perf 来提出具体假设。GQA 的块大小与合并成本、卷积的展开成本和微核组织、MHA 的全 D 输出累加与指数阶段，均能追到后续代码改动。证据引用和计数下降能帮助提出假设，完整调用计时仍是裁决依据。

仍有三类问题值得下一阶段继续对齐。

1. **可选算法覆盖有限。** 所有换路都在两个登记项之间完成，Winograd、FFT 尚未进入可执行探索空间。P3 不是任意生成新算法的开放搜索器。路线绑定校验字段和流程，算子正确性测试也不能自动证明源码属于某一算法家族，仍需要源码核对。
2. **有限预算下可能过早放弃或过晚比较。** Encoder 只给 online 一轮就切回 standard，不能据此否定整个 online 家族。MHA 四轮都留在 standard，前段“保留替代路线机会”的文字承诺最终没有落实为比较。两条路线中的另一条在 switch 时成为唯一合法项，P3 有时主要做适用性确认，真正的探索时机由 Supervisor 控制。
3. **部分模型表述超出证据。** ATTENTION_03 第二轮 Supervisor 说“已有两次确认改善”，当时只有第一轮成功、内含两次反序比较，容易把确认测量次数与成功轮数混淆。ATTENTION_05 末轮把 cycles/instructions 上升描述成暴露逐 key 更新开销，仍缺少阶段级测量来定位这一因果关系。这些表述没有替代 Harness 裁决，但会影响后续计划的可信度。

## 计时波动对结论的影响

本批多题出现明显时段漂移。例如 ATTENTION_01 前两轮初测的 PyTorch 约 31.6 ms，而最终 best 对应测量为 15.17 ms；ATTENTION_02 第二轮初测 PyTorch 约 116.36 ms，最终 best 对应测量为 364.05 ms。ATTENTION_03 第三轮初测候选约 1.50 ms，却未获双次确认，最终 best 历史记录为 2.148 ms。单看各轮初测绝对耗时会错误判断优劣。

Harness 在接纳时重新同条件比较候选与旧 best，且反序重复，能够避免直接拿历史 best 耗时作接纳阈值。本批仍没有独立定位漂移来源，也没有对最终 best 做新的跨时段稳定性复测。当前只能报告成功测量中的倍率，不能把其幅度当作稳定硬件能力或单独算法机制的收益。归档保留全部样本和失败结果，后续搜索优化应把测量可靠性与算法覆盖一起对齐。

## 本次版本整理

归档分支为 codex/conv2d-attention-results，完整继承 cbffc1c 及之前的 GEMM/Softmax 成果，新增本报告、机器记录和 best 源码。

清理范围为 single-candidate-search 之前的已被继承分支引用，以及 Conv2D/Attention 逐题中间分支，保留 main、single-candidate-search、新归档分支与其余后续里程碑。删除分支引用不会合并 main 或改写已继承提交。本次范围共 25 个本地分支与 23 个远端分支，各引用均核对为归档基础 cbffc1c 的祖先。具体 SHA 清单位于 Mac 的 experiments/local/git_results_review/branch_cleanup.md。

本次归档结果、整理分支并评估决策质量。搜索机制优化、KernelBench L1 接入及起点修改留到后续分别对齐。
