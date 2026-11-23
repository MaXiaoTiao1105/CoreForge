# Opening Book repair 根因审计

日期：2026-11-24。审计对象为 `experiments/local/opening_book_gates_ab_01` 的 control/Opening Book 原始请求、失败源码、repair 源码、Harness 反馈和最终 ARM 结果；没有调用 API。

## 结论

Opening Book 增加 repair 的主要原因不是“路线名称错误”，而是先验把模型引向了需要更多索引、布局和数值不变量的实现，同时原请求只传递了路线摘要和适用条件，没有把这些不变量变成逐项生成前检查。

| 题目 | 失败触发 | 根因 | repair 是否保留路线 |
|---|---|---|---|
| L1/10 GEMM | 最大误差 47.8315 | 8x2 SVE 微核的 C 写入带 `j`，但 B 读取始终从列 0 开始，panel base offset 漏掉 | 是，改为 `b + j` |
| L1/40 LayerNorm | 最大误差 0.000520468 | FP32 向量 partial sum/sumsq 最后才转 double，长归约的取消误差超过容差 | 是，保留两遍 streaming，统计量改为 double |
| L1/97 attention | 最大误差 0.00659627 | online softmax 遇到更大 block max 时只缩放旧 accumulator，没有同步缩放当前 block value 和 block sum | 是，补 `block_factor`，保留 64-key block online 路线 |

L1/40 control 也出现了一次 repair，但它是 SVE 签名编译错误后又发生任务 ID schema 错误，属于通用候选/输出契约问题，不能归因于 Opening Book。因而本批看到的 Opening Book repair 主要集中在“复杂结构缺少实现不变量检查”，而不是 Opening Book 把模型锁进了错误路线。

## attention 路线是否落实

落实了。修复源码仍然使用 64-key KV block、逐 block 计算 QK 分数、running max/running sum、SVE value 累加和最后的 row normalization；修复只增加了：

```text
new_max = max(old_max, block_max)
old_factor = exp(old_max - new_max)
block_factor = exp(block_max - new_max)
output = block_factor * block_value + old_factor * old_output
sum = block_factor * block_sum + old_factor * old_sum
```

因此它不是“repair 后换成另一条路线”，而是把 online softmax 的数学不变量补完整。当前速度慢主要来自每个 query 对每个 KV block 重复扫描和较大的 D=1024 value 累加，仍有后续优化空间，例如 Q/K/V 访问组织、Q-row/block 复用、SVE dot/value 微核融合和 block size 复测；这些属于后续搜索证据，不能从一次起点结果直接宣称收益。

## 已实施的最小修复

`bench/opening_book.py` 为 route prior 添加 `verification_obligations`；`bench/kernelbench_architector.py` 明确要求 Architector 和 repair 逐项检查。目录外路线仍可自由提出，P3、Supervisor、optimization_history 和 Harness 裁决边界不变。离线覆盖新增 GEMM panel offset 和 online softmax rescale 的请求断言，相关测试通过。

## 后续实验协议

下一阶段覆盖 taxonomy 中全部 16 道 GEMM 题（L1/01–04、06–11、13–18），每题 control 与 Opening Book 各 4 轮，正式使用原题 `get_inputs()` 验收、paired timing、单次候选 repair 上限和 ARM 目标硬件；每题保留 start、4 轮候选、repair、路由和成本记录。Opening Book 只注入 Architector 起点，后续 P3 保持开放。
