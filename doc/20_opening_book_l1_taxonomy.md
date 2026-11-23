# Opening Book L1 taxonomy 接入表

状态：已按确认的 v2 taxonomy 扩展；只接入 Architector 起点请求，SCRS 未接入，未启动付费实验。

目录条目来自 `opening_book_v2_draft.json` 的路线设计，并转换为当前带 workload、hardware、structure、entry cost、evidence、freshness 和 confidence 的扁平契约。典型路线保持 advisory prior，Architector/P3 仍可提出目录外方案。

| family | L1 覆盖 | 已接入典型路线 | 证据状态 |
|---|---|---|---|
| `gemm` | L1/01-04, 06-11, 13-18 | blocked_ikj, packed_panel, split_k_partial | engineering_prior, real_arm |
| `elementwise_activation` | L1/05, 12, 19-32, 88 | activation_fused_chain, activation_fused_vector, activation_polynomial_vector, fused_row_stream | engineering_prior |
| `normalization` | L1/33-40 | norm_fused_two_pass, norm_single_pass_fused, norm_transposed_layout | engineering_prior |
| `softmax` | L1/23-24 | softmax_cross_rows, softmax_rows | real_arm |
| `pooling` | L1/41-46 | pool_direct_window, pool_running_window | engineering_prior |
| `reduction` | L1/47-49, 51-53 | reduce_contiguous_stream, reduce_strided_blocked | engineering_prior |
| `conv2d` | L1/50, 54-87 | conv2d_direct, conv2d_im2col, conv2d_transpose_direct, conv2d_winograd | engineering_prior, real_arm |
| `sdpa_attention` | L1/97 | sdpa_gqa_compact, sdpa_online, sdpa_split_kv, sdpa_standard | engineering_prior, real_arm |
| `scan` | L1/89-93 | scan_blocked_two_level, scan_serial_per_row | engineering_prior |
| `loss` | L1/94-96, 98-100 | loss_ce_fused_logsumexp, loss_fused_single_pass | engineering_prior |

## 证据和测试边界

- `real_arm` 条目来自已有 ARM 汇总路线证据，但当前草案没有逐条 paired timing/绝对耗时/PMU，因此对应数值保留 `null`，不能直接声称路线更快。
- `engineering_prior` 条目是 v2 草案中尚无 CoreForge 逐条实测的路线，默认较低 confidence，并携带有限 grace。
- synthetic search landscape 只用于搜索机制设计，不作为本目录的 ARM 性能证据。
- 100 道题的 family 映射由离线测试固定；映射到同一 family 不代表路线已经在该题上验证。

## 验收命令

```bash
.venv/bin/python -m unittest tests.test_opening_book tests.test_kernelbench_architector tests.test_kernelbench_workflow
```

当前验收重点是目录契约、典型路线存在性、100/100 L1 family 映射、证据降权和 Architector-only 注入；真实 ARM A/B 另行进行。

## Architector 起点预算与恢复

起点评测现在按原尺寸资源自动设置最低预算：小题至少 180 秒/30 秒子步骤，中等内存题至少 300 秒/45 秒，较大题至少 600 秒/60 秒，超大题至少 900 秒/90 秒；用户显式给出更大预算时保留更大值。输入不缩小，`evaluation_seconds` 仍是整个 start 的硬上限。

候选编译、ABI、正确性、runtime 或候选 timeout 失败时，Architector 获得一次带失败诊断的 repair attempt。每次 attempt 使用独立 run/artifact，只有通过 Harness 的候选才写入最终 `start/frozen.json`。reference、driver、资源不足、总预算耗尽和远程基础设施失败不会交给模型修复，而是记录为 blocked。
