# L1 最新已完成四轮结果

快照时间：2026-11-24 21:37:18（Asia/Shanghai）。

本表对应 `gemm_opening_book_4round_01` 的 Opening Book 单组批次，逐题选择最新完成四轮的 run；本快照共 9 题。题目编号沿用 KernelBench L1 编号，旧 pilot 和其他 A/B 实验不混入。

候选和同轮 PyTorch CPU 参考均取三组原尺寸计时的中位数，单位为秒；加速比 = 同轮参考中位数 / 候选中位数，使用未舍入值计算后展示三位小数。大于 1 表示该次候选快于同轮参考。起点来自 Architector；第 1–4 轮展示该轮候选，未被接纳时也保留实际成绩。

**加粗表示运行按配对加速比保留的历史最优版本**，不一定是第 4 轮，也不一定是候选绝对耗时最短的版本。45 条记录的状态、候选 SHA 和全部计时样本已与 ARM 原始 `results.json` 逐条核对一致；完整精度、三组样本及证据路径见 [数据快照](assets/l1_four_round_snapshot.json)。

## L1/02 · run_01

起点路线：`packed_b_sve_6x2vl`。

| L1/02 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 3.880 s | 2.795 s | 0.720× |
| 第 1 轮 | 4.208 s | 2.801 s | 0.666× |
| 第 2 轮 | 4.191 s | 2.899 s | 0.692× |
| 第 3 轮 | 3.100 s | 2.832 s | 0.914× |
| **第 4 轮** | **3.003 s** | **2.794 s** | **0.930×** |

运行保留最优：第 4 轮；候选绝对耗时最短：第 4 轮。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_002/run_01`。

## L1/03 · run_01

起点路线：`sve_batched_gemm_8x2_cache_blocked`。

| L1/03 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 9.411 s | 6.151 s | 0.654× |
| 第 1 轮 | 9.998 s | 5.999 s | 0.600× |
| **第 2 轮** | **7.110 s** | **6.003 s** | **0.844×** |
| 第 3 轮 | 10.978 s | 6.050 s | 0.551× |
| 第 4 轮 | 23.560 s | 5.939 s | 0.252× |

运行保留最优：第 2 轮；候选绝对耗时最短：第 2 轮。
发生候选修复：第 2 轮、第 3 轮；表中使用修复后完成评测的结果。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_003/run_01`。

## L1/04 · run_03

起点路线：`sve_row_stream_four_accumulators`。

| L1/04 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 0.418 s | 0.407 s | 0.976× |
| 第 1 轮 | 0.565 s | 0.415 s | 0.735× |
| 第 2 轮 | 0.413 s | 0.416 s | 1.009× |
| **第 3 轮** | **0.389 s** | **0.438 s** | **1.126×** |
| 第 4 轮 | 0.406 s | 0.428 s | 1.054× |

运行保留最优：第 3 轮；候选绝对耗时最短：第 3 轮。
本题使用 CPU 80；起点及四轮均为该 CPU 上的原尺寸证据，与其早期 CPU 0 运行分开。
发生候选修复：起点；表中使用修复后完成评测的结果。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_004/run_03`。

## L1/06 · run_02

起点路线：`streamed_k_a_panel_sve`。

| L1/06 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 2.003 s | 1.698 s | 0.847× |
| **第 1 轮** | **1.894 s** | **1.713 s** | **0.905×** |
| 第 2 轮 | 5.515 s | 1.628 s | 0.295× |
| 第 3 轮 | 2.182 s | 1.618 s | 0.741× |
| 第 4 轮 | 3.011 s | 1.609 s | 0.534× |

运行保留最优：第 1 轮；候选绝对耗时最短：第 1 轮。
发生候选修复：起点、第 2 轮；表中使用修复后完成评测的结果。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_006/run_02`。

## L1/07 · run_01

起点路线：`sve_8x3vl_k64_register_kernel`。

| L1/07 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 11.402 s | 5.320 s | 0.467× |
| 第 1 轮 | 12.262 s | 5.097 s | 0.416× |
| 第 2 轮 | 12.690 s | 5.298 s | 0.417× |
| 第 3 轮 | 5.276 s | 5.001 s | 0.948× |
| **第 4 轮** | **5.176 s** | **4.979 s** | **0.962×** |

运行保留最优：第 4 轮；候选绝对耗时最短：第 4 轮。
发生候选修复：第 3 轮；表中使用修复后完成评测的结果。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_007/run_01`。

## L1/09 · run_01

起点路线：`sve_k32_mtile4_nvec2`。

| L1/09 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 4.149 s | 3.275 s | 0.789× |
| 第 1 轮 | 2.985 s | 3.323 s | 1.113× |
| 第 2 轮 | 3.312 s | 3.316 s | 1.001× |
| 第 3 轮 | 1.764 s | 3.846 s | 2.180× |
| **第 4 轮** | **1.833 s** | **5.547 s** | **3.026×** |

运行保留最优：第 4 轮；候选绝对耗时最短：第 3 轮。
第 3、4 轮参考耗时明显变化；既有汇编核对记录显示两轮 `.text` 相同。保留原成绩，但不能把加速比上升归为新增算法收益。
发生候选修复：第 4 轮；表中使用修复后完成评测的结果。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_009/run_01`。

## L1/10 · run_01

起点路线：`direct_sve_register_blocked`。

| L1/10 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 3.308 s | 3.567 s | 1.078× |
| **第 1 轮** | **3.022 s** | **3.536 s** | **1.170×** |
| 第 2 轮 | 1.634 s | 1.074 s | 0.657× |
| 第 3 轮 | 1.519 s | 1.591 s | 1.047× |
| 第 4 轮 | 3.061 s | 3.541 s | 1.157× |

运行保留最优：第 1 轮；候选绝对耗时最短：第 3 轮。
第 2、3 轮参考耗时与其他轮明显不同；配对加速比仍按原协议列出，候选绝对耗时下降的归因与可重复性待独立复测。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_010/run_01`。

## L1/11 · run_02

起点路线：`sve_unpacked_register_blocked`。

| L1/11 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 11.508 s | 6.511 s | 0.566× |
| 第 1 轮 | 20.231 s | 11.852 s | 0.586× |
| 第 2 轮 | 29.617 s | 12.429 s | 0.420× |
| 第 3 轮 | 24.761 s | 12.546 s | 0.507× |
| **第 4 轮** | **7.599 s** | **7.762 s** | **1.021×** |

运行保留最优：第 4 轮；候选绝对耗时最短：第 4 轮。
起点复用自同题 `run_01` 的冻结证据；`run_02` 未重新生成或测量起点。第 4 轮三组逐对倍率约 0.821×、0.792×、1.554×；协议中位数比为 1.021×，尚不能据此称为稳定超过 PyTorch。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_011/run_02`。

## L1/15 · run_01

起点路线：`triangular_packed_b_sve`。

| L1/15 | 候选耗时 | 同轮参考 | 加速比 |
|---|---:|---:|---:|
| 起点 | 1.127 s | 3.431 s | 3.044× |
| 第 1 轮 | 1.287 s | 4.054 s | 3.149× |
| **第 2 轮** | **0.919 s** | **3.368 s** | **3.664×** |
| 第 3 轮 | 1.070 s | 3.418 s | 3.195× |
| 第 4 轮 | 1.331 s | 3.406 s | 2.559× |

运行保留最优：第 2 轮；候选绝对耗时最短：第 2 轮。

控制端证据：`/home/cnndev/coreforge-coordinator/experiments/local/gemm_opening_book_4round_01/runs/opening_book/KERNELBENCH_L1_015/run_01`。

## 未完成四轮的题目

本批当前范围为 L1/01–18（含后补的 05、12）。本快照内其余 9 题未形成四轮成绩：L1/01、05、08、12、13、14、16、17、18；其中 L1/08 最新 checkpoint 为 1/4。它们不补零、不占已完成表格，也不沿用其他批次的结果。后续继续运行可能产生新成绩，本文件是上述时刻的快照。

## 批次解释

- 已完成题目使用 ARM 单线程、原题尺寸及原题输入分布；L1/04 的起点和四轮均在 CPU 80 重新评测，其他 8 题使用 CPU 0；六组正确性 seed 为 1000、1007、1014、1021、1028、42。两种 CPU 配置逐题保留，不把跨配置差异归为算法或 Opening Book 收益。
- L1/02、03、06、07 属于旧进程：当时嵌套 `start_construction` 将 Opening Book 上下文带入后续角色。L1/09 的记录标注隔离修复 `6b97077`；L1/10、11、15 标注 `3113d06`；L1/04 标注恢复修复 `ce13efd`。本表保留各自原始记录，不能把前四题解释为严格 Architector-only 协议结果。
- 本批只有 Opening Book 组，没有同协议 control，不能从这些数字单独估算 Opening Book 的因果增益；当前工作流说明见 [Architector 与 Opening Book](22_architector_opening_book_workflow.md)。
- L1/09、10、11、15 的参考波动或排名差异已有独立复测待办；本次仅整理结果，没有启动复测或新模型调用。
