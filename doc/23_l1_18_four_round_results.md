# L1/01–18 最新四轮结果表

快照时间：2026-11-25；来源为远端 `gemm_opening_book_4round_01` 协调端 checkpoint 与 ARM Harness 原始评测记录。

本批 L1/01–18 **18/18 个任务均已推进到第 4 轮 checkpoint**。每题按起点、第 1–4 轮列出；候选没有通过评测或 Coder 被阻塞的轮次保留为 `—`，不填入虚构耗时。共 85 条有效候选/起点计时记录，理论上的 90 个位置中有 5 个位置没有候选计时：L1/01 第 3 轮、L1/13 第 3 轮、L1/16 第 4 轮、L1/17 第 4 轮被 Coder 阻塞，L1/18 第 2 轮为 invalid candidate。

加速比 = 同轮参考中位数 / 候选中位数；大于 1× 表示候选在该配对计时中快于 PyTorch CPU。每题的“最优”取 workflow 的 `best_relative_source_sha256`，与表格中加粗行对应；它可能不是第 4 轮。

## 汇总

| 指标 | 值 |
|---|---:|
| 已完成四轮 checkpoint | 18/18 |
| 有效候选/起点计时位置 | 85/90 |
| 最优加速比中位数 | 0.967× |
| 最优加速比平均值 | 1.311× |
| 最优加速比范围 | 0.383–3.738× |
| 最优超过 1× | 7/18 |

说明：均值受到 L1/09、L1/14、L1/15 的高加速比影响；箱线图以跨题分布为主，不能把它解释成单题重复计时置信区间。

## L1/01 · run_02

起点路线：`packed_b_sve`；workflow 最优：起点，0.757×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| **起点** | **3.654 s** | **2.765 s** | **0.757×** | **passed** |
| 第 1 轮 | 3.819 s | 2.765 s | 0.724× | confirmed_candidate |
| 第 2 轮 | 4.018 s | 2.765 s | 0.688× | confirmed_candidate |
| 第 3 轮 | — | — | — | coder_blocked |
| 第 4 轮 | 8.468 s | 2.801 s | 0.331× | confirmed_candidate |

最优源码 SHA-256：`5cc7cc2b1bc412a63c107eb7adae6a61416a8fcdd105b7c78324ae097e5b5c4b`。

## L1/02 · run_01

起点路线：`packed_b_sve_6x2vl`；workflow 最优：第 4 轮，0.930×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 3.880 s | 2.795 s | 0.720× | passed |
| 第 1 轮 | 4.208 s | 2.801 s | 0.666× | confirmed_candidate |
| 第 2 轮 | 4.191 s | 2.899 s | 0.692× | confirmed_candidate |
| 第 3 轮 | 3.100 s | 2.832 s | 0.914× | confirmed_candidate |
| **第 4 轮** | **3.003 s** | **2.794 s** | **0.930×** | **confirmed_candidate** |

最优源码 SHA-256：`203f0d5abd0a62627a9078ac4eb13fb11d4679e94bbcb53a859851c853d38bea`。

## L1/03 · run_01

起点路线：`sve_batched_gemm_8x2_cache_blocked`；workflow 最优：第 2 轮，0.844×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 9.411 s | 6.151 s | 0.654× | passed |
| 第 1 轮 | 9.998 s | 5.999 s | 0.600× | confirmed_candidate |
| **第 2 轮** | **7.110 s** | **6.003 s** | **0.844×** | **confirmed_candidate** |
| 第 3 轮 | 10.978 s | 6.050 s | 0.551× | confirmed_candidate |
| 第 4 轮 | 23.560 s | 5.939 s | 0.252× | confirmed_candidate |

最优源码 SHA-256：`c05d327f959a7f56209f89dde25e5ba8870a48fec7ae7845bbf28e98b647f5d0`。

## L1/04 · run_03

起点路线：`sve_row_stream_four_accumulators`；workflow 最优：第 3 轮，1.126×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 0.418 s | 0.407 s | 0.976× | passed |
| 第 1 轮 | 0.565 s | 0.415 s | 0.735× | confirmed_candidate |
| 第 2 轮 | 0.413 s | 0.416 s | 1.009× | confirmed_candidate |
| **第 3 轮** | **0.389 s** | **0.438 s** | **1.126×** | **confirmed_candidate** |
| 第 4 轮 | 0.406 s | 0.428 s | 1.054× | confirmed_candidate |

最优源码 SHA-256：`64162de17e4842a1337327ddc154dee5872a1fe277b0b2b50f737605c6b30b24`。

## L1/05 · run_03

起点路线：`sve_contiguous_scalar_multiply_stream`；workflow 最优：第 4 轮，0.999×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 0.298 s | 0.286 s | 0.960× | passed |
| 第 1 轮 | 0.290 s | 0.287 s | 0.988× | confirmed_candidate |
| 第 2 轮 | 0.300 s | 0.284 s | 0.946× | confirmed_candidate |
| 第 3 轮 | 0.299 s | 0.295 s | 0.988× | confirmed_candidate |
| **第 4 轮** | **0.292 s** | **0.292 s** | **0.999×** | **confirmed_candidate** |

最优源码 SHA-256：`8fb9325838bb19b16f288acc4699f3133eeaf401e5a865810b3283d0cfa290ed`。

## L1/06 · run_02

起点路线：`streamed_k_a_panel_sve`；workflow 最优：第 1 轮，0.905×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 2.003 s | 1.698 s | 0.847× | passed |
| **第 1 轮** | **1.894 s** | **1.713 s** | **0.905×** | **confirmed_candidate** |
| 第 2 轮 | 5.515 s | 1.628 s | 0.295× | confirmed_candidate |
| 第 3 轮 | 2.182 s | 1.618 s | 0.741× | confirmed_candidate |
| 第 4 轮 | 3.011 s | 1.609 s | 0.534× | confirmed_candidate |

最优源码 SHA-256：`9186599a84115db6f371fdf83d4ad273a8b7aa9d362aedcfa358a05f579db4a5`。

## L1/07 · run_01

起点路线：`sve_8x3vl_k64_register_kernel`；workflow 最优：第 4 轮，0.962×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 11.402 s | 5.320 s | 0.467× | passed |
| 第 1 轮 | 12.262 s | 5.097 s | 0.416× | confirmed_candidate |
| 第 2 轮 | 12.690 s | 5.298 s | 0.417× | confirmed_candidate |
| 第 3 轮 | 5.276 s | 5.001 s | 0.948× | confirmed_candidate |
| **第 4 轮** | **5.176 s** | **4.979 s** | **0.962×** | **confirmed_candidate** |

最优源码 SHA-256：`a1682e533f10a2aa69c274c1ee7650d40725596e3745584ec3a2330a273dee04`。

## L1/08 · run_03

起点路线：`packed_b_sve`；workflow 最优：第 1 轮，0.971×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 7.253 s | 5.955 s | 0.821× | passed |
| **第 1 轮** | **6.012 s** | **5.838 s** | **0.971×** | **confirmed_candidate** |
| 第 2 轮 | 7.872 s | 5.914 s | 0.751× | confirmed_candidate |
| 第 3 轮 | 7.915 s | 5.847 s | 0.739× | confirmed_candidate |
| 第 4 轮 | 25.381 s | 5.842 s | 0.230× | confirmed_candidate |

最优源码 SHA-256：`ce8f5742f6ad731f31715ef3ad7397179b08b6c84fdb0a9bd9ba3d5929689486`。

## L1/09 · run_01

起点路线：`sve_k32_mtile4_nvec2`；workflow 最优：第 4 轮，3.026×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 4.149 s | 3.275 s | 0.789× | passed |
| 第 1 轮 | 2.985 s | 3.323 s | 1.113× | confirmed_candidate |
| 第 2 轮 | 3.312 s | 3.316 s | 1.001× | confirmed_candidate |
| 第 3 轮 | 1.764 s | 3.846 s | 2.180× | confirmed_candidate |
| **第 4 轮** | **1.833 s** | **5.547 s** | **3.026×** | **confirmed_candidate** |

最优源码 SHA-256：`9f8f85d0517f6a5ec71a9b08794b7937b284da272aa6ca8e35a67c1f5f65c362`。

## L1/10 · run_01

起点路线：`direct_sve_register_blocked`；workflow 最优：第 1 轮，1.170×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 3.308 s | 3.567 s | 1.078× | passed |
| **第 1 轮** | **3.022 s** | **3.536 s** | **1.170×** | **confirmed_candidate** |
| 第 2 轮 | 1.634 s | 1.074 s | 0.657× | confirmed_candidate |
| 第 3 轮 | 1.519 s | 1.591 s | 1.047× | confirmed_candidate |
| 第 4 轮 | 3.061 s | 3.541 s | 1.157× | confirmed_candidate |

最优源码 SHA-256：`9e219ddaa364a5b0e3279c4217faacc661afc458deb5b9217dfbe7c3fbcb315f`。

## L1/11 · run_02

起点路线：`sve_unpacked_register_blocked`；workflow 最优：第 4 轮，1.021×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 11.508 s | 6.511 s | 0.566× | passed |
| 第 1 轮 | 20.231 s | 11.852 s | 0.586× | confirmed_candidate |
| 第 2 轮 | 29.617 s | 12.429 s | 0.420× | confirmed_candidate |
| 第 3 轮 | 24.761 s | 12.546 s | 0.507× | confirmed_candidate |
| **第 4 轮** | **7.599 s** | **7.762 s** | **1.021×** | **confirmed_candidate** |

最优源码 SHA-256：`1190eb58623e93799a5cd5a9eada420e5444153bc757e3a3277403082c31ce1c`。

## L1/12 · run_02

起点路线：`row_broadcast_sve_stream`；workflow 最优：第 4 轮，1.052×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 0.005 s | 0.005 s | 1.051× | passed |
| 第 1 轮 | 0.005 s | 0.005 s | 0.967× | confirmed_candidate |
| 第 2 轮 | 0.005 s | 0.005 s | 1.034× | confirmed_candidate |
| 第 3 轮 | 0.006 s | 0.005 s | 0.892× | confirmed_candidate |
| **第 4 轮** | **0.005 s** | **0.005 s** | **1.052×** | **confirmed_candidate** |

最优源码 SHA-256：`97ea2aedc6df74752387ab94664453297353cdcc2b67025c5f1bb019e4b1849e`。

## L1/13 · run_03

起点路线：`sve_direct_8x2`；workflow 最优：第 4 轮，0.716×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 10.797 s | 2.764 s | 0.256× | passed |
| 第 1 轮 | 4.016 s | 2.758 s | 0.687× | confirmed_candidate |
| 第 2 轮 | 4.085 s | 2.908 s | 0.712× | confirmed_candidate |
| 第 3 轮 | — | — | — | coder_blocked |
| **第 4 轮** | **4.595 s** | **3.290 s** | **0.716×** | **confirmed_candidate** |

最优源码 SHA-256：`c361b0c24fc268d8f75732e50fceeb7695dc1264597c6f371062b9e5796e3dd6`。

## L1/14 · run_03

起点路线：`triangular_blocked_sve`；workflow 最优：第 4 轮，3.738×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 1.513 s | 2.778 s | 1.837× | passed |
| 第 1 轮 | 1.375 s | 2.802 s | 2.038× | confirmed_candidate |
| 第 2 轮 | 1.373 s | 2.797 s | 2.037× | confirmed_candidate |
| 第 3 轮 | 1.416 s | 2.782 s | 1.965× | confirmed_candidate |
| **第 4 轮** | **0.742 s** | **2.774 s** | **3.738×** | **confirmed_candidate** |

最优源码 SHA-256：`cb22ceaec94cd56c9a1e33885a499d935bc1f81f02eb8213a422f958530ba21c`。

## L1/15 · run_01

起点路线：`triangular_packed_b_sve`；workflow 最优：第 2 轮，3.664×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 1.127 s | 3.431 s | 3.044× | passed |
| 第 1 轮 | 1.287 s | 4.054 s | 3.149× | confirmed_candidate |
| **第 2 轮** | **0.919 s** | **3.368 s** | **3.664×** | **confirmed_candidate** |
| 第 3 轮 | 1.070 s | 3.418 s | 3.195× | confirmed_candidate |
| 第 4 轮 | 1.331 s | 3.406 s | 2.559× | confirmed_candidate |

最优源码 SHA-256：`c009fa0c690d8e7fb1a36c573802923a09f4ec58fed176cfd0b818359c042cf4`。

## L1/16 · run_02

起点路线：`packed_transposed_a_sve`；workflow 最优：起点，0.383×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| **起点** | **7.192 s** | **2.756 s** | **0.383×** | **passed** |
| 第 1 轮 | 7.529 s | 2.756 s | 0.366× | confirmed_candidate |
| 第 2 轮 | 14.308 s | 2.755 s | 0.193× | confirmed_candidate |
| 第 3 轮 | 13.087 s | 2.752 s | 0.210× | confirmed_candidate |
| 第 4 轮 | — | — | — | coder_blocked |

最优源码 SHA-256：`94212fb2d565d2274a4ad5c9c5230cb698829f9c75cd38091047a2eec717b0fb`。

## L1/17 · run_02

起点路线：`sve_kvector_4x4_blocked`；workflow 最优：第 1 轮，0.637×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 3.582 s | 2.195 s | 0.613× | passed |
| **第 1 轮** | **3.529 s** | **2.249 s** | **0.637×** | **confirmed_candidate** |
| 第 2 轮 | 4.465 s | 2.181 s | 0.489× | confirmed_candidate |
| 第 3 轮 | 5.260 s | 2.197 s | 0.418× | confirmed_candidate |
| 第 4 轮 | — | — | — | coder_blocked |

最优源码 SHA-256：`5ab2a5fb67733100241bb11a7552a3dbeffdf2831b1586a912ee7dc59e5908df`。

## L1/18 · run_02

起点路线：`packed_b_neon`；workflow 最优：第 1 轮，0.688×。

| 阶段 | 候选耗时 | 同轮参考 | 加速比 | 状态 |
|---|---:|---:|---:|---|
| 起点 | 9.323 s | 2.797 s | 0.300× | passed |
| **第 1 轮** | **4.069 s** | **2.798 s** | **0.688×** | **confirmed_candidate** |
| 第 2 轮 | — | — | — | invalid_candidate |
| 第 3 轮 | 4.150 s | 2.798 s | 0.674× | confirmed_candidate |
| 第 4 轮 | 5.947 s | 2.797 s | 0.470× | confirmed_candidate |

最优源码 SHA-256：`ebbbf9977ae0eb502cbb0f7ad7b37e4af8e64ce4ca377fdff4be2bb1377f8dba`。

## 运行状态解释

- `confirmed_candidate`：候选通过编译、ABI/资源和正确性检查，并完成配对计时；`not_faster` 或 `confirmed_improvement` 是相对于 workflow 历史的状态。
- `coder_blocked`：本轮没有可评测候选，计入轮数但不计入 85 条计时记录。
- `invalid_candidate`：候选未通过 Harness 评测；保留该轮位置，不计入加速比分布。
- 本表是当前 Opening Book 批次的结果整理；它没有同协议 control，因此不能单独估计 Opening Book 的因果收益。

原始结构化数据见 [L1/01–18 数据快照](assets/l1_18_four_round_snapshot.json)，18 题汇总箱线图见 [matmul 箱线图](figures/l1_matmul_speedup_18/l1_matmul_speedup_18.pdf)。
