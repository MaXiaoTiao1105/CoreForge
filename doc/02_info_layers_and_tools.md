# 信息分层规矩 & 工具框架

> 解决三个问题：硬件信息怎么采集、传给谁、上下文怎么不膨胀。
> 核心规矩：**静态一次采集落盘，动态只传增量，跨 agent 只走结构化 JSON。**

---

## 一、三层信息模型

| 层 | 内容 | 采集时机 | 落盘 | 每轮 prompt 开销 |
|---|---|---|---|---|
| **静态层** | 硬件画像 + 性能标定（实测带宽/峰值）+ 编译环境 + 编译配置 | 每台机器 **1 次** | `hw_profile.json` | 0（脚本按角色注入切片） |
| **任务层** | 任务卡：算子语义、shape/dtype、参考实现、正确性容差、roofline 理论值 | 每题 1 次 | `task.json` | coder ~500，planner 按需 |
| **动态层** | 评测摘要表 + 循环骨架 + 策略卡 + Ledger 增量 | 每轮 | 追加进 Ledger | Supervisor ~1.5k，planner ~2k |

**关键认知：硬件信息是静态的，天然不会随轮数膨胀。** 膨胀风险只存在于动态层，
而动态层已被"骨架代替全文、Ledger 压缩、策略卡 JSON 化"三件事压住。

## 二、硬件画像的切片分发表（谁拿哪块）

采集脚本产出的 `hw_profile.json` 由 harness 按角色**裁剪注入**，不整份下发：

| 角色 | 注入切片 | 约合 token |
|---|---|---|
| Supervisor | **无**（归一化比率已隐含硬件信息） | 0 |
| P1 算法 | 峰值 FLOPS（理论+实测）、roofline 分母 | ~40 |
| P2 访存 | L1d/L2/L3 容量与缓存行、实测带宽、NUMA | ~80 |
| P3 指令 | ISA flags、向量宽度、频率、gcc 版本 | ~80 |
| P4 并行 | 物理核数、SMT、NUMA、亲和性 | ~80 |
| Coder | ISA、对齐要求、固定编译 flags | ~60 |

单题全部角色加起来 < 400 token，且是常量——不随轮数增长。

## 三、工具清单（harness 侧，全部无 LLM）

| 工具 | 输入 → 输出 | 调用时机 | 备注 |
|---|---|---|---|
| `hw_probe.py` | — → `hw_profile.json` | 每机 1 次 | 已交付；含实测带宽/FLOPS 标定 |
| `bench.py` | 代码+任务 → 耗时中位数±σ、正确性、GFLOPS | 每次候选 | warmup+中位数+taskset 钉核+线程数对齐 |
| `perf_parse.py` | perf 原始输出 → 归一化指标表（~12 个数） | 每轮 1 次 | **代替 perf 翻译 agent** |
| `skeleton.py` | 源码 → 循环骨架 JSON（嵌套/stride/读写集） | 每轮 1 次 | 正则或 libclang；planner 只看这个 |
| `accept.py` | 历次成绩 → 接受/回滚决定 + 候选池状态 | 每轮 1 次 | 2σ 规则、观察期、top-2+1 多样性 |
| `ledger.py` | 策略卡+结果 → 追加/压缩/查询 | 每轮 | 压缩规则见 v2 文档 |
| `sweep.py` | 模板+参数网格 → 各配置成绩 | 卡含网格时 | optuna/网格均可 |
| `taskgen.py` | 250 题 → 标准任务卡（含 roofline 理论值） | 每题 1 次 | shape 分类也在这一步做 |

## 四、必须先定死的规矩

1. **静态/动态分离**：静态层只采集一次；任何 prompt 里都不允许出现
   "完整 lscpu 输出"或"完整 perf stat 输出"原文。
2. **归一化分母用实测值**：带宽用 stream triad 实测，峰值用 BLAS matmul 实测；
   理论值只作参考。机器负载/频率策略变了要重测。
3. **跨 agent 传递只走 JSON**（策略卡/指标表/骨架），禁止自然语言转述。
   Supervisor 唯一输出的是"病因+路由"决策，不搬运数据。
4. **编译配置进静态层**：`-O3 -march=native -fopenmp`（及是否开 -ffast-math）
   固定写死在 hw_profile 的 toolchain 段，任何 agent 不得修改。
5. **计时协议进静态层**：warmup 次数、重复次数、中位数、`taskset` 钉核、
   `OMP_NUM_THREADS` 与基线 `torch.set_num_threads` 强制对齐。
   ——这条直接消除"单线程 vs 多线程"的不可比问题。
6. **token 预算对账**：每轮结束记录实际 token；单轮 >10k 视为异常，
   先查是谁的上下文混入了别的角色的内容。

## 五、还缺什么（清单）

- [ ] `taskgen.py`：把 250 题批量转成标准任务卡 + 预计算每题 FLOPs/访存量
- [ ] `bench.py` 的正确性协议：随机输入 N 组、容差、非确定性检查（竞态检测复用）
- [ ] `skeleton.py`：先用正则做循环嵌套+stride 识别（能覆盖 80% 场景），
      不够再上 libclang
- [ ] 单题运行目录规范：`runs/<task_id>/round_<k>/{candidate_*.c, result.json}`
      —— 便于事后复盘策略卡兑现率
- [ ] 端到端 dry-run：用 1 道题把 `hw_probe → taskgen → Supervisor → P1 → Coder
      → sweep → bench → accept → ledger` 全链路跑一遍，对账 token 与耗时

## 六、本沙箱实采样例（example_hw_profile.json）

```
AMD EPYC 9K65 | 16核32线程 | AVX-512(向量宽16) | FMA | bf16
L1d 48K / L2 1M / L3 32M (64B line) | NUMA×1
gcc 13.3, -march=native ✓, OpenMP ✓
实测带宽 31.3 GB/s | BLAS 实测 299.7 GFLOPS | 理论峰值 2300.9 GFLOPS
```

注意实测 BLAS（300）远低于理论峰值（2300）——这正是"分母必须实测"的原因：
拿理论值当分母，归一化比率会虚低 7 倍，所有阈值判断都会失真。
