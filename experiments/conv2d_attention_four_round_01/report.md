# Conv2D 与纯 SDPA 各五题四轮评测

Conv2D 采用 run_01，Attention 采用用户授权重新运行的 run_02。每题从手写 naive C++ 出发，明确四轮预算，共 40 轮。ARM armv8_sve_codex，CPU 0 单线程，gpt-6.1-terra / high，固定代码 cbffc1c06b1480f567643a51cbc5d41bf478ec78。

PyTorch CPU 2.8.0+cpu 保留正常优化后端，分别调用 at::conv2d 和 at::scaled_dot_product_attention。候选及参考均计入输出分配与释放，候选内部 packing、布局转换、工作区均计入完整调用。

| 任务 | 运行 | naive ms | best ms | PyTorch ms | 对 naive | 对 PyTorch |
|---|---|---:|---:|---:|---:|---:|
| [CONV2D_01](../../runs/armv8_sve_codex/CONV2D_01/run_01/report.md) | run_01 | 283.3798 | 3.5174 | 4.1973 | 80.565× | 1.193× |
| [CONV2D_02](../../runs/armv8_sve_codex/CONV2D_02/run_01/report.md) | run_01 | 236.8881 | 1.1110 | 1.2533 | 213.229× | 1.128× |
| [CONV2D_03](../../runs/armv8_sve_codex/CONV2D_03/run_01/report.md) | run_01 | 653.0708 | 11.1970 | 9.0843 | 58.325× | 0.811× |
| [CONV2D_04](../../runs/armv8_sve_codex/CONV2D_04/run_01/report.md) | run_01 | 6.9238 | 0.2337 | 1.8021 | 29.623× | 7.710× |
| [CONV2D_05](../../runs/armv8_sve_codex/CONV2D_05/run_01/report.md) | run_01 | 24.1361 | 0.6825 | 0.6154 | 35.364× | 0.902× |
| [ATTENTION_01](../../runs/armv8_sve_codex/ATTENTION_01/run_02/report.md) | run_02 | 164.5751 | 22.0901 | 15.1678 | 7.450× | 0.687× |
| [ATTENTION_02](../../runs/armv8_sve_codex/ATTENTION_02/run_02/report.md) | run_02 | 861.3378 | 284.1707 | 364.0476 | 3.031× | 1.281× |
| [ATTENTION_03](../../runs/armv8_sve_codex/ATTENTION_03/run_02/report.md) | run_02 | 4.8935 | 2.1480 | 2.1042 | 2.278× | 0.980× |
| [ATTENTION_04](../../runs/armv8_sve_codex/ATTENTION_04/run_02/report.md) | run_02 | 3.6667 | 0.5522 | 5.6463 | 6.641× | 10.226× |
| [ATTENTION_05](../../runs/armv8_sve_codex/ATTENTION_05/run_02/report.md) | run_02 | 5.9307 | 3.3443 | 1.8006 | 1.773× | 0.538× |

对 naive 为初始耗时除以最终 best 耗时，对 PyTorch 为与该 best 匹配测量的 PyTorch 耗时除以 best 耗时。十题都确认改善，五题的最终记录快于对应 PyTorch。五种子正确性、每组九样本、确认提升的两次反序比较、每轮 Coder 最多三次调用及 best SHA 已审计。

40 轮结果为 {'confirmed_improvement': 19, 'not_faster': 18, 'improvement_unconfirmed': 3}。实际请求尝试 176 次，已知用量 1,793,647 tokens，含 3 次网络错误请求，其服务端用量未返回。这三次错误均发生在原 Conv2D 批次，Attention run_02 接口错误为零。金额以服务端实际账单为准。

多题计时存在明显时段波动。不能把跨时段 naive/best 倍率解释为严格隔离的优化收益，也不能把同组 PyTorch/best 倍率解释为稳定可重复的领先幅度。旧 best 在每次接纳时重新参与比较，但总表仍展示其历史成功测量。详见选路评估中的测量限制。

完整记录已镜像到 Mac 的 runs/armv8_sve_codex/<任务>/run_NN/，包括 start、admission、loop、报告和 summary；各运行新增本地 source_manifest.json 核对原始文件。共 15 个运行、2063 个原始文件、40,505,437 字节逐文件 SHA-256 与 ARM 相符。旧 Attention run_01 保留中断与失败原貌，结果表仅选 run_02。

Git 归档本报告、results.json 和 best/ 十份不可变源码。完整运行记录继续位于忽略的 runs/。Mac 主查看目录存在四个用户删除的 GEMM mock/策略文件，归档没有包含这些删除。

逐轮模型决策、路线与实测评估见 [选路评估](https://github.com/MaXiaoTiao1105/CoreForge/blob/dfcd4b4b1e73d4dedba41d495718dfc2cfd305fb/doc/13_conv2d_attention_results_and_search_review.md)。机器数据包含每轮角色决策、计划、父版本和测量，证据源指向完整运行目录。
