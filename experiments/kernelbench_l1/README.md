# KernelBench L1 图表与冻结数据

图表及绘图脚本读取同一目录下的 `figure_data/` 冻结快照。

| 目录 | 内容 |
|---|---|
| [full_l1/](full_l1/README.md) | 100 道题的类别分布、题目对比和优化轨迹 PDF，以及复现脚本 |
| [optimization_progress/](optimization_progress/README.md) | 34 道已完成四轮任务的六张 PDF、六张 PNG 和复现脚本 |
| `figure_data/` | JSON/CSV 数据、来源记录和 ARM 结果校验清单 |

数据包含原始来源记录、候选源码 SHA、ARM 评测路径和配对计时。路径字段记录原实验发生时的位置。数据准备、远程导出和校验脚本随各自的诊断记录归档。
