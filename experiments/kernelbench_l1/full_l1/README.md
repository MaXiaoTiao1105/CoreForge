# KernelBench L1：100 题性能图

本次交付使用 CCFA 实验分析、科学绘图与 PDF 检查流程，采用 Matplotlib 3.11.2、SciencePlots 2.2.2 的 science + nature + no-latex 样式；这是绘图样式选择，不表示期刊认证。Arial 字体已嵌入 PDF，起点为蓝色空心圆，最优为橙色菱形，灰色虚线表示 PyTorch CPU 的 1× 基线。

## 三张图

- `category_distribution.pdf`：九类起点/最优箱线图，叠加全部题目散点；7.0 × 3.8 英寸。箱体为原始加速比的 Q1–Q3，中线为中位数，须延伸至 1.5 IQR 范围内最远观测；超出须的点仍显示。Attention 只有一题，显示单点。
- `task_comparison.pdf`：全部 100 题起点与最终所选最优的连接点图，按类别分成 53 + 47 题两个面板；7.0 × 5.3 英寸。两面板使用相同纵轴；Attn. 为 Attention，Norm. 为 Normalization。
- `optimization_trajectory.pdf`：九类截至起点及第 1–4 轮的历史最优几何平均曲线，3 × 3 面板共享纵轴；7.0 × 4.8 英寸。高度用于保留可读字号；8–10.5 pt 字体，无置信区间。

## 口径与数据

加速比 = 同一评测阶段 PyTorch CPU 三组计时中位数 / 候选三组计时中位数；最优引用与源码 SHA、配对候选/参考耗时逐项核对。100 个题号各取一个已完成四轮的既定运行；三题补测和此前失败复测优先，未在多个 run 中按最高分挑选。输入均为官方原尺寸，CPU 参考与候选线程数及 CPU 绑定匹配。历史运行包含 CPU0 与 CPU80、多个硬件画像修订，不能描述为全部题目统一在 CPU80 测得；协议源码 SHA 一致，逐条配置与来源留存在数据快照。

箱线图表现不同题目之间的分布，不是重复实验的不确定性；几何平均对每题等权。失效候选不赋值，14 个 invalid/blocked 阶段在机器表中保留空值，优化曲线沿用此前最优。未过滤任何低于基线题目或离群值，Attention 单题不推断分布。所有图均明确使用对数纵轴。

分类：Matrix-related 包含 L1/01–18 的矩阵及缩放/结构化矩阵任务，并非 18 个纯 GEMM；Activation 包含 Softmax/LogSoftmax；Convolution 包含一维、二维、三维及转置卷积。各类映射可在 JSON/CSV 中逐题核对。

数据目录位于 `../figure_data/`：

- `full_l1_source_records.json`：100 题所选 run、528 次评测记录摘要、原始三组计时、硬件/协议、SHA 与远程证据路径；只读导出。
- `full_l1_arm_verification.json`：486 条有效评测逐一与 ARM 原始 results.json 对比通过，保存结果文件 SHA。
- `full_l1_results.json` / `full_l1_results.csv`：绘图输入及 500 个起点/轮次位置，保留无效候选空值、best-so-far 和所选最优标记。
- `full_l1_summary.csv`：各类汇总。

## 汇总

| 类别 | 题数 | 超过 PyTorch | 起点几何平均 | 最优几何平均 |
|---|---:|---:|---:|---:|
| Matrix-related | 18 | 8 | 0.802× | 1.182× |
| Activation | 15 | 14 | 1.802× | 2.331× |
| Normalization | 8 | 8 | 1.781× | 2.028× |
| Pooling | 6 | 6 | 7.044× | 11.242× |
| Reduction | 6 | 6 | 9.598× | 10.970× |
| Convolution | 35 | 29 | 0.962× | 1.727× |
| Scan | 5 | 5 | 1.425× | 3.090× |
| Loss | 6 | 6 | 3.479× | 4.045× |
| Attention | 1 | 0 | 0.495× | 0.977× |
| All | 100 | 82 | 1.521× | 2.302× |

## 英文图注

**Category distribution.** Paired speedups over PyTorch CPU for 100 original-size KernelBench L1 tasks, grouped into nine operator categories. Blue circles denote Architector starts and orange diamonds denote the selected best candidates after four search rounds. Boxes show the median and interquartile range across tasks, with 1.5-IQR whiskers; every task observation is overlaid. Attention has one task and is displayed as points. The dashed line marks parity with PyTorch; the y-axis is logarithmic.

**Task comparison.** Start and selected-best paired speedups for all 100 tasks, with observations from the same selected run connected. Task IDs are grouped by operator category. Both panels share a logarithmic y-axis; the dashed line marks PyTorch CPU parity.

**Optimization trajectory.** Geometric-mean best-so-far speedups across tasks in each operator category, from the Architector start through four search rounds. Invalid or blocked rounds retain the previous best. Panels share a logarithmic y-axis; n denotes the number of distinct tasks. No repeated-search uncertainty is inferred.

## 复现与验证

使用 `matplotlib==3.11.2 scienceplots==2.2.2 numpy==2.5.5` 和 Arial 字体，在本目录运行 `python plot.py`。脚本会读取相邻的冻结数据。

数据准备与远程只读导出脚本随 `kernelbench_full_figures_01` 诊断记录归档。原图制作时逐页检查了 PDF 尺寸、TrueType 字体嵌入和渲染效果。
