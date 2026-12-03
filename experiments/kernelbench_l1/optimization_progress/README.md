# KernelBench 优化过程图

数据快照：2026-11-27 16:02:48（Asia/Shanghai）。覆盖最新完整四轮运行：GEMM 18 题、Conv2D 16 题，共 34 题。

## 查看图像

每张图按论文双栏宽度 7 英寸制作，含最多 6 个任务面板；PDF 为矢量图并嵌入 TrueType 字体，PNG 为 600 dpi。

| 模块 | 题目 | 矢量 PDF | 高清 PNG |
|---|---|---|---|
| GEMM 1/3 | 01–06 | [PDF](gemm_speedup_01.pdf) | [PNG](gemm_speedup_01.png) |
| GEMM 2/3 | 07–12 | [PDF](gemm_speedup_02.pdf) | [PNG](gemm_speedup_02.png) |
| GEMM 3/3 | 13–18 | [PDF](gemm_speedup_03.pdf) | [PNG](gemm_speedup_03.png) |
| Conv2D 1/3 | 50、55、56、57、62、63 | [PDF](conv2d_speedup_01.pdf) | [PNG](conv2d_speedup_01.png) |
| Conv2D 2/3 | 65、69、71、78、80、82 | [PDF](conv2d_speedup_02.pdf) | [PNG](conv2d_speedup_02.png) |
| Conv2D 3/3 | 83、84、85、86 | [PDF](conv2d_speedup_03.pdf) | [PNG](conv2d_speedup_03.png) |

## 图例和数据含义

- 蓝色实线与圆点：各阶段候选的实测配对加速比。
- 朱红色虚线阶梯：截至该轮的历史最优加速比。
- 紫色空心菱形：workflow 最终选中的最优点，标签给出数值和轮次。
- 灰色点线：PyTorch CPU 的 1× 基线。
- Start 是 Architector 起点，R1–R4 是搜索轮次。修复轮采用该轮最终候选。
- L1/13 R3 blocked、L1/71 R3 invalid、L1/83 R4 blocked 均保留空缺；历史最优曲线在失败轮保持不变。
- 各任务纵轴从 0 开始，按本任务数值设置范围，面板之间的纵轴上限不同。

色彩使用 Okabe–Ito 配色，并通过圆点、空心菱形、实线、虚线和点线提供额外区分；字体约 8–11 pt，不依靠红绿差异。未指定具体期刊，因此采用通用论文双栏排版，并非某一刊物的专属模板。

## 来源和审计

GEMM 的 01、13、16、17、18 使用新复测；其余使用各自最新完整运行。Conv2D 的 75、81 未完成四轮，87 在快照时仍运行，三题未纳入完成组。之后产生的新结果不自动改变本快照。

加速比 = 同轮 PyTorch 参考耗时中位数 / 候选耗时中位数，最优按该比值选择；不同阶段的参考耗时可能发生漂移，故本图不等同于绝对延迟曲线。没有把优化轮次当成独立重复实验，不推导置信区间。

183 份评测与 ARM 原始 results.json 中的样本、状态、CPU、画像和候选身份已逐项交叉核对。记录没有独立的吞吐率字段，因此未制作吞吐对比，也未将时延倒数或估算 FLOP/s 当成实测吞吐。

数据与来源文件在 [figure_data](../figure_data/)：optimization_progress.json、optimization_progress.csv、source_records.json、arm_verification.json。

## 重现

依赖 Python 3、matplotlib、numpy。在当前图表目录执行：

```sh
python3 plot.py
```

plot.py 默认使用 ../figure_data/optimization_progress.json，也可显式指定 `--data` 与 `--output`。PNG 是按本次需求提供的高清预览，投稿优先使用 PDF。
