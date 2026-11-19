# KernelBench 三道试点：任务与 ARM CPU 参考适配

后续进展：L1/12 已补充候选 ABI、native driver 与 Architector 起点接口的离线 mock 验收，见 [16](16_architector_row_scale_start.md)；本页保留上一阶段参考验收记录。

2026-11-19；基于 CoreForge `5c0f7f44c8562370cbe6cb75cffca8d155c9617e`。
上游固定为 `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`。

本阶段已完成三道原尺寸任务的静态契约、输入/输出与模型状态适配、资源估算和 ARM 参考侧可行性检查。
它们标记为 `REFERENCE_ONLY=True`，尚未接入正式候选评测/搜索入口。没有创建候选源码、冻结 start、调用模型、修改旧 runs 或合并 main。
起点生成代码和具体调用流程按本次对齐留待后续讨论。

## 任务与来源

| CoreForge 任务 | KernelBench 原题 | 冻结规格与语义 | 单次逻辑体积 MiB |
|---|---|---|---:|
| `ROW_SCALE_01` | L1/12 | A=[4096]、B=[4096,4096]；A.unsqueeze(1)*B | 128.015625 |
| `CONV2D_06` | L1/82 | X=[16,64,512,512]；W=[64,1,3,3]；S=1、P=0、D=1、G=64、无 bias；Y=[16,64,510,510] | 2040.017822265625 |
| `LAYERNORM_01` | L1/40 | X/Y=[16,64,256,256]；normalized_shape=(64,256,256)、eps=1e-5；含完整 weight/bias | 544 |

CONV2D 延续既有 01–05 编号；原有任务与计时口径不变。上游题号及 SHA 通过每个新任务的 `UPSTREAM` 字段追溯。
原题文件逐字节保存在 [tasks/kernelbench](../tasks/kernelbench/)，连同 MIT 许可；它们是 **PyTorch 参考**，不属于候选或 start。

公共适配器 [tasks/_kernelbench_task.py](../tasks/_kernelbench_task.py) 从 [固定清单 JSON](kernelbench_l1_inventory.json) 读取契约，加载前验证官方源码 SHA-256。
清单仍是前次静态盘点快照，不将其中 `not_run`/null 改写为本轮成绩；本轮实测以本页和目标环境独立日志为准。

## 输入、参数、输出与状态

- 所有浮点为连续 FP32，原题输入均由官方 `torch.rand` 生成，保留 U[0,1)；模型先初始化，再调用官方 `get_inputs`。不把 NumPy 的均匀生成器替换成原题 RNG。
- `make_case(seed)` 显式使用 CPU RNG，保存/恢复调用者的 CPU RNG 状态和默认 device；使用非 FP32 默认 dtype 时拒绝。`get_inputs(rng, shape)` 从传入 RNG 取一个 uint32 CPU seed，再调用同一路径。
- 输入字典同时携带模型状态：卷积为 `conv2d.weight`，保持 PyTorch 默认 Kaiming 初始化（范围 [-1/3,1/3]）；LayerNorm 为 `ln.weight`、`ln.bias`，各 [64,256,256]，默认全一/全零。不折叠或丢弃仿射参数。
- `prepare_reference(inputs, shape)` 校验键、原尺寸、FP32 与连续布局，构造官方 Model 并严格绑定传入参数，返回仅执行完整 forward 的函数；初始化与绑定在该函数之外。参数与输入由 NumPy/torch 共享底层内存，不额外复制整份输入。
- `get_reference(inputs, shape)` 返回 `{"output": FP32 ndarray}`；输出形状必须与冻结契约一致。三题均保留 `training=True` 和 `no_grad`，无可变 running buffers；本轮用完整输入/状态 SHA 验证 forward 不改写它们。
- 不接受缩题。CPU RNG/后端与 CUDA 不保证逐位一致；本轮是 KernelBench ARM CPU 适配，不能充当官方 GPU 成绩。
- FP32 容差采用固定版本官方评测器约定：`rtol=atol=1e-4`，不继承旧 CoreForge 的 atol=1e-5。原始参数检查与额外非恒等仿射检查分开，后者用于验证状态绑定。

## ARM 验收与资源

目标通过 SSH `armv8_sve` 访问，项目位于 `/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge`。
PyTorch 2.8.0+cpu；CPU 0；ATen intra-op/interop、OMP、MKL、OpenBLAS 均为 1；种子 20261119。
每题独立进程、`timeout 10s`；地址空间上限 32768 MiB。峰值 RSS 是含 Python/PyTorch、数据、验证过程的整个进程峰值。

| 任务 | 准备 s | 单次 forward ms | 峰值 RSS MiB | 原尺寸结果 |
|---|---:|---:|---:|---|
| ROW_SCALE_01 | 0.140 | 18.964 | 351.9 | 通过 |
| CONV2D_06 | 2.126 | 1863.692 | 3277.0 | 通过 |
| LAYERNORM_01 | 0.566 | 121.558 | 1073.1 | 通过 |

所有输出检查了全量 shape/dtype/连续性/有限值，所有输入及参数检查了 forward 前后 SHA。
数值语义另检查三行完整广播；三处跨 batch/channel/边界的独立 FP64 depthwise 窗口；LayerNorm 首个样本在全部三个归一化轴上的 FP64 均值/有偏方差及两处输出，另以非恒等 scale/bias 检查绑定。
这些是参考可行性与抽样语义检查，不是候选全量正确性验收。
单次 Python 调用耗时含派发和输出分配，没有预热/多次采样，不能作正式性能基线或加速比。

| 任务 | 六组无共享逻辑体积 MiB | 六组输入/状态落盘 MiB | 可选完整 im2col MiB |
|---|---:|---:|---:|
| ROW_SCALE_01 | 768.094 | 384.094 | 0.000 |
| CONV2D_06 | 12240.107 | 6144.013 | 9144.141 |
| LAYERNORM_01 | 3264.000 | 1728.000 | 0.000 |

逻辑体积不等于 RSS 或 DRAM 流量；六组数据并未同时分配/落盘验证。
资源检查使用 `3×单次逻辑体积＋可选 workspace` 的保守情景筛选，再以 RLIMIT_AS 硬限制地址空间；该情景不是峰值保证，库的实际 workspace 可不同。
Depthwise 稠密乘加约 4.794 GFLOP；完整 im2col 是可选算法情景，不是本次后端实际分配的结论。
未来正式 Harness 的五组正确性＋计时组及 driver 副本需要另做资源接纳，不能据本轮单样本结果直接宣称完整运行可行。

复现每题（逐条运行，每条上限 10 秒；目录必须未存在，重跑更换实验编号）：

```bash
timeout 10s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tests/verify_kernelbench_reference.py --task ROW_SCALE_01 \
  --seed 20261119 --core 0 --memory-limit-mib 32768 \
  --output-dir experiments/local/kernelbench_pilot_reference_01/ROW_SCALE_01
```

另外两题分别替换 task 与输出目录末级为 `CONV2D_06`、`LAYERNORM_01`。
每题目录自含 `report.md`（目的、输入、命令与判据）、`result.json`（源码/数据 SHA、配置、检查、资源及诊断耗时）。目标环境原始证据保存在 `experiments/local/kernelbench_pilot_reference_01/`，不提交临时产物。

自动检查共 23 项通过：新契约 3 项，既有算法路线 7 项、Conv2D 7 项、Attention 6 项。
分别以 `timeout 10s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -p <文件名> -v` 运行；文件名为 `test_kernelbench_tasks.py`、`test_algorithm_routes.py`、`test_conv2d_tasks.py`、`test_attention_tasks.py`。

## 正式 Harness 的最小缺口

1. [run_task.py](../bench/run_task.py) 的 `--start-source` 必填，且首次运行必须评测现有源码、初始化 admission 后才进入模型轮次。没有无源码的初始化路径。本轮不提供绕过该要求的候选。
2. 现有任务 ABI 使用 `ARGS/SHAPE_KEYS/PROTOTYPE` 和 native driver；本轮三题是独立参考任务契约，未宣称符合候选 ABI。L1/82 几何可映射到已有 `conv2d_f32`，但仍需显式完成官方输入/权重键与现有 X/W/Bias 的桥接、driver 与 preflight 绑定。L1/12、40 尚需候选 ABI 和 native driver。
3. [algorithm_routes.py](../bench/algorithm_routes.py) 与 [role_context.py](../bench/role_context.py) 依赖现有候选任务结构。row_scale/layernorm 没有路线契约；Conv2D 有既有路线但不代表本题已接入模型。当前参考契约不能直接交给角色请求。
4. [round_loop.py](../bench/round_loop.py) 先读取既有 admission/state.json，无法替代起点初始化。正式资源接纳、全量正确性、失败/修复边界、start 冻结与成本记账属于后续起点工作，需要另行对齐。

本轮验收只覆盖任务与参考层；未生成起点、未编译新候选、未运行搜索或正式 native 计时。
