# KernelBench L1 全部卷积：起点、最终版本与搜索路径

快照：2026-12-01T08:23:33.907952+00:00（UTC；北京时间加 8 小时）。覆盖 L1/50、54–87，共35题：19道二维卷积/深度卷积题及16道一维/三维卷积题。34题完成四轮；L1/70 起点已通过，首轮 Planner 契约校验失败，尚无完整四轮结果。

## 读表口径

起点是本次 Architector + Opening Book 生成并冻结的版本；最终是 workflow 按配对 PyTorch 加速比保留的 best，不强制取第4轮。旧 CONV2D_01–05 的 naive 实验、早期失败运行及 A/B 实验不混入主表。75/81 使用 sequence_03，72 使用 sequence_05，73/74/76/77/79 使用 sequence_06，其他沿用各题已完成运行；旧尝试单列于机器快照。

候选及参考均为原题尺寸、ARM CPU80、单线程的三组计时中位数；表内耗时单位为毫秒，加速比 S=同阶段参考/候选。搜索倍率=S_final/S_start；候选降时=(1−T_final/T_start)×100%。前者按参考归一化，后者保留绝对耗时变化，两者都可能受跨阶段测量漂移影响。不能把起点优势直接解释成 Opening Book 的因果收益，仍需要同协议 control。

“模型秒”为按响应ID匹配的角色调用累计耗时，包含能定位的修复；“评测秒”为该阶段原始评测及 runtime repair 评测记录的累计 seconds，包含 Harness 编译、正确性、计时、perf 等流程，预检修复的耗时未全部包含在该列；失败记录也可能只有短时预检。两列不等于单次算子耗时，也不相加冒充精确阶段墙钟；任务总墙钟另外列出，未匹配调用明确保留。`confirmed_candidate` 只表示候选完成协议，是否改善见单独 performance。

## 起点与最终版本并排

| L1 | 题目 | 起点 ms | 起点参考 ms | 起点 S | 最终 best ms | best参考 ms | 最终 S | best阶段 | 搜索倍率 | 候选降时 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 50 | 11×11 Conv2D | 1806.153 | 1274.225 | 0.705× | 896.109 | 1276.477 | 1.424× | R4 | 2.019× | 50.4% |
| 54 | Conv3D | 1805.574 | 4234.445 | 2.345× | 1460.661 | 4158.670 | 2.847× | R3 | 1.214× | 19.1% |
| 55 | 非方输入 Conv2D | 15402.834 | 12893.427 | 0.837× | 12829.898 | 13424.033 | 1.046× | R4 | 1.250× | 16.7% |
| 56 | 非方核 Conv2D | 18780.054 | 9511.799 | 0.506× | 11311.149 | 9937.612 | 0.879× | R4 | 1.735× | 39.8% |
| 57 | 转置 Conv2D | 92199.495 | 18869.006 | 0.205× | 8545.099 | 18675.477 | 2.186× | R4 | 10.679× | 90.7% |
| 58 | 转置 Conv3D | 1536.665 | 1694.901 | 1.103× | 1131.066 | 1736.008 | 1.535× | R4 | 1.392× | 26.4% |
| 59 | 3×3×1 Conv3D | 2100.178 | 10423.868 | 4.963× | 2035.042 | 10394.112 | 5.108× | R4 | 1.029× | 3.1% |
| 60 | 非方核 Conv3D | 4858.628 | 6077.806 | 1.251× | 4426.287 | 6123.589 | 1.383× | R2 | 1.106× | 8.9% |
| 61 | 转置 Conv3D | 34757.059 | 8407.062 | 0.242× | 7908.306 | 8405.617 | 1.063× | R4 | 4.394× | 77.2% |
| 62 | 5×9 Conv2D | 6071.377 | 6483.663 | 1.068× | 6071.377 | 6483.663 | 1.068× | 起点 | 1.000× | 0.0% |
| 63 | 3×3 Conv2D | 22825.430 | 26689.277 | 1.169× | 16523.716 | 28947.979 | 1.752× | R4 | 1.498× | 27.6% |
| 64 | 转置 Conv1D | 48727.097 | 16550.610 | 0.340× | 12468.013 | 16789.749 | 1.347× | R2 | 3.965× | 74.4% |
| 65 | 非方核转置 Conv2D | 29479.236 | 12407.617 | 0.421× | 10704.662 | 14181.432 | 1.325× | R4 | 3.148× | 63.7% |
| 66 | 非方输入/核 Conv3D | 1977.607 | 2892.617 | 1.463× | 1941.717 | 2860.991 | 1.473× | R1 | 1.007× | 1.8% |
| 67 | Conv1D | 25170.992 | 14095.340 | 0.560× | 6827.969 | 15282.009 | 2.238× | R4 | 3.997× | 72.9% |
| 68 | 非方核转置 Conv3D | 69938.371 | 39694.824 | 0.568× | 29779.397 | 40387.920 | 1.356× | R4 | 2.390× | 57.4% |
| 69 | 非方输入/核转置 Conv2D | 16313.625 | 17919.329 | 1.098× | 14989.278 | 19479.095 | 1.300× | R1 | 1.183× | 8.1% |
| 70 | 转置 Conv3D | 45619.997 | 14855.270 | 0.326× | — | — | — | 未完成 | — | — |
| 71 | 非方输入转置 Conv2D | 7503.967 | 3215.158 | 0.428× | 5087.353 | 3231.975 | 0.635× | R2 | 1.483× | 32.2% |
| 72 | 分组转置 Conv3D | 526.512 | 277.673 | 0.527× | 406.254 | 267.486 | 0.658× | R4 | 1.248× | 22.8% |
| 73 | 转置 Conv3D（实际 groups=1） | 5678.915 | 3410.966 | 0.601× | 4229.443 | 3395.899 | 0.803× | R2 | 1.337× | 25.5% |
| 74 | 空洞转置 Conv1D | 17390.061 | 4748.151 | 0.273× | 3394.998 | 4555.002 | 1.342× | R3 | 4.914× | 80.5% |
| 75 | 分组空洞转置 Conv2D | 4865.807 | 1192.024 | 0.245× | 584.276 | 1605.382 | 2.748× | R2 | 11.216× | 88.0% |
| 76 | 空洞/步长 Conv1D | 18647.401 | 51267.762 | 2.749× | 18228.743 | 52734.769 | 2.893× | R1 | 1.052× | 2.2% |
| 77 | 空洞/步长转置 Conv3D | 1258.848 | 1708.487 | 1.357× | 960.939 | 1681.327 | 1.750× | R1 | 1.289× | 23.7% |
| 78 | padding 转置 Conv2D | 10418.335 | 10262.168 | 0.985× | 4691.063 | 10184.739 | 2.171× | R2 | 2.204× | 55.0% |
| 79 | 空洞/步长转置 Conv1D | 3254.000 | 2007.085 | 0.617× | 978.229 | 1774.097 | 1.814× | R4 | 2.940× | 69.9% |
| 80 | 空洞非方核 Conv2D | 20306.253 | 12329.480 | 0.607× | 17155.282 | 12035.741 | 0.702× | R2 | 1.155× | 15.5% |
| 81 | 空洞/步长转置 Conv2D | 352.581 | 636.402 | 1.805× | 352.195 | 870.046 | 2.470× | R4 | 1.369× | 0.1% |
| 82 | Depthwise 3×3 | 410.980 | 1859.724 | 4.525× | 410.980 | 1859.724 | 4.525× | 起点 | 1.000× | 0.0% |
| 83 | Depthwise 3×1 | 153.931 | 786.565 | 5.110× | 164.370 | 939.526 | 5.716× | R2 | 1.119× | -6.8% |
| 84 | 非方输入 Depthwise | 1787.770 | 6399.493 | 3.580× | 1727.625 | 6740.024 | 3.901× | R2 | 1.090× | 3.4% |
| 85 | Depthwise 3×7 | 382.177 | 844.652 | 2.210× | 374.161 | 850.765 | 2.274× | R3 | 1.029× | 2.1% |
| 86 | Depthwise＋pointwise | 3229.719 | 9666.476 | 2.993× | 2685.800 | 9634.067 | 3.587× | R2 | 1.198× | 16.8% |
| 87 | Pointwise Conv2D | 23751.609 | 48046.455 | 2.023× | 10452.249 | 35975.472 | 3.442× | R4 | 1.701× | 56.0% |

分组统计：19道Conv2D起点超过参考10题、最终16题；15道已完成Conv1D/3D起点超过参考7题、最终13题（另有L1/70未完成）。

34道完成题中，起点已快于参考 17/34，最终 best 快于参考 29/34；最终仍保留起点的题为 L1/62、L1/82。

## 优势出现于起点还是搜索

将快于参考的幅度表示为归一化节时 A=max(0,1−1/S)，能把起点已有优势和后续新增优势相加。下表单位为“参考耗时的百分点”；起点占比=A_start/A_final。它是已有记录的描述性拆分，参考随阶段变化，不是控制变量后的机制归因。最终仍慢于参考的题不计算优势占比。

| L1 | 起点已有节时 | 搜索新增节时 | 最终节时 | 起点占最终优势 |
|---:|---:|---:|---:|---:|
| 50 | 0.0 | 29.8 | 29.8 | 0.0% |
| 54 | 57.4 | 7.5 | 64.9 | 88.4% |
| 55 | 0.0 | 4.4 | 4.4 | 0.0% |
| 57 | 0.0 | 54.2 | 54.2 | 0.0% |
| 58 | 9.3 | 25.5 | 34.8 | 26.8% |
| 59 | 79.9 | 0.6 | 80.4 | 99.3% |
| 60 | 20.1 | 7.7 | 27.7 | 72.4% |
| 61 | 0.0 | 5.9 | 5.9 | 0.0% |
| 62 | 6.4 | 0.0 | 6.4 | 100.0% |
| 63 | 14.5 | 28.4 | 42.9 | 33.7% |
| 64 | 0.0 | 25.7 | 25.7 | 0.0% |
| 65 | 0.0 | 24.5 | 24.5 | 0.0% |
| 66 | 31.6 | 0.5 | 32.1 | 98.4% |
| 67 | 0.0 | 55.3 | 55.3 | 0.0% |
| 68 | 0.0 | 26.3 | 26.3 | 0.0% |
| 69 | 9.0 | 14.1 | 23.0 | 38.9% |
| 74 | 0.0 | 25.5 | 25.5 | 0.0% |
| 75 | 0.0 | 63.6 | 63.6 | 0.0% |
| 76 | 63.6 | 1.8 | 65.4 | 97.2% |
| 77 | 26.3 | 16.5 | 42.8 | 61.4% |
| 78 | 0.0 | 53.9 | 53.9 | 0.0% |
| 79 | 0.0 | 44.9 | 44.9 | 0.0% |
| 81 | 44.6 | 14.9 | 59.5 | 74.9% |
| 82 | 77.9 | 0.0 | 77.9 | 100.0% |
| 83 | 80.4 | 2.1 | 82.5 | 97.5% |
| 84 | 72.1 | 2.3 | 74.4 | 96.9% |
| 85 | 54.8 | 1.3 | 56.0 | 97.7% |
| 86 | 66.6 | 5.5 | 72.1 | 92.3% |
| 87 | 50.6 | 20.4 | 70.9 | 71.3% |

## 每题搜索轨迹

`继续/换路`取 Supervisor 原始 action；换路即便仍叫 direct，也可能改变访问及分块策略，不能仅凭 route_id 改变就认定跨算法家族。父版本按源SHA回溯为起点/Rn。表内所有决策与计划的完整原文、各角色耗时、源码SHA、全部三组样本、证据路径及原始评测JSON哈希保存在[数据快照](assets/l1_conv_start_search_snapshot.json)。

### L1/50 · 11×11 Conv2D

来源：`50_conv_standard_2D__square_input__square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_panel_im2col_neon`；最终保留：R4。任务总墙钟 1394.9 秒；模型调用 13 次、累计 265.5 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_panel_im2col_neon；工作区 46464 B | 1806.153 | 1274.225 | 0.705 | 通过 | 44.8 | 247.0 |
| R1 | 继续 / 起点 / P1 | NEON 空间微块 4→8，复用权重 | 1423.473 | 1272.826 | 0.894 | 更新best | 51.9 | 222.0 |
| R2 | 继续 / R1 / P1 | 换 SVE 微核并交错打包权重 | 2020.276 | 1262.804 | 0.625 | 未更快 | 54.6 | 260.7 |
| R3 | 继续 / R1 / P1 | 回到 NEON，K-major 权重打包 + lane FMA | 1180.057 | 1271.477 | 1.077 | 更新best | 52.6 | 205.8 |
| **R4 best** | 继续 / R3 / P1 | 按输出行特化内部面板展开，边界单独处理 | 896.109 | 1276.477 | 1.424 | 更新best | 61.7 | 189.2 |

各阶段角色耗时（秒）：起点 [Architector 44.8]；R1 [Supervisor 6.3, P1 15.7, Coder 29.8]；R2 [Supervisor 8.8, P1 13.2, Coder 32.6]；R3 [Supervisor 9.3, P1 13.4, Coder 29.9]；R4 [Supervisor 8.5, P1 14.2, Coder 39.0]。

实际路线：起点 `conv2d_panel_im2col_neon` → R1 `conv2d_panel_im2col_neon` → R2 `conv2d_panel_im2col_neon` → R3 `conv2d_panel_im2col_neon` → R4 `conv2d_panel_im2col_neon`。

起点 SHA：`7ca1cdfb51d768a93cd25c5487ac3a75eb0be66e6fbbed34375e0e5d37a850c6`；保留版本 SHA：`dcda84a2a71912e004e39c5c6925c0c2e6de151b75301662e2e4f9890150f97f`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_050/run_01`。

### L1/54 · Conv3D

来源：`54_conv_standard_3D__square_input__square_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv3d_direct_sve_spatial_oc8`；最终保留：R3。任务总墙钟 2737.0 秒；模型调用 13 次、累计 240.1 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_direct_sve_spatial_oc8；工作区 64 B | 1805.574 | 4234.445 | 2.345 | 通过 | 35.1 | 514.4 |
| R1 | 继续 / 起点 / P1 | oc8 × 双空间向量，共享权重广播 | 1507.325 | 4119.043 | 2.733 | 更新best | 50.5 | 495.3 |
| R2 | 继续 / R1 / P1 | K-major 权重打包，核宽 3 项展开 | 1588.483 | 4102.063 | 2.582 | 未更快 | 54.0 | 498.6 |
| **R3 best** | 继续 / R1 / P1 | 8 行块遍历，保留双向量 SVE | 1460.661 | 4158.670 | 2.847 | 更新best | 52.7 | 490.9 |
| R4 | 继续 / R3 / P1 | 行块 8→16 | 1454.902 | 4090.478 | 2.812 | 未更快 | 47.8 | 492.5 |

各阶段角色耗时（秒）：起点 [Architector 35.1]；R1 [Supervisor 8.9, P1 11.5, Coder 30.1]；R2 [Supervisor 10.0, P1 14.6, Coder 29.5]；R3 [Supervisor 10.6, P1 14.0, Coder 28.1]；R4 [Supervisor 7.6, P1 12.7, Coder 27.5]。

实际路线：起点 `conv3d_direct_sve_spatial_oc8` → R1 `conv3d_direct_sve_spatial_oc8` → R2 `conv3d_direct_sve_spatial_oc8` → R3 `conv3d_direct_sve_spatial_oc8` → R4 `conv3d_direct_sve_spatial_oc8`。

起点 SHA：`089ac7d9e121d91fe886d6d70a29a231a771342600cb544ea69601389af7ee94`；保留版本 SHA：`0ab11e94fd32498ba7d722824e5725e29a9e89e156c208df0cd8743176e884f4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_054/run_01`。

### L1/55 · 非方输入 Conv2D

来源：`55_conv_standard_2D__asymmetric_input__square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_panel_im2col_sve`；最终保留：R4。任务总墙钟 10599.0 秒；模型调用 13 次、累计 281.9 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_panel_im2col_sve；工作区 147456 B | 15402.834 | 12893.427 | 0.837 | 通过 | 44.2 | 2088.9 |
| R1 | 继续 / 起点 / P1 | oc8 × 双 SVE 向量，调用内权重打包 | 14952.689 | 13882.209 | 0.928 | 更新best | 56.9 | 2155.6 |
| R2 | 继续 / R1 / P1 | oc8 × 三向量，面板宽 3×VL | 13622.922 | 13580.485 | 0.997 | 更新best | 55.9 | 2005.6 |
| R3 | 继续 / R2 / P1 | K 循环两步展开，保留 8×3 微核 | 15382.710 | 13341.748 | 0.867 | 未更快 | 58.0 | 2095.4 |
| **R4 best** | 继续 / R2 / P1 | oc6 × 四向量，重排面板和权重 | 12829.898 | 13424.033 | 1.046 | 更新best | 66.9 | 1967.4 |

各阶段角色耗时（秒）：起点 [Architector 44.2]；R1 [Supervisor 10.6, P1 13.2, Coder 33.2]；R2 [Supervisor 9.2, P1 14.9, Coder 31.9]；R3 [Supervisor 12.0, P1 13.5, Coder 32.5]；R4 [Supervisor 11.5, P1 17.0, Coder 38.4]。

实际路线：起点 `conv2d_panel_im2col_sve` → R1 `conv2d_panel_im2col_sve` → R2 `conv2d_panel_im2col_sve` → R3 `conv2d_panel_im2col_sve` → R4 `conv2d_panel_im2col_sve`。

起点 SHA：`dd3991c3b1e4debcc86633a44a795a6f6dfad143470354677385660c9c564165`；保留版本 SHA：`76c8833f9f78b1eefd14e45323a3926bd2c28c3f194497ad4a670b21ae5d2f87`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_055/run_01`。

### L1/56 · 非方核 Conv2D

来源：`56_conv_standard_2D__asymmetric_input__asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_im2col`；最终保留：R4。任务总墙钟 8729.0 秒；模型调用 13 次、累计 306.5 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_im2col；工作区 573440 B | 18780.054 | 9511.799 | 0.506 | 通过 | 42.0 | 1937.5 |
| R1 | 继续 / 起点 / P1 | K=280 分块、oc8 × 双向量 SVE | 14972.589 | 9491.075 | 0.634 | 更新best | 57.6 | 1683.6 |
| R2 | 继续 / R1 / P2 | K=140、oc4 × 四向量，缩小工作集 | 13679.103 | 9622.387 | 0.703 | 更新best | 61.1 | 1604.2 |
| R3 | 继续 / R2 / P1 | oc6 × 四向量，减少 K 块数 | 15098.975 | 9617.947 | 0.637 | 未更快 | 72.7 | 1698.7 |
| **R4 best** | 继续 / R2 / P2 | 四步 K 展开 + lane-indexed SVE FMLA | 11311.149 | 9937.612 | 0.879 | 更新best | 73.1 | 1494.1 |

各阶段角色耗时（秒）：起点 [Architector 42.0]；R1 [Supervisor 9.5, P1 15.2, Coder 33.0]；R2 [Supervisor 10.5, P2 15.4, Coder 35.2]；R3 [Supervisor 11.2, P1 14.0, Coder 47.5]；R4 [Supervisor 12.2, P2 20.6, Coder 40.3]。

实际路线：起点 `conv2d_im2col` → R1 `conv2d_im2col` → R2 `conv2d_im2col` → R3 `conv2d_im2col` → R4 `conv2d_im2col`。

起点 SHA：`81497fea932bd242529133144017da426e1181406ead318b1d5c49bb11bc8bd1`；保留版本 SHA：`6d14b3ecadc7cf5822858b439b1fcc78f7ffb7252705793ef667a8ee987e96c4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_056/run_01`。

### L1/57 · 转置 Conv2D

来源：`57_conv_transposed_2D__square_input__square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_transpose_direct`；最终保留：R4。任务总墙钟 17029.4 秒；模型调用 15 次、累计 370.8 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_transpose_direct；工作区 0 B | 92199.495 | 18869.006 | 0.205 | 通过 | 41.1 | 7435.0 |
| R1 | 换路 / 起点 / P1 | 直接转置卷积→Winograd F(2×2,3×3)，64 tile 分块 | 12223.247 | 18597.159 | 1.521 | 更新best | 86.2 | 2378.7 |
| R2 | 继续 / R1 / P1 | 四通道 × 双 tile 向量，复用变换后权重 | 10606.170 | 19898.319 | 1.876 | 更新best | 76.9 | 2339.5 |
| R3 | 继续 / R2 / P1 | 八通道 × 双向量，增加变换输入复用 | 10499.446 | 20735.142 | 1.975 | 更新best | 71.0 | 2362.9 |
| **R4 best** | 继续 / R3 / P1 | 用 SVE 向量化输入及逆输出变换 | 8545.099 | 18675.477 | 2.186 | 更新best | 95.5 | 2138.2 |

各阶段角色耗时（秒）：起点 [Architector 41.1]；R1 [Supervisor 4.5, P3 14.3, Supervisor 5.1, P1 16.5, Coder 45.8]；R2 [Supervisor 10.2, P1 13.6, Coder 53.0]；R3 [Supervisor 10.6, P1 14.6, Coder 45.9]；R4 [Supervisor 10.9, P1 15.5, Coder 69.1]。

实际路线：起点 `conv2d_transpose_direct` → R1 `conv2d_transpose_winograd_f2x2_tiled` → R2 `conv2d_transpose_winograd_f2x2_tiled` → R3 `conv2d_transpose_winograd_f2x2_tiled` → R4 `conv2d_transpose_winograd_f2x2_tiled`。

起点 SHA：`23e08384623525ad7d16452ed88cd95d92aa0c38b072a8292629ec686c09ae83`；保留版本 SHA：`54296656c988b4331e10b8868ccdfc45f2a9bbca52edf43f225e5b91f1206e40`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_057/run_01`。

### L1/58 · 转置 Conv3D

来源：`58_conv_transposed_3D__asymmetric_input__asymmetric_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv3d_transpose_packed_channel_scatter`；最终保留：R4。任务总墙钟 1482.3 秒；模型调用 13 次、累计 285.6 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_transpose_packed_channel_scatter；工作区 215040 B | 1536.665 | 1694.901 | 1.103 | 通过 | 51.1 | 246.2 |
| R1 | 继续 / 起点 / P1 | packed NEON scatter 增加 4 输入行缓存分块 | 1293.469 | 1723.812 | 1.333 | 更新best | 61.0 | 231.1 |
| R2 | 继续 / R1 / P2 | 保留 4 行块，换 SVE 微核 | 1852.604 | 1742.632 | 0.941 | 未更快 | 60.5 | 266.8 |
| R3 | 继续 / R1 / P2 | 换 oc8 × 宽8 NEON，匹配权重打包 | 1181.034 | 1735.614 | 1.470 | 更新best | 58.4 | 225.1 |
| **R4 best** | 继续 / R3 / P1 | 高度块 4→2 行 | 1131.066 | 1736.008 | 1.535 | 更新best | 54.5 | 222.1 |

各阶段角色耗时（秒）：起点 [Architector 51.1]；R1 [Supervisor 7.0, P1 16.5, Coder 37.5]；R2 [Supervisor 9.1, P2 14.4, Coder 37.1]；R3 [Supervisor 9.7, P2 18.0, Coder 30.7]；R4 [Supervisor 10.0, P1 15.0, Coder 29.5]。

实际路线：起点 `conv3d_transpose_packed_channel_scatter` → R1 `conv3d_transpose_packed_channel_scatter` → R2 `conv3d_transpose_packed_channel_scatter` → R3 `conv3d_transpose_packed_channel_scatter` → R4 `conv3d_transpose_packed_channel_scatter`。

起点 SHA：`20e0e12a896f1b54606cfab8442f91b6a7796c443a6feb0888ba1fd6dd1987b2`；保留版本 SHA：`776434f4e3f5e789d485af04e7cc7878bdc9c3fd3aa70e94d4a0675ea2219a45`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_058/run_01`。

### L1/59 · 3×3×1 Conv3D

来源：`59_conv_standard_3D__asymmetric_input__square_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv2d_direct`；最终保留：R4。任务总墙钟 6776.7 秒；模型调用 15 次、累计 1079.3 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_direct；工作区 0 B | 2100.178 | 10423.868 | 4.963 | 通过 | 41.9 | 1134.0 |
| R1 | 继续 / 起点 / P1 | 直接 SVE 改 oc8 × 双空间向量 | 2083.970 | 10366.849 | 4.975 | 更新best | 49.2 | 1134.5 |
| R2 | 继续 / R1 / P2 | 完整向量试 non-temporal 输出存储 | 2209.050 | 10516.480 | 4.761 | 未更快 | 324.4 | 1149.8 |
| R3 | 继续 / R1 / P1 | oc4 × 四空间向量，普通存储 | 2150.767 | 10425.879 | 4.848 | 未更快 | 92.8 | 1142.1 |
| **R4 best** | 换路 / R1 / P1 | 换垂直空间复用：oc4 × 4相邻输出行 × VL | 2035.042 | 10394.112 | 5.108 | 更新best | 570.9 | 1131.7 |

各阶段角色耗时（秒）：起点 [Architector 41.9]；R1 [Supervisor 10.2, P1 11.3, Coder 27.8]；R2 [Supervisor 98.1, P2 84.5, Coder 141.8]；R3 [Supervisor 44.9, P1 17.8, Coder 30.1]；R4 [Supervisor 21.3, P3 230.9, Supervisor 27.8, P1 47.5, Coder 243.4]。

实际路线：起点 `conv2d_direct` → R1 `conv2d_direct` → R2 `conv2d_direct` → R3 `conv2d_direct` → R4 `conv3d_sve_vertical_output_tile`。

起点 SHA：`7d8b7c24007e46fad917e2b75e4987bc6df99791e9437573b14db48544a23b5a`；保留版本 SHA：`d16d5aee43877db0a8628fc7e0b320b9265448a164645386498b3f4cf7d9cfbc`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_059/run_01`。

### L1/60 · 非方核 Conv3D

来源：`60_conv_standard_3D__square_input__asymmetric_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv3d_direct_sve_outer_product`；最终保留：R2。任务总墙钟 4805.8 秒；模型调用 13 次、累计 595.7 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_direct_sve_outer_product；工作区 0 B | 4858.628 | 6077.806 | 1.251 | 通过 | 366.7 | 837.8 |
| R1 | 继续 / 起点 / P1 | 调用内打包 oc8 的 K-major 权重 | 4557.259 | 6062.435 | 1.330 | 更新best | 48.8 | 860.0 |
| **R2 best** | 继续 / R1 / P1 | 增大输出通道寄存器块 | 4426.287 | 6123.589 | 1.383 | 更新best | 53.5 | 826.5 |
| R3 | 继续 / R2 / P1 | SVE extract 复用七个核宽重叠输入 | 4847.803 | 6231.326 | 1.285 | 未更快 | 69.1 | 861.5 |
| R4 | 继续 / R2 / P1 | 两输出行空间块，保留已有微核 | 4399.534 | 6079.705 | 1.382 | 未更快 | 57.6 | 818.7 |

各阶段角色耗时（秒）：起点 [Architector 366.7]；R1 [Supervisor 9.3, P1 13.3, Coder 26.2]；R2 [Supervisor 9.5, P1 14.0, Coder 30.0]；R3 [Supervisor 12.1, P1 17.5, Coder 39.5]；R4 [Supervisor 10.1, P1 15.1, Coder 32.5]。

实际路线：起点 `conv3d_direct_sve_outer_product` → R1 `conv3d_direct_sve_outer_product` → R2 `conv3d_direct_sve_outer_product` → R3 `conv3d_direct_sve_outer_product` → R4 `conv3d_direct_sve_outer_product`。

起点 SHA：`77b3d70f2616d24059ab2bf13286e5de79f4f4b2657eca7b8622f2f9802dfcdb`；保留版本 SHA：`5e467defaa22f9d1b5994172edeb8d8bcd90f5e4fc640fda301ca9c5e668ad17`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_060/run_01`。

### L1/61 · 转置 Conv3D

来源：`61_conv_transposed_3D__square_input__square_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv3d_transpose_sve_gather`；最终保留：R4。任务总墙钟 8417.8 秒；模型调用 15 次、累计 327.4 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_transpose_sve_gather；工作区 0 B | 34757.059 | 8407.062 | 0.242 | 通过 | 46.5 | 2884.9 |
| R1 | 换路 / 起点 / P1 | 直接 gather→行分块 implicit GEMM，K64，oc4×双向量 | 11517.263 | 8413.644 | 0.731 | 更新best | 82.1 | 1401.5 |
| R2 | 继续 / R1 / P1 | oc8×单向量、K128，K 展开及连续权重流 | 11367.261 | 8408.027 | 0.740 | 更新best | 64.0 | 1385.1 |
| R3 | 继续 / R2 / P1 | oc8×双向量，复用每次权重加载 | 8918.935 | 8413.901 | 0.943 | 更新best | 64.4 | 1239.7 |
| **R4 best** | 继续 / R3 / P1 | oc8×三向量，增大空间寄存器块 | 7908.306 | 8405.617 | 1.063 | 更新best | 70.5 | 1173.6 |

各阶段角色耗时（秒）：起点 [Architector 46.5]；R1 [Supervisor 4.4, P3 9.8, Supervisor 7.4, P1 21.3, Coder 39.2]；R2 [Supervisor 11.3, P1 16.8, Coder 35.9]；R3 [Supervisor 11.8, P1 18.1, Coder 34.5]；R4 [Supervisor 13.4, P1 20.2, Coder 37.0]。

实际路线：起点 `conv3d_transpose_sve_gather` → R1 `conv3d_transpose_tiled_implicit_gemm_sve` → R2 `conv3d_transpose_tiled_implicit_gemm_sve` → R3 `conv3d_transpose_tiled_implicit_gemm_sve` → R4 `conv3d_transpose_tiled_implicit_gemm_sve`。

起点 SHA：`8e8dc8b036e0c082361f54d3217dba3176bc7604cdebffbaa2ea80f1deb28db5`；保留版本 SHA：`0a4e61bf2c97496fd847c4883112dc432c1892b6e38caaf3d6d3744b795a3fde`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_061/run_01`。

### L1/62 · 5×9 Conv2D

来源：`62_conv_standard_2D__square_input__asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_panel_im2col_neon`；最终保留：起点。任务总墙钟 7961.9 秒；模型调用 18 次、累计 2013.9 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| **起点 best** | Architector | conv2d_panel_im2col_neon；工作区 368640 B | 6071.377 | 6483.663 | 1.068 | 通过 | 43.8 | 929.3 |
| R1 | 继续 / 起点 / P2 | SVE 4×32 微核 + 固定完整/尾部 packer | 9481.379 | 6562.157 | 0.692 | 未更快 | 359.8 | 1123.6 |
| R2 | 继续 / 起点 / P1 | 回到 NEON 4×16，K 四步展开及流指针 | 8167.315 | 6587.217 | 0.807 | 未更快 | 901.1 | 1088.9 |
| R3 | 换路 / 起点 / P2 | 换直接 SVE，K-major 权重、2×8空间块 | 11279.185 | 6978.311 | 0.619 | 未更快 | 636.6 | 1266.0 |
| R4 | 换路 / 起点 / P1 | 换直接 NEON，4×16块 + 8位置尾部 | 15680.034 | 7228.939 | 0.461 | 未更快 | 72.7 | 1534.9 |

各阶段角色耗时（秒）：起点 [Architector 43.8]；R1 [Supervisor 45.9, P2 269.4, Coder 44.5]；R2 [Supervisor 175.9, P1 96.8, Coder 391.8, Coder修复 236.6]；R3 [Supervisor 20.0, P3 268.1, Supervisor 9.5, P2 17.4, Coder 321.5]；R4 [Supervisor 4.7, P3 9.5, Supervisor 8.4, P1 15.0, Coder 35.2]。

实际路线：起点 `conv2d_panel_im2col_neon` → R1 `conv2d_panel_im2col_neon` → R2 `conv2d_panel_im2col_neon` → R3 `conv2d_direct_sve_weightstationary` → R4 `conv2d_direct_neon_spatial_outputstationary`。

起点 SHA：`fbd975fb51d8a9d058d28da4cfe39a02e8ade21380dc3cfa86f33950f1a6b9fb`；保留版本 SHA：`fbd975fb51d8a9d058d28da4cfe39a02e8ade21380dc3cfa86f33950f1a6b9fb`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_062/run_01`。

### L1/63 · 3×3 Conv2D

来源：`63_conv_standard_2D__square_input__square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_direct_sve_spatial_oc8`；最终保留：R4。任务总墙钟 21971.9 秒；模型调用 15 次、累计 891.3 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_direct_sve_spatial_oc8；工作区 0 B | 22825.430 | 26689.277 | 1.169 | 通过 | 39.3 | 4134.5 |
| R1 | 继续 / 起点 / P1 | 直接 SVE 的 oc8 权重改 K-major 打包 | 21988.437 | 27315.014 | 1.242 | 更新best | 47.1 | 4064.6 |
| R2 | 继续 / R1 / P1 | 核宽三项展开、指针前进 | 22568.648 | 26404.013 | 1.170 | 未更快 | 516.2 | 4081.2 |
| R3 | 继续 / R1 / P2 | oc8×单空间向量，降低寄存器压力 | 33872.748 | 26831.515 | 0.792 | 未更快 | 220.2 | 4929.3 |
| **R4 best** | 换路 / R1 / P1 | 直接→64空间位置 im2col + SVE 外积微核 | 16523.716 | 28947.979 | 1.752 | 更新best | 68.4 | 3866.6 |

各阶段角色耗时（秒）：起点 [Architector 39.3]；R1 [Supervisor 9.0, P1 11.4, Coder 26.7]；R2 [Supervisor 146.4, P1 122.9, Coder 246.9]；R3 [Supervisor 183.7, P2 15.4, Coder 21.1]；R4 [Supervisor 4.2, P3 9.8, Supervisor 8.8, P1 16.3, Coder 29.3]。

实际路线：起点 `conv2d_direct_sve_spatial_oc8` → R1 `conv2d_direct_sve_spatial_oc8` → R2 `conv2d_direct_sve_spatial_oc8` → R3 `conv2d_direct_sve_spatial_oc8` → R4 `conv2d_tiled_im2col_sve_outer_product`。

起点 SHA：`45761bca7cdf7b761ca04b9ffa1341aab0bca93be4083ff8a42a0121bbc7c078`；保留版本 SHA：`30cc6734c3a9fe43e26e14952eeb4b4ab336bf345ccdb633db22ec89e1517483`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_063/run_01`。

### L1/64 · 转置 Conv1D

来源：`64_conv_transposed_1D.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv_transpose1d_sve_spatial_gather`；最终保留：R2。任务总墙钟 14058.4 秒；模型调用 13 次、累计 276.3 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv_transpose1d_sve_spatial_gather；工作区 0 B | 48727.097 | 16550.610 | 0.340 | 通过 | 47.1 | 4540.3 |
| R1 | 继续 / 起点 / P2 | 64位置+halo 输入打包，跨输出通道复用 | 13190.261 | 16686.600 | 1.265 | 更新best | 61.1 | 2308.1 |
| **R2 best** | 继续 / R1 / P2 | 双向量微核输出通道 4→8 | 12468.013 | 16789.749 | 1.347 | 更新best | 56.6 | 2270.0 |
| R3 | 继续 / R2 / P2 | 空间 tile 64→32 | 13919.706 | 16738.082 | 1.202 | 未更快 | 55.3 | 2365.1 |
| R4 | 继续 / R2 / P2 | 空间 tile 64→128 | 13110.707 | 16573.924 | 1.264 | 未更快 | 56.2 | 2293.1 |

各阶段角色耗时（秒）：起点 [Architector 47.1]；R1 [Supervisor 12.3, P2 13.0, Coder 35.8]；R2 [Supervisor 8.9, P2 14.4, Coder 33.3]；R3 [Supervisor 9.6, P2 14.1, Coder 31.6]；R4 [Supervisor 9.9, P2 14.5, Coder 31.7]。

实际路线：起点 `conv_transpose1d_sve_spatial_gather` → R1 `conv_transpose1d_sve_spatial_gather` → R2 `conv_transpose1d_sve_spatial_gather` → R3 `conv_transpose1d_sve_spatial_gather` → R4 `conv_transpose1d_sve_spatial_gather`。

起点 SHA：`c01691af482fdf0ab22fd1fe908898dae258d3420c70cde8ba50fb6abc331521`；保留版本 SHA：`eb1ff5049284693b2f2a444fae8421473ef4d5c3da032b3b1c36b56e9927cc69`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_064/run_01`。

### L1/65 · 非方核转置 Conv2D

来源：`65_conv_transposed_2D__square_input__asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_transpose_direct`；最终保留：R4。任务总墙钟 10613.5 秒；模型调用 15 次、累计 311.2 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_transpose_direct；工作区 0 B | 29479.236 | 12407.617 | 0.421 | 通过 | 41.6 | 2948.7 |
| R1 | 继续 / 起点 / P2 | 缓存分块 gather、权重打包、oc8×双SVE向量 | 13168.035 | 13774.782 | 1.046 | 更新best | 63.3 | 1816.7 |
| R2 | 继续 / R1 / P2 | oc8×三向量内部微核 | 13402.619 | 12375.746 | 0.923 | 未更快 | 64.6 | 1874.3 |
| R3 | 继续 / R1 / P2 | oc16×单向量内部微核 | 14702.278 | 12732.624 | 0.866 | 未更快 | 63.8 | 1921.8 |
| **R4 best** | 换路 / R1 / P2 | gather→逐tap GEMM overlap-add，复用输入tile | 10704.662 | 14181.432 | 1.325 | 更新best | 77.9 | 1736.6 |

各阶段角色耗时（秒）：起点 [Architector 41.6]；R1 [Supervisor 7.4, P2 18.3, Coder 37.7]；R2 [Supervisor 11.7, P2 14.8, Coder 38.1]；R3 [Supervisor 11.5, P2 20.7, Coder 31.6]；R4 [Supervisor 6.6, P3 15.2, Supervisor 8.7, P2 16.6, Coder 30.8]。

实际路线：起点 `conv2d_transpose_direct` → R1 `conv2d_transpose_direct` → R2 `conv2d_transpose_direct` → R3 `conv2d_transpose_direct` → R4 `conv2d_transpose_tiled_gemm_overlap_add`。

起点 SHA：`c8dcbfae15aa4e0f9ceba544230330275d51e05e441fc59af9513bdd40f9b949`；保留版本 SHA：`e21eb445c30d91d44ebc2524e4cba8f0608d8b25f21902437ecd0f7f72e2d10d`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_065/run_01`。

### L1/66 · 非方输入/核 Conv3D

来源：`66_conv_standard_3D__asymmetric_input__asymmetric_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv3d_panel_im2col_sve`；最终保留：R1。任务总墙钟 2255.9 秒；模型调用 15 次、累计 247.6 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_panel_im2col_sve；工作区 20160 B | 1977.607 | 2892.617 | 1.463 | 通过 | 44.9 | 389.9 |
| **R1 best** | 继续 / 起点 / P1 | oc8×双空间向量 SVE panel 微核 | 1941.717 | 2860.991 | 1.473 | 更新best | 45.0 | 387.7 |
| R2 | 继续 / R1 / P1 | 保留微核，调用内 K-major 权重打包 | 2209.603 | 2884.084 | 1.305 | 未更快 | 52.1 | 405.9 |
| R3 | 继续 / R1 / P1 | 回到未打包权重，K 两步展开 | 2027.005 | 2917.426 | 1.439 | 未更快 | 54.7 | 395.8 |
| R4 | 换路 / R1 / P1 | panel→直接宽度谓词卷积，免输入展开 | 2509.005 | 2898.584 | 1.155 | 未更快 | 51.0 | 423.6 |

各阶段角色耗时（秒）：起点 [Architector 44.9]；R1 [Supervisor 7.1, P1 11.5, Coder 26.4]；R2 [Supervisor 8.2, P1 14.8, Coder 29.2]；R3 [Supervisor 7.5, P1 13.1, Coder 34.1]；R4 [Supervisor 4.1, P3 8.1, Supervisor 6.2, P1 14.6, Coder 18.0]。

实际路线：起点 `conv3d_panel_im2col_sve` → R1 `conv3d_panel_im2col_sve` → R2 `conv3d_panel_im2col_sve` → R3 `conv3d_panel_im2col_sve` → R4 `conv3d_direct_spatial_sve`。

起点 SHA：`e004883e71e3c222350fc75439b701128df7a4fa5fba60dc6f6ed8d75c3d4505`；保留版本 SHA：`965cb5f12230155741f24a61af0f18bd0fffce20118688684d1490ec7fe7c128`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_066/run_01`。

### L1/67 · Conv1D

来源：`67_conv_standard_1D.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv1d_direct_spatial_neon`；最终保留：R4。任务总墙钟 11510.1 秒；模型调用 15 次、累计 297.5 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv1d_direct_spatial_neon；工作区 0 B | 25170.992 | 14095.340 | 0.560 | 通过 | 43.8 | 2843.7 |
| R1 | 继续 / 起点 / P1 | oc8×8位置 NEON、权重打包、256空间tile | 17623.370 | 14898.760 | 0.845 | 更新best | 61.6 | 2390.7 |
| R2 | 继续 / R1 / P1 | oc6×16位置 NEON + extract，128空间tile | 18349.053 | 15055.971 | 0.821 | 未更快 | 75.2 | 2471.8 |
| R3 | 换路 / R1 / P1 | 直接NEON→有界输入panel + SVE implicit GEMM | 6927.441 | 15018.592 | 2.168 | 更新best | 67.9 | 1744.6 |
| **R4 best** | 继续 / R3 / P1 | 已成功 SVE panel 宽度改为64 | 6827.969 | 15282.009 | 2.238 | 更新best | 49.0 | 1756.6 |

各阶段角色耗时（秒）：起点 [Architector 43.8]；R1 [Supervisor 7.8, P1 15.0, Coder 38.8]；R2 [Supervisor 13.3, P1 20.4, Coder 41.5]；R3 [Supervisor 6.4, P3 8.0, Supervisor 7.3, P1 18.7, Coder 27.5]；R4 [Supervisor 8.7, P1 14.7, Coder 25.6]。

实际路线：起点 `conv1d_direct_spatial_neon` → R1 `conv1d_direct_spatial_neon` → R2 `conv1d_direct_spatial_neon` → R3 `conv1d_panel_implicit_gemm_sve` → R4 `conv1d_panel_implicit_gemm_sve`。

起点 SHA：`c4005b7903aa425005b6e39de96373ca58d33476df58d2f2ead432df8031052b`；保留版本 SHA：`fda4a833bedcf8e0453320cc7d43bb64219cd187793192e77293748174fa5e5a`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_067/run_01`。

### L1/68 · 非方核转置 Conv3D

来源：`68_conv_transposed_3D__square_input__asymmetric_kernel.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`transpose3d_padded_gather_neon`；最终保留：R4。任务总墙钟 34746.6 秒；模型调用 17 次、累计 372.7 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | transpose3d_padded_gather_neon；工作区 37748736 B | 69938.371 | 39694.824 | 0.568 | 通过 | 53.5 | 7638.6 |
| R1 | 换路 / 起点 / P1 | padded gather→缓存分块 NEON overlap-safe scatter | 111083.198 | 39857.372 | 0.359 | 未更快 | 77.7 | 9972.1 |
| R2 | 换路 / 起点 / P1 | scatter→有界 implicit-im2col，输出tile暂存 | 31551.785 | 39731.631 | 1.259 | 更新best | 92.7 | 5007.6 |
| R3 | 继续 / R2 / P1 | 保留panel，换oc4运行时VL SVE微核 | 60670.176 | 39620.932 | 0.653 | 未更快 | 68.2 | 6753.4 |
| **R4 best** | 继续 / R2 / P1 | 回到NEON，优化patch展开及边界判断 | 29779.397 | 40387.920 | 1.356 | 更新best | 80.6 | 4997.2 |

各阶段角色耗时（秒）：起点 [Architector 53.5]；R1 [Supervisor 7.0, P3 11.7, Supervisor 5.7, P1 16.7, Coder 36.6]；R2 [Supervisor 6.7, P3 13.3, Supervisor 9.2, P1 17.0, Coder 46.5]；R3 [Supervisor 15.0, P1 18.1, Coder 35.2]；R4 [Supervisor 11.4, P1 16.6, Coder 52.6]。

实际路线：起点 `transpose3d_padded_gather_neon` → R1 `transpose3d_blocked_gemm_scatter_neon` → R2 `transpose3d_implicit_im2col_packed_neon` → R3 `transpose3d_implicit_im2col_packed_neon` → R4 `transpose3d_implicit_im2col_packed_neon`。

起点 SHA：`a152349991946d858a8f3801d1d1794c1abb4577db899ddaebc8ea92ac93461c`；保留版本 SHA：`a89aba44bf57fc16c4bb1f4b340aee43591906188c8b106e7326e6cca694e4b4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_068/run_01`。

### L1/69 · 非方输入/核转置 Conv2D

来源：`69_conv_transposed_2D__asymmetric_input__asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_transpose_padded_sve_gather`；最终保留：R1。任务总墙钟 13904.4 秒；模型调用 15 次、累计 1096.0 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_transpose_padded_sve_gather；工作区 9412608 B | 16313.625 | 17919.329 | 1.098 | 通过 | 49.4 | 2459.3 |
| **R1 best** | 继续 / 起点 / P1 | oc8 SVE及按通道块连续权重 | 14989.278 | 19479.095 | 1.300 | 更新best | 102.3 | 2445.8 |
| R2 | 继续 / R1 / P2 | 去整批padded input，内部直接读、边界独立 | 20708.290 | 19667.454 | 0.950 | 未更快 | 536.3 | 2860.9 |
| R3 | 继续 / R1 / P1 | 改行优先、行内通道的padded输入布局 | 14930.406 | 19339.798 | 1.295 | 未更快 | 59.6 | 2450.3 |
| R4 | 换路 / R1 / P1 | 换逐tap GEMM融合，8空间×8通道转置写回 | 16529.076 | 19986.286 | 1.209 | 未更快 | 348.4 | 2587.7 |

各阶段角色耗时（秒）：起点 [Architector 49.4]；R1 [Supervisor 43.2, P1 22.6, Coder 36.5]；R2 [Supervisor 73.3, P2 95.6, Coder 367.4]；R3 [Supervisor 13.4, P1 15.5, Coder 30.7]；R4 [Supervisor 14.3, P3 38.7, Supervisor 56.5, P1 24.9, Coder 214.0]。

实际路线：起点 `conv2d_transpose_padded_sve_gather` → R1 `conv2d_transpose_padded_sve_gather` → R2 `conv2d_transpose_padded_sve_gather` → R3 `conv2d_transpose_padded_sve_gather` → R4 `conv2d_transpose_tiled_tap_gemm_overlap_reduce_sve`。

起点 SHA：`842505e6f9ecec6cb699144db385c2b51eb180d446dac1dd2f17b121808c97c3`；保留版本 SHA：`7fc9a8302ba152ff514dac5cd0cf20025437c78ee9013404eb660fd713b692ff`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_069/run_01`。

### L1/70 · 转置 Conv3D

来源：`70_conv_transposed_3D__asymmetric_input__square_kernel.py`；批次 `l1_remaining_63_sequence_04` / `run_01`。

起点路线：`conv_transpose3d_direct_sve_width8co`；最终保留：未完成（仅起点有效）。任务总墙钟 5405.3 秒；模型调用 7 次、累计 1397.7 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv_transpose3d_direct_sve_width8co；工作区 124416 B | 45619.997 | 14855.270 | 0.326 | 通过 | 376.5 | 4005.6 |
| R1 中止 | 首轮决策未完成 | Planner 的 task/role 与 Supervisor 不符；未生成有效轮次候选 | — | — | — | 契约失败 | 1021.2 | — |

各阶段角色耗时（秒）：起点 [Architector 376.5]。

中止证据：`{'failure': {'type': 'ProviderCallError', 'reason': 'P1 contract validation failed: Planner task or role differs from Supervisor'}}`。首轮未完成，未填造四轮结果。

未归属到已完成阶段的调用：#2 Supervisor 18.6秒；#3 P3 278.8秒；#4 Supervisor 33.8秒；#5 P1 204.7秒；#6 P1 257.4秒；#7 P1 227.9秒。

起点 SHA：`6656d65a3adfda4f05a9886bb927723ecc79087f30eac671b0288365cb6ab03c`；保留版本 SHA：`6656d65a3adfda4f05a9886bb927723ecc79087f30eac671b0288365cb6ab03c`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_04/runs/opening_book/KERNELBENCH_L1_070/run_01`。

### L1/71 · 非方输入转置 Conv2D

来源：`71_conv_transposed_2D__asymmetric_input__square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_width_vectorized_direct`；最终保留：R2。任务总墙钟 6204.5 秒；模型调用 20 次、累计 3369.2 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_width_vectorized_direct；工作区 0 B | 7503.967 | 3215.158 | 0.428 | 通过 | 391.0 | 761.7 |
| R1 | 继续 / 起点 / P1 | 权重打包，oc8×双宽度向量SVE内部核 | 7705.961 | 3241.983 | 0.421 | 未更快 | 787.3 | 786.0 |
| **R2 best** | 换路 / 起点 / P2 | 换输出通道向量化 implicit GEMM，4空间×16通道 | 5087.353 | 3231.975 | 0.635 | 更新best | 883.2 | 603.4 |
| R3 | 继续 / R2 / P1 | 改8空间×8通道并转置写回 | — | — | — | 无效候选 | 772.2 | 18.5 |
| R4 | 继续 / R2 / P1 | 修复8×8打包lane及转置写回约定 | 5516.173 | 3261.811 | 0.591 | 未更快 | 535.5 | 658.6 |

各阶段角色耗时（秒）：起点 [Architector 391.0]；R1 [Supervisor 10.9, P1 100.2, Coder 362.3, Coder修复 314.0]；R2 [Supervisor 133.3, P3 114.7, Supervisor 47.4, P2 251.9, P2 131.2, P2 157.7, Coder 47.0]；R3 [Supervisor 137.9, P1 105.2, Coder 328.0, Coder修复 201.2]；R4 [Supervisor 11.6, P1 263.8, Coder 205.1, Coder修复 55.0]。

实际路线：起点 `conv2d_width_vectorized_direct` → R1 `conv2d_width_vectorized_direct` → R2 `conv2d_sve_blocked_implicit_gemm_oc` → R3 `conv2d_sve_blocked_implicit_gemm_oc` → R4 `conv2d_sve_blocked_implicit_gemm_oc`。

起点 SHA：`6430225a642243ef9ad9efcaf601017f4aa521c19b2037ad6a684f72b8a3d6e7`；保留版本 SHA：`b60138d6d358175842b320ef0cc1d3af3452922974e59150dcb4781d7db5ae18`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_071/run_01`。

### L1/72 · 分组转置 Conv3D

来源：`72_conv_transposed_3D_asymmetric_input_asymmetric_kernel___strided_padded_grouped_.py`；批次 `l1_remaining_63_sequence_05` / `run_02`。

起点路线：`conv_transpose3d_direct_sve_gather_width_repair`；最终保留：R4。任务总墙钟 4190.7 秒；模型调用 19 次、累计 3920.2 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv_transpose3d_direct_sve_gather_width_repair；工作区 0 B | 526.512 | 277.673 | 0.527 | 通过 | 622.9 | 84.5 |
| R1 | 继续 / 起点 / P1 | 双奇偶相位、16宽tile、连续输入及交错输出（失败） | — | — | — | 无效候选 | 908.1 | 8.1 |
| R2 | 继续 / 起点 / P2 | 恢复标准分组转置映射、output_padding边界及核坐标 | 526.108 | 269.485 | 0.512 | 未更快 | 556.1 | 83.6 |
| R3 | 换路 / 起点 / P1 | 换八奇偶相位描述符，连续masked输入（失败） | — | — | — | 无效候选 | 1011.1 | 4.4 |
| **R4 best** | 继续 / 起点 / P2 | 修复phase描述符及[全局输入通道,组内输出通道]权重索引 | 406.254 | 267.486 | 0.658 | 更新best | 822.1 | 80.9 |

各阶段角色耗时（秒）：起点 [Architector 454.0, Architector修复 168.9]；R1 [Supervisor 56.8, P1 181.3, Coder 359.2, Coder修复 310.8]；R2 [Supervisor 66.6, P2 227.4, Coder 262.1]；R3 [Supervisor 29.7, P3 239.0, Supervisor 33.6, P1 118.0, Coder 268.3, Coder修复 322.6]；R4 [Supervisor 147.0, P2 149.1, Coder 275.6, Coder修复 250.4]。

实际路线：起点 `conv_transpose3d_direct_sve_gather_width_repair` → R1 `conv_transpose3d_direct_sve_gather_width_repair` → R2 `conv_transpose3d_direct_sve_gather_width_repair` → R3 `conv_transpose3d_phase_lattice_sve_contiguous` → R4 `conv_transpose3d_phase_lattice_sve_contiguous`。

起点 SHA：`e53dcdaa4d9852b40cc5edeb71c33302de5ba6fafba5aee66f64c3197ec4c07a`；保留版本 SHA：`2729efe35e124174ed2e26254f02d1e87ceeda9947a422b93272573d95b878e9`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_05/runs/opening_book/KERNELBENCH_L1_072/run_02`。

### L1/73 · 转置 Conv3D（实际 groups=1）

来源：`73_conv_transposed_3D_asymmetric_input_square_kernel__strided_padded__grouped.py`；批次 `l1_remaining_63_sequence_06` / `run_01`。

起点路线：`conv3d_transpose_packed_sve`；最终保留：R2。任务总墙钟 6488.1 秒；模型调用 24 次、累计 3852.1 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv3d_transpose_packed_sve；工作区 134339000 B | 5678.915 | 3410.966 | 0.601 | 通过 | 489.4 | 722.3 |
| R1 | 换路 / 起点 / P1 | packed-channel归约→宽度SVE gather，oc4复用 | 12778.475 | 3343.152 | 0.262 | 未更快 | 868.9 | 1212.7 |
| **R2 best** | 换路 / 起点 / P1 | 换奇偶分解，连续输入、oc4、交错输出 | 4229.443 | 3395.899 | 0.803 | 更新best | 91.5 | 632.6 |
| R3 | 换路 / R2 / P2 | 换2×2×32空间tile，去完整权重打包（失败） | — | — | — | 无效候选 | 1114.8 | 23.7 |
| R4 | 换路 / R2 / P2 | 换1×1×16 slab，约4.5KiB source panel复用（失败） | — | — | — | 无效候选 | 1287.5 | 36.8 |

各阶段角色耗时（秒）：起点 [Architector 489.4]；R1 [Supervisor 18.3, P3 217.5, Supervisor 62.1, P1 115.7, Coder 405.9, Coder修复 49.4]；R2 [Supervisor 4.7, P3 14.9, Supervisor 5.6, P1 20.0, Coder 46.4]；R3 [Supervisor 76.1, P3 267.6, Supervisor 51.1, P2 99.1, Coder 385.8, Coder修复 235.2]；R4 [Supervisor 18.3, P3 209.5, Supervisor 50.8, P2 254.6, Coder 459.5, Coder修复 294.8]。

实际路线：起点 `conv3d_transpose_packed_sve` → R1 `conv3d_transpose_width_vectorized_gather_sve` → R2 `conv3d_transpose_parity_contiguous_width_sve` → R3 `conv3d_transpose_spatial_cache_blocked_sve` → R4 `conv3d_transpose_local_im2col_parity_panel_sve`。

起点 SHA：`6177d6a6f812a6c3d0231df5596c176477685ea9100da93c0d8508ea15cc722e`；保留版本 SHA：`6dd0ea1581eb37b0cbf4bc8cbe0aae1b8aa85dc5e6bafe9c9138d688ba9a29d2`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_06/runs/opening_book/KERNELBENCH_L1_073/run_01`。

### L1/74 · 空洞转置 Conv1D

来源：`74_conv_transposed_1D_dilated.py`；批次 `l1_remaining_63_sequence_06` / `run_02`。

起点路线：`conv1d_transpose_sve_channel_tile_repaired`；最终保留：R3。任务总墙钟 7900.4 秒；模型调用 18 次、累计 3042.3 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv1d_transpose_sve_channel_tile_repaired；工作区 40992 B | 17390.061 | 4748.151 | 0.273 | 通过 | 707.5 | 1602.8 |
| R1 | 换路 / 起点 / P1 | 通道向量化→空间SVE，oc4，内部与边界隔离 | 12084.219 | 4660.423 | 0.386 | 更新best | 668.7 | 1219.7 |
| R2 | 换路 / R1 / P1 | 换输入panel驻留，128位置+halo，oc8完成块 | 3406.944 | 4537.369 | 1.332 | 更新best | 793.5 | 664.7 |
| **R3 best** | 继续 / R2 / P1 | panel tile 128→256 | 3394.998 | 4555.002 | 1.342 | 更新best | 491.9 | 665.9 |
| R4 | 继续 / R3 / P1 | panel tile 256→320 | 3406.272 | 4545.323 | 1.334 | 未更快 | 380.7 | 668.0 |

各阶段角色耗时（秒）：起点 [Architector 432.4, Architector修复 275.1]；R1 [Supervisor 19.7, P3 151.0, Supervisor 45.1, P1 126.5, Coder 326.4]；R2 [Supervisor 56.7, P3 267.9, Supervisor 38.0, P1 123.1, Coder 307.9]；R3 [Supervisor 162.1, P1 83.9, Coder 245.9]；R4 [Supervisor 115.6, P1 90.3, Coder 174.9]。

实际路线：起点 `conv1d_transpose_sve_channel_tile_repaired` → R1 `conv1d_transpose_sve_spatial_output_block_direct` → R2 `conv1d_transpose_sve_tiled_input_panel_gemm` → R3 `conv1d_transpose_sve_tiled_input_panel_gemm` → R4 `conv1d_transpose_sve_tiled_input_panel_gemm`。

起点 SHA：`7e7be716d8def6bb2068e38f738352281569cfc7050aee9c7df3db577b07d9c6`；保留版本 SHA：`8a0072db74ef3422a7c8bf23a44ab3e30c25ebbcd575b50292e9a391d4a7fcd4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_06/runs/opening_book/KERNELBENCH_L1_074/run_02`。

### L1/75 · 分组空洞转置 Conv2D

来源：`75_conv_transposed_2D_asymmetric_input_asymmetric_kernel_strided__grouped____padded____dilated__.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`conv_transpose_gather_sve`；最终保留：R2。任务总墙钟 3045.8 秒；模型调用 17 次、累计 1718.6 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv_transpose_gather_sve；工作区 18404 B | 4865.807 | 1192.024 | 0.245 | 通过 | 289.6 | 479.0 |
| R1 | 换路 / 起点 / P1 | 换模数/余数特化24列tile、输出通道权重打包 | 529.052 | 1194.097 | 2.257 | 更新best | 287.5 | 196.8 |
| **R2 best** | 继续 / R1 / P2 | 四相邻输出位置寄存器转置、连续NCHW写回 | 584.276 | 1605.382 | 2.748 | 更新best | 562.8 | 214.9 |
| R3 | 继续 / R2 / P1 | 同余类四位置复用权重，再局部重排 | 503.155 | 1173.645 | 2.333 | 未更快 | 351.7 | 213.4 |
| R4 | 继续 / R2 / P2 | 调整相邻输出行的零行写入调度 | 640.793 | 1202.493 | 1.877 | 未更快 | 226.9 | 215.5 |

各阶段角色耗时（秒）：起点 [Architector 289.6]；R1 [Supervisor 23.0, P3 156.0, Supervisor 46.0, P1 15.8, Coder 46.7]；R2 [Supervisor 117.0, P2 136.6, Coder 309.2]；R3 [Supervisor 10.1, P1 17.1, Coder 280.3, Coder修复 44.3]；R4 [Supervisor 10.3, P2 17.2, Coder 142.5, Coder修复 56.8]。

实际路线：起点 `conv_transpose_gather_sve` → R1 `conv_transpose_tiled_residue_sve` → R2 `conv_transpose_tiled_residue_sve` → R3 `conv_transpose_tiled_residue_sve` → R4 `conv_transpose_tiled_residue_sve`。

起点 SHA：`298ce4aba4ba18191374d73f5446a7726db2176b8cbcc635beda7092052a144b`；保留版本 SHA：`17d9a275fa5b58e5294ed18bb435f00f6ff9874c2c5e641b3ff4faaa8ed7c944`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_075/run_01`。

### L1/76 · 空洞/步长 Conv1D

来源：`76_conv_standard_1D_dilated_strided__.py`；批次 `l1_remaining_63_sequence_06` / `run_01`。

起点路线：`conv1d_panel_im2col_sve`；最终保留：R1。任务总墙钟 27376.2 秒；模型调用 15 次、累计 388.0 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv1d_panel_im2col_sve；工作区 196608 B | 18647.401 | 51267.762 | 2.749 | 通过 | 40.1 | 5670.0 |
| **R1 best** | 继续 / 起点 / P1 | panel输入复用：oc8×双空间SVE向量 | 18228.743 | 52734.769 | 2.893 | 更新best | 55.9 | 5745.9 |
| R2 | 继续 / R1 / P2 | 空间panel 256→512 | 20757.246 | 36481.694 | 1.758 | 未更快 | 171.6 | 4560.5 |
| R3 | 继续 / R1 / P1 | 保留256 panel，K-major oc8权重打包 | 18081.686 | 38833.220 | 2.148 | 未更快 | 57.8 | 4801.0 |
| R4 | 换路 / R1 / P1 | panel→stride3直接SVE gather | 46794.716 | 36309.661 | 0.776 | 未更快 | 62.7 | 6205.9 |

各阶段角色耗时（秒）：起点 [Architector 40.1]；R1 [Supervisor 14.3, P1 13.8, Coder 27.9]；R2 [Supervisor 68.2, P2 42.3, Coder 61.0]；R3 [Supervisor 15.4, P1 12.5, Coder 29.9]；R4 [Supervisor 5.6, P3 9.4, Supervisor 8.0, P1 15.6, Coder 24.0]。

实际路线：起点 `conv1d_panel_im2col_sve` → R1 `conv1d_panel_im2col_sve` → R2 `conv1d_panel_im2col_sve` → R3 `conv1d_panel_im2col_sve` → R4 `conv1d_direct_sve_strided_gather`。

起点 SHA：`2beb54eef944d3246debca9ad3c5aa23aa1f3bcc4c40930e921e9326e7c34c50`；保留版本 SHA：`c67ff67214f6875aa06c5aae2f69314ba56b92353c3f7cd44fad77f30a77ce69`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_06/runs/opening_book/KERNELBENCH_L1_076/run_01`。

### L1/77 · 空洞/步长转置 Conv3D

来源：`77_conv_transposed_3D_square_input_square_kernel___padded____dilated____strided__.py`；批次 `l1_remaining_63_sequence_06` / `run_01`。

起点路线：`transpose3d_parity_sparse_direct`；最终保留：R1。任务总墙钟 1539.5 秒；模型调用 15 次、累计 306.0 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | transpose3d_parity_sparse_direct；工作区 2228224 B | 1258.848 | 1708.487 | 1.357 | 通过 | 48.0 | 258.5 |
| **R1 best** | 继续 / 起点 / P1 | 奇偶稀疏直接核改oc8×双空间向量 | 960.939 | 1681.327 | 1.750 | 更新best | 55.6 | 240.5 |
| R2 | 继续 / R1 / P1 | 保留微核，调用内tap-major权重打包 | 996.928 | 1707.848 | 1.713 | 未更快 | 59.9 | 244.4 |
| R3 | 继续 / R1 / P1 | 去整输出预清零，改每位置单次写入 | 990.614 | 1704.323 | 1.720 | 未更快 | 62.5 | 241.7 |
| R4 | 换路 / R1 / P1 | 换有界零填充panel + 打包权重SVE外积 | 1012.622 | 1688.638 | 1.668 | 未更快 | 80.0 | 243.1 |

各阶段角色耗时（秒）：起点 [Architector 48.0]；R1 [Supervisor 8.6, P1 12.5, Coder 34.4]；R2 [Supervisor 10.7, P1 13.4, Coder 35.8]；R3 [Supervisor 10.9, P1 15.3, Coder 36.3]；R4 [Supervisor 4.3, P3 11.4, Supervisor 8.6, P1 19.2, Coder 36.5]。

实际路线：起点 `transpose3d_parity_sparse_direct` → R1 `transpose3d_parity_sparse_direct` → R2 `transpose3d_parity_sparse_direct` → R3 `transpose3d_parity_sparse_direct` → R4 `transpose3d_panel_im2col_sve_gemm`。

起点 SHA：`5c8b4314fe5951864e26430140287b7243f1d80ceeafa8cc180ac953dadd9581`；保留版本 SHA：`a809e9378eed097ed29678033a23569cee6a008b0d0f44f3e2ccf7b767d847e4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_06/runs/opening_book/KERNELBENCH_L1_077/run_01`。

### L1/78 · padding 转置 Conv2D

来源：`78_conv_transposed_2D_asymmetric_input_asymmetric_kernel___padded__.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_transpose_direct`；最终保留：R2。任务总墙钟 8756.4 秒；模型调用 17 次、累计 2801.9 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_transpose_direct；工作区 481536 B | 10418.335 | 10262.168 | 0.985 | 通过 | 51.5 | 1223.6 |
| R1 | 继续 / 起点 / P1 | 直接SVE空间块 双→四向量 | 4844.179 | 10220.171 | 2.110 | 更新best | 555.7 | 1148.1 |
| **R2 best** | 继续 / R1 / P1 | 冻结形状下预计算panel/权重及输出基址 | 4691.063 | 10184.739 | 2.171 | 更新best | 699.9 | 1155.4 |
| R3 | 继续 / R2 / P1 | 三行ring复用相邻行，仅刷新一行 | 4696.327 | 10105.987 | 2.152 | 未更快 | 499.2 | 1125.3 |
| R4 | 继续 / R2 / P1 | 内部绕过水平panel，直接读原输入 | 7893.050 | 10203.870 | 1.293 | 未更快 | 995.6 | 1294.4 |

各阶段角色耗时（秒）：起点 [Architector 51.5]；R1 [Supervisor 57.0, P1 153.9, Coder 241.0, Coder修复 103.7]；R2 [Supervisor 38.2, P1 163.1, Coder 277.4, Coder修复 221.1]；R3 [Supervisor 55.9, P1 81.5, Coder 163.9, Coder修复 198.0]；R4 [Supervisor 147.6, P1 180.2, Coder 358.3, Coder修复 309.5]。

实际路线：起点 `conv2d_transpose_direct` → R1 `conv2d_transpose_direct` → R2 `conv2d_transpose_direct` → R3 `conv2d_transpose_direct` → R4 `conv2d_transpose_direct`。

起点 SHA：`3bcc9b0acb9060220f861432d9005ca7a6a5fcd77aa63f4bd715ce42d46ebb3e`；保留版本 SHA：`e3d4c6bdb474dddc8dbb3d4bab6286041bccac188ad00cda6ec1e95191ead4d9`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_078/run_01`。

### L1/79 · 空洞/步长转置 Conv1D

来源：`79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__.py`；批次 `l1_remaining_63_sequence_06` / `run_01`。

起点路线：`transpose1d_polyphase_sve_gather`；最终保留：R4。任务总墙钟 1924.2 秒；模型调用 13 次、累计 320.8 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | transpose1d_polyphase_sve_gather；工作区 0 B | 3254.000 | 2007.085 | 0.617 | 通过 | 46.5 | 428.0 |
| R1 | 继续 / 起点 / P2 | 128位置含padding输入tile，跨oc8复用 | 1182.139 | 1778.946 | 1.505 | 更新best | 71.1 | 300.3 |
| R2 | 继续 / R1 / P2 | 双空间向量并行，增加独立累加链 | 1094.332 | 1799.131 | 1.644 | 更新best | 68.4 | 290.9 |
| R3 | 继续 / R2 / P2 | 空间tile 128→256 | 1090.449 | 1788.191 | 1.640 | 未更快 | 65.7 | 292.6 |
| **R4 best** | 继续 / R2 / P2 | oc4×四空间向量，保留128位置tile | 978.229 | 1774.097 | 1.814 | 更新best | 69.2 | 286.4 |

各阶段角色耗时（秒）：起点 [Architector 46.5]；R1 [Supervisor 12.6, P2 17.0, Coder 41.5]；R2 [Supervisor 10.9, P2 14.6, Coder 42.8]；R3 [Supervisor 10.6, P2 13.3, Coder 41.7]；R4 [Supervisor 9.7, P2 15.6, Coder 43.9]。

实际路线：起点 `transpose1d_polyphase_sve_gather` → R1 `transpose1d_polyphase_sve_gather` → R2 `transpose1d_polyphase_sve_gather` → R3 `transpose1d_polyphase_sve_gather` → R4 `transpose1d_polyphase_sve_gather`。

起点 SHA：`ad7ead9983dad7417410458c9efdfc1cf5538bace8733bfc77a307a2602c9181`；保留版本 SHA：`62c6c5f600f27bba735e68bc7392d1a87a6c0fa4dfba5f915e901798df8b0e83`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_06/runs/opening_book/KERNELBENCH_L1_079/run_01`。

### L1/80 · 空洞非方核 Conv2D

来源：`80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_direct_sve_oc8`；最终保留：R2。任务总墙钟 12385.6 秒；模型调用 18 次、累计 1337.5 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_direct_sve_oc8；工作区 0 B | 20306.253 | 12329.480 | 0.607 | 通过 | 260.2 | 2222.7 |
| R1 | 继续 / 起点 / P1 | oc8交错权重打包 + 双宽度向量 | 17523.747 | 11688.106 | 0.667 | 更新best | 413.7 | 2090.8 |
| **R2 best** | 继续 / R1 / P2 | 小空间宏块 + 输入通道分块、部分输出暂存 | 17155.282 | 12035.741 | 0.702 | 更新best | 284.6 | 1991.5 |
| R3 | 换路 / R2 / P1 | 换64位置panel + 手写SVE GEMM | 19631.007 | 12117.851 | 0.617 | 未更快 | 282.7 | 2052.5 |
| R4 | 换路 / R2 / P2 | 换横向Winograd F(2,3)，四输出通道复用变换输入 | 27726.930 | 11743.389 | 0.424 | 未更快 | 96.3 | 2685.4 |

各阶段角色耗时（秒）：起点 [Architector 260.2]；R1 [Supervisor 8.1, P1 13.2, Coder 356.4, Coder修复 36.1]；R2 [Supervisor 14.0, P2 19.0, Coder 251.6]；R3 [Supervisor 4.7, P3 9.4, Supervisor 64.7, P1 150.3, Coder 53.6]；R4 [Supervisor 5.5, P3 18.0, Supervisor 7.4, P2 21.6, Coder 43.8]。

实际路线：起点 `conv2d_direct_sve_oc8` → R1 `conv2d_direct_sve_oc8` → R2 `conv2d_direct_sve_oc8` → R3 `conv2d_panel_im2col_sve_gemm` → R4 `conv2d_horizontal_winograd_f2x3_sve`。

起点 SHA：`19e969dceab9678f989c85bffa5165a2337d409dde9254507a5097a7e321280d`；保留版本 SHA：`8328bb6e7b898ec90f21a3fcb56403bd6639e84bbe0d823e03af858ddb43ffb3`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_080/run_01`。

### L1/81 · 空洞/步长转置 Conv2D

来源：`81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py`；批次 `l1_remaining_63_sequence_03` / `run_01`。

起点路线：`stride_residue_sparse_transpose`；最终保留：R4。任务总墙钟 1089.0 秒；模型调用 15 次、累计 315.2 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | stride_residue_sparse_transpose；工作区 73920 B | 352.581 | 636.402 | 1.805 | 通过 | 43.8 | 145.4 |
| R1 | 继续 / 起点 / P1 | 每四通道输出行tile临近计算时初始化 | 396.422 | 635.538 | 1.603 | 未更快 | 51.2 | 148.4 |
| R2 | 继续 / 起点 / P2 | 增大空间向量化、直接strided输出 | 454.039 | 675.289 | 1.487 | 未更快 | 68.9 | 154.4 |
| R3 | 换路 / 起点 / P1 | 换输出通道向量化GEMM，行暂存及零交错写回 | 348.781 | 637.568 | 1.828 | 更新best | 71.7 | 149.7 |
| **R4 best** | 继续 / R3 / P2 | SVE向量化暂存→NCHW转置及零交错 | 352.195 | 870.046 | 2.470 | 更新best | 79.6 | 170.2 |

各阶段角色耗时（秒）：起点 [Architector 43.8]；R1 [Supervisor 10.8, P1 16.2, Coder 24.2]；R2 [Supervisor 9.4, P2 13.1, Coder 46.4]；R3 [Supervisor 3.9, P3 8.8, Supervisor 5.8, P1 18.2, Coder 35.0]；R4 [Supervisor 12.3, P2 15.5, Coder 51.7]。

实际路线：起点 `stride_residue_sparse_transpose` → R1 `stride_residue_sparse_transpose` → R2 `stride_residue_sparse_transpose` → R3 `blocked_channel_gemm_contiguous_interleave` → R4 `blocked_channel_gemm_contiguous_interleave`。

起点 SHA：`7825216225cf47e9f46112ac677c5af3d402ba83987e46adca2cce6631e67051`；保留版本 SHA：`efb11c75cc9cb8ff49d374608c2b5dc2d6ac160bcfefabbe77fc03a9fe78fdd4`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_remaining_63_sequence_03/runs/opening_book/KERNELBENCH_L1_081/run_01`。

### L1/82 · Depthwise 3×3

来源：`82_conv_depthwise_2D_square_input_square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_direct_sve_spatial`；最终保留：起点。任务总墙钟 2237.7 秒；模型调用 17 次、累计 912.1 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| **起点 best** | Architector | conv2d_direct_sve_spatial；工作区 0 B | 410.980 | 1859.724 | 4.525 | 通过 | 23.2 | 263.5 |
| R1 | 继续 / 起点 / P1 | 双空间SVE向量展开 | 411.124 | 1850.444 | 4.501 | 未更快 | 121.2 | 261.9 |
| R2 | 继续 / 起点 / P1 | 相邻双输出行输入加载复用 | 437.185 | 1839.321 | 4.207 | 未更快 | 141.9 | 261.1 |
| R3 | 换路 / 起点 / P2 | 换四tile NEON Winograd F(2×2,3×3) | 556.886 | 1853.730 | 3.329 | 未更快 | 285.0 | 271.8 |
| R4 | 换路 / 起点 / P1 | 回直接SVE，四输出向量共享滑动输入 | 412.327 | 1831.515 | 4.442 | 未更快 | 340.8 | 262.9 |

各阶段角色耗时（秒）：起点 [Architector 23.2]；R1 [Supervisor 8.6, P1 10.5, Coder 102.1]；R2 [Supervisor 10.8, P1 14.2, Coder 116.9]；R3 [Supervisor 3.8, P3 10.8, Supervisor 34.6, P2 194.3, Coder 41.5]；R4 [Supervisor 52.1, P3 201.6, Supervisor 27.2, P1 17.5, Coder 42.3]。

实际路线：起点 `conv2d_direct_sve_spatial` → R1 `conv2d_direct_sve_spatial` → R2 `conv2d_direct_sve_spatial` → R3 `conv2d_depthwise_winograd_f2x2_neon` → R4 `conv2d_direct_sve_sliding_window_block4`。

起点 SHA：`cf659b1698882e3bb327f9bf9c8fe1e24b406a8fb0b2e11679b5b245ae923727`；保留版本 SHA：`cf659b1698882e3bb327f9bf9c8fe1e24b406a8fb0b2e11679b5b245ae923727`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_082/run_01`。

### L1/83 · Depthwise 3×1

来源：`83_conv_depthwise_2D_square_input_asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`depthwise_3x1_sve_direct`；最终保留：R2。任务总墙钟 1674.6 秒；模型调用 13 次、累计 1140.4 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | depthwise_3x1_sve_direct；工作区 0 B | 153.931 | 786.565 | 5.110 | 通过 | 282.2 | 127.4 |
| R1 | 继续 / 起点 / P1 | 2行×双宽度向量，复用输入行 | 168.045 | 778.323 | 4.632 | 未更快 | 272.4 | 129.4 |
| **R2 best** | 继续 / 起点 / P2 | 仅宽度四向量展开 | 164.370 | 939.526 | 5.716 | 更新best | 215.5 | 137.8 |
| R3 | 继续 / R2 / P2 | 仅宽度双向量展开，降低压力 | 170.824 | 908.026 | 5.316 | 未更快 | 255.3 | 136.0 |
| R4 | 继续 / R2 / P1 | 试non-temporal输出存储；Coder阻塞，无候选 | — | — | — | Coder阻塞 | 115.0 | — |

各阶段角色耗时（秒）：起点 [Architector 282.2]；R1 [Supervisor 10.8, P1 90.2, Coder 171.3]；R2 [Supervisor 59.7, P2 49.7, Coder 106.2]；R3 [Supervisor 87.7, P2 74.4, Coder 93.2]；R4 [Supervisor 91.8, P1 16.9, Coder 6.4]。

实际路线：起点 `depthwise_3x1_sve_direct` → R1 `depthwise_3x1_sve_direct` → R2 `depthwise_3x1_sve_direct` → R3 `depthwise_3x1_sve_direct` → R4 `depthwise_3x1_sve_direct`。

起点 SHA：`e3ebde16425e546dae6cc896ae0672e6106793e2b7222610b774775c9bcc5be3`；保留版本 SHA：`7ee3cf2359fe7ffd92ffae93495ba60d404fa6bb0add2fcc30d83a6adff0459d`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_083/run_01`。

### L1/84 · 非方输入 Depthwise

来源：`84_conv_depthwise_2D_asymmetric_input_square_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`conv2d_depthwise_direct_sve_rowpair`；最终保留：R2。任务总墙钟 6734.1 秒；模型调用 13 次、累计 1837.1 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_depthwise_direct_sve_rowpair；工作区 0 B | 1787.770 | 6399.493 | 3.580 | 通过 | 317.7 | 961.8 |
| R1 | 继续 / 起点 / P1 | 双输出行×四向量滚动加载 | 2027.546 | 6658.350 | 3.284 | 未更快 | 556.7 | 969.9 |
| **R2 best** | 继续 / 起点 / P2 | 双输出行×双向量，缩短源向量生命周期 | 1727.625 | 6740.024 | 3.901 | 更新best | 455.4 | 962.8 |
| R3 | 继续 / R2 / P1 | 完整块换non-temporal输出存储 | 1855.366 | 6927.869 | 3.734 | 未更快 | 136.1 | 994.7 |
| R4 | 继续 / R2 / P2 | 固定形状/步长特化，127行对及独立尾部 | 1835.415 | 6926.900 | 3.774 | 未更快 | 371.2 | 1000.7 |

各阶段角色耗时（秒）：起点 [Architector 317.7]；R1 [Supervisor 71.8, P1 129.4, Coder 355.6]；R2 [Supervisor 56.4, P2 61.8, Coder 337.2]；R3 [Supervisor 8.3, P1 12.0, Coder 115.8]；R4 [Supervisor 45.4, P2 77.6, Coder 248.2]。

实际路线：起点 `conv2d_depthwise_direct_sve_rowpair` → R1 `conv2d_depthwise_direct_sve_rowpair` → R2 `conv2d_depthwise_direct_sve_rowpair` → R3 `conv2d_depthwise_direct_sve_rowpair` → R4 `conv2d_depthwise_direct_sve_rowpair`。

起点 SHA：`2760c89831a6e7300e09d34838df04a6a4296394c046e480b8deecac2d67cf04`；保留版本 SHA：`f80ebc94ffa2883602d80ba12e823b5fd2ddefd71098d15c56488a9de7859b7c`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_084/run_01`。

### L1/85 · Depthwise 3×7

来源：`85_conv_depthwise_2D_asymmetric_input_asymmetric_kernel.py`；批次 `l1_conv2d_19_four_round_01` / `run_02`。

起点路线：`conv2d_depthwise_sve_direct`；最终保留：R3。任务总墙钟 1409.6 秒；模型调用 16 次、累计 670.1 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | conv2d_depthwise_sve_direct；工作区 0 B | 382.177 | 844.652 | 2.210 | 通过 | 433.2 | 145.8 |
| R1 | 继续 / 起点 / P1 | 双宽度向量，21 tap权重广播复用 | 404.550 | 843.791 | 2.086 | 未更快 | 48.7 | 146.2 |
| R2 | 继续 / 起点 / P2 | 单累加器+SVE extract复用重叠输入 | 400.602 | 847.497 | 2.116 | 未更快 | 51.0 | 144.6 |
| **R3 best** | 换路 / 起点 / P1 | 换竖向Winograd F(2,3)，宽度SVE | 374.161 | 850.765 | 2.274 | 更新best | 66.3 | 141.9 |
| R4 | 继续 / R3 / P1 | 四输出行、双Winograd行对，复用输入及广播 | 413.327 | 824.661 | 1.995 | 未更快 | 70.9 | 145.3 |

各阶段角色耗时（秒）：起点 [Architector 408.9, Architector修复 24.3]；R1 [Supervisor 8.6, P1 14.1, Coder 26.0]；R2 [Supervisor 9.8, P2 16.1, Coder 25.1]；R3 [Supervisor 3.7, P3 11.4, Supervisor 5.6, P1 20.0, Coder 25.6]；R4 [Supervisor 10.3, P1 18.1, Coder 42.4]。

实际路线：起点 `conv2d_depthwise_sve_direct` → R1 `conv2d_depthwise_sve_direct` → R2 `conv2d_depthwise_sve_direct` → R3 `conv2d_depthwise_vertical_winograd_f2x3_sve` → R4 `conv2d_depthwise_vertical_winograd_f2x3_sve`。

起点 SHA：`165eee777e8d61d6928ff15a61dc21efb2ed19d60f23810ad32f82ad698f4877`；保留版本 SHA：`c6bfc3eb57ffb281561e2e356d5ac2422e27617bf2c6c89635f7e2510603a30b`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_085/run_02`。

### L1/86 · Depthwise＋pointwise

来源：`86_conv_depthwise_separable_2D.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`direct_depthwise_panel_pointwise`；最终保留：R2。任务总墙钟 5552.2 秒；模型调用 13 次、累计 305.5 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | direct_depthwise_panel_pointwise；工作区 32768 B | 3229.719 | 9666.476 | 2.993 | 通过 | 41.7 | 1071.2 |
| R1 | 继续 / 起点 / P1 | pointwise输出通道块4→8 | 3227.347 | 9595.302 | 2.973 | 未更快 | 61.2 | 1064.3 |
| **R2 best** | 继续 / 起点 / P1 | pointwise oc4×双空间向量 | 2685.800 | 9634.067 | 3.587 | 更新best | 66.4 | 1030.2 |
| R3 | 继续 / R2 / P1 | pointwise oc4×四空间向量 | 2690.117 | 9489.531 | 3.528 | 未更快 | 70.5 | 1024.4 |
| R4 | 继续 / R2 / P1 | 回到双向量微核，depthwise panel宽128→64 | 2704.906 | 9413.890 | 3.480 | 未更快 | 65.8 | 1052.1 |

各阶段角色耗时（秒）：起点 [Architector 41.7]；R1 [Supervisor 10.8, P1 11.6, Coder 38.8]；R2 [Supervisor 10.5, P1 14.5, Coder 41.4]；R3 [Supervisor 11.1, P1 14.1, Coder 45.3]；R4 [Supervisor 11.8, P1 13.6, Coder 40.4]。

实际路线：起点 `direct_depthwise_panel_pointwise` → R1 `direct_depthwise_panel_pointwise` → R2 `direct_depthwise_panel_pointwise` → R3 `direct_depthwise_panel_pointwise` → R4 `direct_depthwise_panel_pointwise`。

起点 SHA：`467f3c977426e9c1df9c3b2dd305dc09100d8268106d33274d711121bb562581`；保留版本 SHA：`1d8932266f7bd03706fb9c70b7a54c6a0932cad04177409686881a8eec698ac7`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_086/run_01`。

### L1/87 · Pointwise Conv2D

来源：`87_conv_pointwise_2D.py`；批次 `l1_conv2d_19_four_round_01` / `run_01`。

起点路线：`pointwise_spatial_sve_direct`；最终保留：R4。任务总墙钟 24231.4 秒；模型调用 15 次、累计 294.7 秒。

| 阶段 | 决策 / 父版本 / Planner | 具体计划 | 候选 ms | 参考 ms | S | 结果 | 模型秒 | 评测秒 |
|---|---|---|---:|---:|---:|---|---:|---:|
| 起点 | Architector | pointwise_spatial_sve_direct；工作区 0 B | 23751.609 | 48046.455 | 2.023 | 通过 | 37.2 | 5659.7 |
| R1 | 继续 / 起点 / P1 | 直接oc8×双空间SVE向量 | 25299.546 | 35945.908 | 1.421 | 未更快 | 65.2 | 5058.0 |
| R2 | 继续 / 起点 / P2 | 回oc4，空间tile256→64 | 24660.211 | 35396.917 | 1.435 | 未更快 | 54.5 | 4978.1 |
| R3 | 换路 / 起点 / P1 | 换输入micro-panel及K-major权重打包，oc4×双向量 | 11148.327 | 36109.419 | 3.239 | 更新best | 80.8 | 4141.3 |
| **R4 best** | 继续 / R3 / P1 | packed微核改oc8×双向量 | 10452.249 | 35975.472 | 3.442 | 更新best | 57.0 | 4095.0 |

各阶段角色耗时（秒）：起点 [Architector 37.2]；R1 [Supervisor 11.7, P1 15.7, Coder 37.9]；R2 [Supervisor 10.3, P2 14.5, Coder 29.6]；R3 [Supervisor 3.9, P3 10.5, Supervisor 7.7, P1 21.3, Coder 37.4]；R4 [Supervisor 9.2, P1 15.9, Coder 31.9]。

实际路线：起点 `pointwise_spatial_sve_direct` → R1 `pointwise_spatial_sve_direct` → R2 `pointwise_spatial_sve_direct` → R3 `pointwise_sve_packed_input_panels` → R4 `pointwise_sve_packed_input_panels`。

起点 SHA：`5ba7e046e3851b3f207bb677c17e86c16cffdf645c441f9ca6702b0b72fe237f`；保留版本 SHA：`8017839f40c68b23df94a1c653f58e98c00f8c486cdf06009646eabbaf6e6500`。

原始协调端运行：`/home/cnndev/coreforge-coordinator/experiments/local/l1_conv2d_19_four_round_01/runs/opening_book/KERNELBENCH_L1_087/run_01`。

## 如何决定下一步细看哪里

已有 17 道完成题在起点超过参考，说明需要先看 Architector 如何利用工作负载结构和 Opening Book 形成这些起点；其中 L1/62、L1/82 的四轮搜索没有替换起点，应重点看失败分支的预算消耗，而不是把最终领先全部记为搜索成果。

最终best恰好来自换路当轮的题为L1/59、63、65、71、73、85（6题）；其他换路题的最终成果可能来自后续路线内优化，也可能回到旧best，必须沿父SHA判断。

对起点≤1而最终>1、或搜索倍率较大的题，应优先追踪真正更新best的轮次。L1/50 是路线内优化的清晰样例；L1/57、61、63、65、67、75、81、85、87 包含换路后的有效更新，可结合轨迹区分算法变化、布局变化和微核变化。换路动作本身不等于收益；L1/62、82 等换路未胜出，仍应保留为反例。

L1/81 起点到best的候选耗时仅下降约0.1%，参考从636.402ms增至870.046ms，因此倍率增加不能视为同等幅度的kernel提速；L1/75和87的参考也有明显变化。L1/83 的模型判断已指出绝对耗时与加速比排名不一致；L1/73 的早期中断运行与本次完成运行也不能拼成一条搜索链。表内起点与最终参考耗时均显式展示，分析时应先排除参考漂移；本次未启动新模型调用或性能复测。

## 核对范围

本报告只读现有协调端运行记录，重新计算全部阶段中位数及倍率，按 best_relative_source_sha256 回溯最终源码，并与已有本地17道Conv2D完成题summary逐阶段核对。35题范围完整，34×4个搜索轮次逐轮保留；失败/阻塞无有效计时处为 —。机器快照保留被排除的早期批次状态，未改写旧结果。
