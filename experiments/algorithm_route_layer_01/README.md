# 算法路线层验收与两题尝试

目的：验证 P3 与 P1/P2 隔离、Softmax 可行性和路线状态；在一道 GEMM 和一道 Softmax 上检验选路及性能证据。
输入：现有固定任务、候选源码、ARM 画像；不改动既有 runs 验收产物。
判据：相关回归通过，任务编号错误/不适用路线被拒绝，父版本由 Harness 绑定。性能结论以 ARM 同资源实测为准，不把 mock 选择当作真实模型发现或全局最优证明。

每条诊断命令必须单独 `timeout 10s`，日志放 `artifacts/`；超时记录为阻断，不自动延长。

```bash
timeout 10s python3 -m unittest discover -s tests -p test_algorithm_routes.py
timeout 10s python3 -m unittest discover -s tests -p test_role_context.py
timeout 10s python3 -m unittest discover -s tests -p test_single_candidate.py
```

其余回归按 test_*.py 模块分别执行相同命令。最终结果见 report.md。


候选对比按任务逐步执行：

```bash
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 setup
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 driver
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 compile --side selected
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 compile --side alternative
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 correct --side selected --index 0
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 sample --side selected --index 0
timeout 10s python3 experiments/algorithm_route_layer_01/probe.py GEMM_02 summary
```

correct 对三方 selected/alternative/pytorch 分别执行 index 0–4；sample 对三方分别执行 index 0–8，偶数顺序 selected/alternative/pytorch，奇数逆序。每条命令独立 timeout 10s；SOFTMAX_01 同样处理，不能只跑上述一条样本就汇总。实验读取 ARM 上既有 admission，只读父版本及历史测量，不修改它们。

真实模型：model_probe.py 接受 catalog 或任务编号参数，从 stdin 的一行 JSON 读取 api_key、base_url、actor、model 和可选 proxy。使用本次用户授权的服务；配置不落盘、不回显。示例调用形态：timeout 10s python3 experiments/algorithm_route_layer_01/model_probe.py GEMM_02。模型实测与默认 high 不同，显式使用 low 以满足短命令限制。无需为复现候选对比再调用模型。
