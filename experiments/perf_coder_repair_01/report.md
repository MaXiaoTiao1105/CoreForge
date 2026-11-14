# Perf 与 Coder 修复闭环实验报告

日期：2026-11-14

## 代码与测试结果

- `bench/acle_knowledge.py` 提供按角色注入的精简 SVE/ACLE 签名切片，P3/Coder 可见，其他角色不加载完整工具链文档。
- Coder 首次候选先做一个配置的编译预检；失败时最多调用一次 `Coder.repair_01`，请求带 `stage`、命令、截断 stderr、源码 SHA-256 和 `repair_attempt`。修复失败或 blocked 时退卡，不启动扫描。
- `bench/perf_harness.py` 解析 `perf stat -x,` 的 cycles、instructions、cache-misses、branches、branch-misses 和 task-clock。权限不足或计数器不可用只写 `unknown`。
- ARM 目标机 `perf stat` 冒烟实测返回 `status=ok`；`branches` 在该环境为 `<not supported>`，被记录为 `null`，其他可用事件正常解析。
- 目标机最终回归：84 项通过；其中新增 perf 与 Coder 修复路径测试通过。针对性测试耗时约 1.6 秒。

## 编译反馈定位

对上一轮真实模型生成的 SVE 候选执行新预检，耗时约 0.04 秒，稳定复现：

```text
stage=compile
svmla_f32: incompatible types when assigning to type 'svfloat32_t' from type 'int'
```

错误发生在编译器接受模型源码之前，参数网格尚未展开扫描；因此此前“64 个配置全部失败”不是 sweep 物化或接纳逻辑造成的。ACLE 切片现在明确要求保持 `svfloat32_t` 类型、谓词和向量参数，并建议对目标编译器做小型 intrinsic probe；一次修复反馈用于处理模型仍可能犯的局部签名错误。

## 真实 API 结果

本次从开发机用用户提供的 endpoint、`gpt5.6-sol`、`high` 发起真实 Responses 请求前的短连通性检查返回：

```text
HTTP 401 INVALID_API_KEY
```

ARM 目标机的本地代理也不可用（`127.0.0.1:17897 connection refused`），所以本次没有取得新的真实模型响应、response id 或服务端 token usage，不能把该失败归因于 Coder 或修复代码。代码已保留真实 provider 失败时的 `provider_failed` 记录路径；收到有效凭据后可直接复用本实验目录重新执行。

上一轮已保存的真实模型 transcript 仅用于验证当前修复/预检边界，不能冒充本次 API 成功调用。完整 ARM 扫描若使用 16 配置会超过十秒定位约束，因此本实验没有把被中断的长扫描当作成功结果。

## 结论

代码侧的错误反馈、ACLE 上下文和 perf 传递链路已完成并通过回归；本次真实 API 端到端验收被服务端 `INVALID_API_KEY` 阻断，待更新有效凭据后再执行真实模型驱动的完整一轮。
