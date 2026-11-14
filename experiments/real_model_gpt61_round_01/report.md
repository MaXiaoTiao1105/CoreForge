# gpt-6.1-sol 真实单轮调用报告

日期：2026-11-14

## 服务连通性

`GET /v1/models` 返回 HTTP 200，模型目录包含 `gpt-6.1-sol`。调用使用 Responses API、reasoning `high` 和 actor header `local-image-extension`。

## 真实角色调用

| 角色 | response id | input | output | total | elapsed |
|---|---|---:|---:|---:|---:|
| Supervisor | `resp_0116a1a948ec8f22016af8157a119887d0806aecb813e6c8a6` | 2653 | 893 | 3546 | 31.678s |
| P1 | `resp_0f2618540ba3a9ce016af8173f094c87d0a76c64fc8ef2b790` | 3347 | 5431 | 8778 | 130.257s |
| Coder（独立请求验证） | `resp_08772c968d023fab016af816652e6087d0a29241b3cf800c7a` | 3466 | 1177 | 4643 | 44.337s |

服务端 usage 已返回；P2 也曾被单独调用并返回 7043 total tokens，但它不是 Supervisor 选择的 Planner，因此不计入本次精确单轮闭环。

## ARM 闭环结果

Supervisor 的合法响应选择：

```text
planner=P1
parent=best
action=switch
route_id=shape_specialized_algorithm_comparison
```

P1 的真实 `parameter_grid` 解码后为：

```text
CF_BLOCK_M: [16, 32]
CF_BLOCK_N: [64, 128]
CF_BLOCK_K: [64, 128]
CF_MR: [4, 8]
CF_NR: [8, 16]
CF_PACK_MODE: [1, 2]
```

组合数为 64，超过项目 `MAX_CONFIGURATIONS=16` 上限。ARM 闭环在 Planner 输出校验阶段拒绝，调用序列为 `Supervisor → P1`；没有调用 Coder，没有编译预检，没有参数扫描，没有 perf 采集，也没有接纳状态变更。

这次拒绝是预期的边界保护：模型生成的搜索空间必须先满足项目预算约束，不能让 Harness 自动截断或偷偷扩大预算。若继续验证，需要让模型在下一次 P1 请求中把网格压到 16 以内，或者单独设计受控的 Planner 修复规则；当前已确认的“一次 Coder 编译修复”只处理 Coder 源码编译失败，不能替代 Planner 卡片校验。

## 结论

新 key 和 `gpt-6.1-sol` 调用链路有效，Supervisor/P1 的真实请求、响应和 token usage 已成功获得。当前真实单轮没有进入 ARM 评测，原因是 P1 的 64 配置网格被项目约束正确拒绝；这不是 API 错误、Coder 编译错误或 perf 问题。
