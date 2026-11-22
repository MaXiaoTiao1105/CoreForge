# Opening Book 与搜索控制离线契约

状态：`codex/opening-book` 已实现离线契约和 Architector mock 接入；未启动付费 API、ARM 正式运行或完整 L1 搜索。

## 证据边界

`bench/opening_book.json` 的每个条目都必须同时记录 workload 条件、硬件目标、结构经验、适用/避用条件、entry cost、paired speedup、绝对候选耗时、PMU 摘要、复测次数、观测日期和 confidence。`evidence.kind` 区分：

- `real_arm`：来自目标 ARM Harness 的真实计时或真实运行汇总；只有 `paired_speedup` 才能支持更快判断，PMU 仍是诊断。
- `synthetic_landscape`：来自 `outputs/search_study_report.md`、`combined_study_report.md` 等合成搜索实验，只能支持控制器行为设计，不能写成 ARM 性能证据。
- `engineering_prior`：手工工程经验或未单独复测的路线假设，默认低权重。

当前条目中缺少逐条配对测量的地方显式使用 `null` 和 `repetitions: 0`，不会把汇总报告伪装成单条真实成绩。

## 接入边界

开启 `--opening-book` 后，`kernelbench_architector.request()` 根据冻结 task contract 推断一个 family，注入一个 `advisory_route_prior`。该字段包含 workload 特征、当前硬件摘要、全部同 family 路线及其 advisory weight。weight 按证据类型、硬件 target 匹配、复测次数、证据新鲜度和 confidence 降权；它不改变 Harness 的正确性、计时或接纳结论。

目录只在 Architector 冷启动使用。Supervisor 的 `optimization_history`、paired timing ranking、两轮无提升换路和 best 保护保持原逻辑；P3 仍独立开放选路，不读取目录作为白名单。Architector 可以返回目录外路线，且原有开放 `Route` schema 会照常接受。高 entry cost 只提供 `grace_rounds` 线索，实际失败/换路仍由现有 workflow 和 Harness 记录。

## 离线验收

```bash
.venv/bin/python -m unittest tests.test_opening_book tests.test_kernelbench_architector tests.test_kernelbench_workflow
```

覆盖内容包括：目录字段和唯一 ID、GEMM 结构经验、保守 family 映射、stale/硬件不匹配/synthetic 证据降权、PMU 与 timing 边界、Architector-only 注入、目录外路线和既有 workflow 回归。真实 A/B、目录回填和完整 L1 运行另行确认，不属于本功能的离线实现。
