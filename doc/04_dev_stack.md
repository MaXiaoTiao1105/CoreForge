# 开发栈选型：用开源，不造轮子

> 原则：LLM 编排、结构化输出、可观测性、任务格式——全用开源；
> 确定性 harness 脚本——没有现成替代，自己写但保持极简。
> 代码规矩：正确 > 简洁好懂 > 通用。每个脚本单文件、无抽象层、带类型注解。

---

## 一、该用开源的部分

| 层 | 推荐 | 为什么 / 替代项 |
|---|---|---|
| **LLM 编排** | **LangGraph** | 它的状态图就是你的 workflow：节点 = supervisor/planner/coder/harness，
条件边 = supervisor 的路由，State 对象 = Ledger，自带 checkpoint（250 题断点续跑、失败重放）。
替代：CrewAI（角色制，更简单但路由控制弱）、AutoGen（对话式，适合辩论型，
你这个流程是结构化循环，不合适）、或者干脆裸写 200 行状态机 |
| **结构化输出** | **Pydantic**（+ 原生 JSON mode 或 instructor） | 策略卡 = Pydantic 模型，校验免费：字段缺失/类型错直接拒收，
等于把"策略卡契约"从 prompt 约定升级成了代码强制 |
| **多模型接入** | **LiteLLM** | coder/planner/supervisor 想混用不同模型（如 planner 用强模型、coder 用快模型），
换 provider 不改代码 |
| **可观测 / token 对账** | **Langfuse**（可自托管） | 每个节点自动记录输入输出与 token——"单轮 >10k 报警"
这条规矩不用自己写监控，直接在面板上看 |
| **任务格式** | **只借 KernelBench 的任务文件格式**（纯数据约定） | Model 类 + get_inputs() + get_init_inputs()，改编为 CPU 版（张量 device='cpu'）。
白嫖范围**仅限格式与 fast_p 指标定义**；**不借它的计时代码**——
计时协议由 bench.py 按 03 文档 D 节自定（钉核/线程对齐/ABI统一/A-B交替测量），
避免其基线与候选计时条件不一致的已知问题 |
| **计时的底层** | `torch.utils.benchmark` | warmup/多次/中位数/钟控归一化都是现成的 |
| **扫参** | optuna | 你参考的文章 3 自己就说"搜索算法不重要，能搜就行" |
| **骨架提取** | tree-sitter（C grammar） | 比正则稳；保留正则做兜底 |
| **执行隔离** | subprocess + ulimit/timeout；有 docker 更好 | coder 产出的代码在受限子进程里编译运行 |
| **任务级并行** | multiprocessing 池 | 250 题天然并行，别上 Ray（过重） |

**明确的反建议**：不要用 agent 框架自带的"tools/tool-calling"抽象去包装
harness 脚本。bench/skeleton/accept 这些是**图节点（普通函数）**，
不是模型的 tool——让模型自由调用评测工具反而破坏"harness 掌控评测"的规矩。

## 二、必须自己写的部分（核心资产，框架不覆盖）

| 脚本 | 行数预估 | 说明 |
|---|---|---|
| `bench.py` | ~150 | 编译+正确性协议+计时协议。可大量借力 torch.utils.benchmark |
| `perf_parse.py` | ~80 | perf stat → 归一化指标表 |
| `skeleton.py` | ~120 | tree-sitter 提取循环骨架 |
| `accept.py` | ~80 | 2σ 接受、观察期、候选池 |
| `ledger.py` | ~100 | 追加/压缩/查询 |
| `sweep.py` | ~100 | 网格展开 → 循环调 bench |
| `taskgen.py` | ~150 | 250 题 → 标准任务卡 + roofline 预计算 |

合计 ~800 行确定性代码——**这就是你框架的全部自研量**，其余都是组装。

## 三、LangGraph 映射示意（约 40 行骨架）

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class WF(TypedDict):
    task: dict; hw: dict; code: str; metrics: dict
    ledger: list; pool: list; route: str; done: bool

g = StateGraph(WF)
g.add_node("supervisor", supervisor_node)   # LLM: 诊断+路由, 输出 Pydantic RouteCard
g.add_node("planner", planner_node)         # LLM: 按 route 选 P1-P4, 输出策略卡
g.add_node("coder", coder_node)             # LLM: 策略卡 -> 参数化模板
g.add_node("harness", harness_node)         # 纯函数: sweep -> bench -> accept -> ledger

g.set_entry_point("supervisor")
g.add_conditional_edges("supervisor",
    lambda s: "harness" if s["done"] else "planner")   # 终局 or 继续
g.add_edge("planner", "coder")
g.add_edge("coder", "harness")
g.add_conditional_edges("harness",
    lambda s: "supervisor")                             # 评测完回 supervisor
app = g.compile(checkpointer=...)                        # 断点续跑/重放
```

supervisor_node 里的路由字段决定下一轮叫哪个 planner（planner_node 内部分发到
P1-P4 的 prompt），整个"调度"就是一条条件边——不需要任何自研调度器。

## 四、代码规矩（保证正确前提下，简洁好懂）

1. **单文件脚本**：每个 harness 脚本一个文件、一个 `main`、可独立运行测试，
   不建抽象基类、不上插件机制。
2. **数据结构即契约**：策略卡、指标表、任务卡全部是 Pydantic 模型，
   字段含义写在模型 docstring 里，不另写文档。
3. **类型注解全量** + `mypy` 过一遍；评测数字路径上禁止 try-except 吞异常
   （宁可崩，不可静默错）。
4. **禁止嵌套超过 2 层的抽象**：框架管编排，脚本管计算，互不渗透。
5. 每个脚本头部 10 行注释：输入什么、输出什么、给谁用。
