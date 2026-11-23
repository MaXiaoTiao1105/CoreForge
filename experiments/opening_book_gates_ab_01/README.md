# Opening Book 修复后的一组五题 A/B

目的：在实际门禁已完整传入 Architector 的代码上，重新生成 L1/10、40、50、82、97 的五组 control/Opening Book 起点，观察有限修复与完整 ARM 接纳效果。

代码基线：8a54918；报告分支 codex/opening-book-gates-ab。完整源码与 Git 历史、source_manifest.json、冻结 task/ABI/profile/catalog 身份的 protocol.json 分别同步到实际 global_out 和 ARM 的同名 experiments/local/opening_book_gates_ab_01，原 checkout 不覆盖。

运行命令：global_out 的 bundled Python 执行 `run_experiment.py`，API 配置只由 stdin 提供；ARM 由 RemoteHarness 逐候选调用统一 worker。控制器包含单次调用、单次修复及整个实验最多 20 次调用断言，不进行 Supervisor 搜索轮或 SCRS。原始请求、响应、候选源码与失败保存在 global_out 的 runs/ 与 cells/；完整 native 日志保存在 ARM 隔离 source/runs/。

付费前使用 `preflight97.py` 完成原尺寸 reference 准备、native sample 与 eager 数组比较。参考端预检不调用 API。`mock_controller.py` 在 fake SDK/ARM 下验证十个 cell、每个最多两次调用、编译失败一次修复，以及参考端受阻的零调用路径。每个诊断命令有界；完整候选评测使用 protocol.json 中的显式总预算。

首批旧协议两臂配置为 CPU 0 单线程、64 GiB 进程地址空间上限、原尺寸、5 original 正确性种子 + robustness + timing seed、9 组交错 candidate/reference 计时、可降级 PMU。用户确认后，正式接纳改为 6 个 original（5 个正确性种子 + timing seed），robustness 只作为显式诊断；L1/97 的新协议重评使用 3 组计时。L1/97 基于实测每次参考 32.3 秒、一次含预热 sample 196.7 秒，采用每 attempt 7200 秒总上限/600 秒子步骤上限；新协议重评使用 4800 秒总上限。其余四题旧协议为 1200 秒/180 秒。没有基于参考耗时额外拒绝 slow-valid-start。

判据：报告首次及一次修复后有效起点数、失败阶段、完整 provider 成本、公开算法理由与源码/反馈的一致性；只有完整接纳的候选报告同轮 paired speedup，同时并列候选绝对耗时。单组结果不能当作稳定的 Opening Book 收益，也不能自动加入 Opening Book 实测证据。

补充复测（原结果保留）：L1/82 原始两臂出现候选绝对耗时与 paired speedup 排序冲突，因此串行执行 `retime82_v2.py`，不调用模型。使用同一 original seed42 case、已接纳的两份不可变 library、CPU0/64GiB 与相同 native sample/compare；3 组均由 reference_before 和 reference_after 夹住两份候选，并逐轮交替候选顺序。报告共用参考的耗时比及候选绝对耗时，检查每次 sample 输出；总上限 900 秒、子步骤 180 秒。补充结果单列，不能覆盖原始两臂的正式起点记录。
