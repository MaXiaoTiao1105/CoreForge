# 实际门禁约束传递：离线验证

目的：修复生成/修复角色只看到泛化的 handwritten policy、无法预知 `strcmp` 等实际符号限制的问题。基线 `60133d5`，分支 `codex/candidate-policy-context`。本实验新增 API 调用为 0。

输入：`experiments/opening_book_l1_ab_10/candidates/` 中 L1/10、40、50、82、97 的 repeat 2、control/Opening Book 共十份原始候选；另加 `start_repair_validation_01` 的两份真实 L1/50 repair 响应。源码逐字回放，SHA 见 results.json。

原始输入、请求、编译日志、完整源码快照、逐文件 SHA 清单和完整历史 bundle 保存在三个环境各自的 `experiments/local/candidate_policy_context_01/`。Mac 为当前开发 worktree；global_out 为 `/home/cnndev/coreforge-coordinator`；ARM 为 `/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge`。使用隔离 `source/`，不覆盖原远端 checkout。

预期判据：所有来源于生成/修复角色的 `candidate_constraints` 都与实际门禁共享规则；五题两臂的初始及 repair 请求保留这些约束；原门禁的接受/拒绝行为保持一致。旧失败源码仍失败符合预期，不能算成新 prompt 的成功率。

验证命令（模型与评测均用 mock）：

```sh
python3 -m unittest tests.test_candidate_policy_context tests.test_kernelbench_architector tests.test_start_remote_failure tests.test_kernelbench_workflow tests.test_opening_book tests.test_kernelbench_cpu tests.test_architector.ArchitectorTests
PYTHONPATH=tests python3 -m unittest tests.test_role_context.RoleContextTests.test_r1_role_prompts_schemas_and_code_isolation tests.test_role_context.RoleContextTests.test_coder_gets_one_compile_feedback_repair
```

ARM 另运行 `python3 -m unittest tests.test_handwritten_candidate`，涵盖真实 GCC、nm、外部库拒绝与原有 naive 候选验收回归。该模块只模拟计时，不在本次重新测量性能。

零 API 诊断入口位于上述原始目录的 `check.py`：global_out 使用 bundled Python 执行 `timeout 10s .../python3 check.py requests`；ARM 对每个输入独立执行 `timeout 10s python3 check.py compile L1_010_r2_control`，依次替换 key。每份候选编译子步骤上限 8 秒；不执行候选、不加载 provider。
