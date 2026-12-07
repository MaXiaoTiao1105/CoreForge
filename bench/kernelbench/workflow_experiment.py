"""Compare CoreForge role arrangements from the same admitted start."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from time import monotonic

from bench.kernelbench import kernelbench_cpu, kernelbench_tasks as tasks, kernelbench_workflow as workflow
from bench.workflow import experiment_agent as agent, role_context


@dataclass(frozen=True)
class WorkflowConfig:
    run_operator_experiment: bool
    compare_planners: bool
    trigger: agent.WorkflowTrigger = "always"

    def should_experiment(self, state):
        if not self.run_operator_experiment:
            return False
        if self.trigger == "on_stall":
            return state.get("no_improvement_streak", 0) > 0
        if self.trigger == "on_route_switch":
            return state.get("must_switch_route", False)
        if self.trigger == "on_missing_evidence":
            return not state.get("diagnostics", {}).get("recent")
        return True


def variant(name, config, changes=()):
    """Describe the executable round; all arrangements share the P3 switch path."""
    stages = []
    if config.run_operator_experiment:
        stages.append(agent.WorkflowStage(stage_id="experiment", role="Experiment"))
    stages.append(agent.WorkflowStage(
        stage_id="choose", role="Supervisor",
        after=["experiment"] if config.run_operator_experiment else [],
        handoff=["experiment_feedback"] if config.run_operator_experiment else [],
    ))
    planner_inputs = ["bound_route"]
    if config.run_operator_experiment:
        planner_inputs.append("experiment_feedback")
    if config.compare_planners:
        stages.extend(agent.WorkflowStage(stage_id=role, role=role, after=["choose"],
                                         handoff=planner_inputs)
                      for role in ("P1", "P2"))
        stages.append(agent.WorkflowStage(stage_id="select", role="Supervisor", after=["P1", "P2"],
                                          handoff=["plans"]))
    else:
        stages.append(agent.WorkflowStage(stage_id="select", role="Planner", after=["choose"],
                                          handoff=planner_inputs))
    stages.extend([
        agent.WorkflowStage(stage_id="code", role="Coder", after=["select"], handoff=["selected_plan"]),
        agent.WorkflowStage(stage_id="evaluate", role="Harness", after=["code"], handoff=["source"]),
    ])
    return agent.WorkflowVariant(name=name, stages=stages, trigger=config.trigger, changes=list(changes))


PROFILES = {
    "v1": WorkflowConfig(False, False),
    "experiment-first": WorkflowConfig(True, False),
    "two-planners": WorkflowConfig(False, True),
}


def _resolve_variant(proposal):
    roles = {stage.role for stage in proposal.stages}
    config = WorkflowConfig("Experiment" in roles, "P1" in roles or "P2" in roles, proposal.trigger)
    canonical = variant(proposal.name, config)
    if {stage.stage_id: stage for stage in proposal.stages} != {
            stage.stage_id: stage for stage in canonical.stages}:
        raise ValueError(f"workflow {proposal.name!r} requires unsupported stages or handoffs")
    if not config.run_operator_experiment and config.trigger != "always":
        raise ValueError("only an operator experiment stage uses a trigger")
    return config


def freeze_start(problem, args, source_path, algorithm, reserve_run):
    """Admit an existing candidate on the original task before comparing workflows."""
    source_path = Path(source_path).resolve()
    if source_path.suffix not in {".c", ".cpp"}:
        raise ValueError("a frozen start requires a .c or .cpp source")
    algorithm = workflow.architector.Route.model_validate(algorithm)
    evaluator = getattr(args, "remote_evaluator", None)
    if evaluator is None:
        environment = workflow.architector.environment(problem, args.hw_profile, args.cores)
        base = kernelbench_cpu.execute(args, environment[1], reserve_run,
                                       candidate_override=source_path, allow_slow_candidate=True)
    else:
        evaluator.preflight(problem, args)
        base = evaluator.start(problem, args, reserve_run, source_path.read_bytes().decode(),
                               source_path.suffix[1:])
    kernelbench_cpu.save(base / "start/construction.json", {
        "role": "existing_source", "problem": problem, "task": tasks.contract(problem)["task"],
        "algorithm": algorithm.model_dump(), "source_sha256": tasks.digest(source_path),
        "search_rounds_consumed": 0,
    })
    return base


def compare(problem, args, provider, reserve_run, frozen_start, proposal, *, directory,
            evidence, budget, max_calls):
    """Run workflow variants under one call cap per variant and retain their evidence."""
    agent.validate_workflow_proposal(proposal, evidence=evidence)
    if type(max_calls) is not int or max_calls < 1 or args.round_budget < 1:
        raise ValueError("comparison requires a positive call cap and round budget")
    if len(proposal.variants) > budget.variants:
        raise ValueError("workflow comparison exceeds the variant budget")
    configurations = [_resolve_variant(item) for item in proposal.variants]
    if len(configurations) != len(set(configurations)):
        raise ValueError("workflow variants must differ in executable behavior")
    if any(config.run_operator_experiment for config in configurations):
        agent.ExperimentBudget(cases=args.experiment_cases, variants=args.experiment_variants)

    directory = Path(directory).resolve()
    local_root = next((parent for parent in directory.parents
                       if parent.name == "local" and parent.parent.name == "experiments"), None)
    if local_root is None:
        raise ValueError("save comparisons under experiments/local/<name>")
    environment = (workflow.architector.remote_environment if args.remote_harness
                   else workflow.architector.environment)(problem, args.hw_profile, args.cores)
    contract = tasks.contract(problem)
    frozen_start = Path(frozen_start).resolve()
    state = workflow.initial_state(problem, args, frozen_start, environment, contract)
    evaluator = getattr(args, "remote_evaluator", None)
    if evaluator is not None:
        evaluator.preflight(problem, args)
        remote_directory = (evaluator.remote_root / "experiments/local"
                            / directory.relative_to(local_root))

    directory.mkdir(parents=True)
    kernelbench_cpu.save(directory / "comparison.json", {
        "task": contract, "start_source_sha256": state["start_source_sha256"],
        "start_candidate_ns": state["best_absolute_candidate_ns"],
        "start_pytorch_speedup": state["best_relative_speedup"],
        "start_timing_mode": workflow.start_result(frozen_start)["timing"].get("native_mode", "sample"),
        "hardware": environment[-1], "round_budget": args.round_budget, "max_calls_per_variant": max_calls,
        "evaluation": {name: getattr(args, name) for name in (
            "samples", "timeout", "evaluation_seconds", "memory_limit_mib", "target_seconds",
            "slowdown_allowance", "execution_floor_seconds", "process_overhead_seconds")},
        "timing_mode": "probe" if getattr(args, "experiment_probe", False) else "sample",
        "model": getattr(provider, "model", None),
        "reasoning_effort": getattr(provider, "reasoning_effort", None),
        "proposal": proposal.model_dump(), "evidence": evidence,
    })
    results = []
    for index, (item, config) in enumerate(zip(proposal.variants, configurations), 1):
        base = directory / f"workflow_{index:02d}"
        for part in ("start/candidate", "loop", "admission"):
            (base / part).mkdir(parents=True)
        for rel in ("start/construction.json", "start/frozen.json", "admission/state.json"):
            original = frozen_start / rel
            if original.exists():
                copyfile(original, base / rel)
        kernelbench_cpu.save(base / "start/results.json", workflow.start_result(frozen_start))
        source = workflow.start_source(frozen_start)
        copyfile(source, base / "start/candidate" / source.name)

        local = copy(args)
        local.workflow_config = config
        local.experiment_dir = directory / f"operator_{index:02d}"
        if evaluator is not None:
            local.remote_evaluator = copy(evaluator)
            local.remote_evaluator.runs_root = remote_directory / "workflow_runs"
            local.experiment_remote_dir = remote_directory / f"operator_{index:02d}"
        current = workflow.initial_state(problem, local, base, environment, contract)
        attempted = 0
        tokens = 0
        unknown_usage = 0

        def call(request):
            nonlocal attempted, tokens, unknown_usage
            if attempted >= max_calls:
                error = role_context.ProviderCallError("workflow model-call budget exhausted")
                error.retryable = False
                raise error
            attempted += 1
            try:
                response = provider(request)
                usage = response.metadata.get("usage") if isinstance(response, role_context.ProviderResult) else None
            except Exception:
                unknown_usage += 1
                raise
            if usage and usage.get("total_tokens") is not None:
                tokens += usage["total_tokens"]
            else:
                unknown_usage += 1
            return response

        result = {"variant": item.name, "status": "completed", "directory": str(base)}
        started = monotonic()
        try:
            workflow._run_loop(problem, local, call, reserve_run, environment, contract, base, current, base / "loop")
        except (RuntimeError, ValueError, OSError) as error:
            result.update(status="failed", reason=str(error)[:2000])
        result.update(rounds=current["round"], elapsed_seconds=round(monotonic() - started, 3),
                      model_calls=attempted, known_tokens=tokens,
                      unknown_usage_calls=unknown_usage, best_candidate_ns=current["best_absolute_candidate_ns"],
                      best_pytorch_speedup=current["best_relative_speedup"],
                      best_source_sha256=current["best_absolute_source_sha256"])
        results.append(result)
        kernelbench_cpu.save(directory / "results.json", results)
    return results
