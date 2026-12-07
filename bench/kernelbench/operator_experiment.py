"""Run opt-in, original-size operator experiments in a separate journal."""
from __future__ import annotations

from copy import copy
from difflib import unified_diff
import json
import math
from pathlib import Path
import time

from bench.harness import candidate_policy
from bench.kernelbench import kernelbench_cpu, kernelbench_workflow as workflow
from bench.workflow import experiment_agent as agent, role_context


def _tokens(source, language):
    grammar = role_context.tree_sitter_cpp if language == "cpp" else role_context.tree_sitter_c
    data = source.encode()
    parser = role_context.Parser(role_context.Language(grammar.language()))
    return tuple(data[node.start_byte:node.end_byte]
                 for node in role_context.walk(parser.parse(data).root_node)
                 if not node.child_count and node.type != "comment")


def _sources(base, state, additional):
    frozen = next((base / "start/candidate").glob("candidate.*"))
    paths = {state["start_source_sha256"]: frozen, **additional}
    sources = {}
    for digest, path in paths.items():
        path = Path(path)
        if path.suffix != frozen.suffix:
            raise ValueError("experiment parents must use the frozen source language")
        sources[digest] = path.read_bytes().decode()
    sources[state["best_source_sha256"]] = state["best_source_text"]
    if any(workflow.KernelBenchProviderSession._digest(text) != digest
           for digest, text in sources.items()):
        raise ValueError("experiment source SHA-256 differs from the frozen snapshot")
    return sources, {"c": "c", "cpp": "cpp"}[frozen.suffix[1:]]


def _experiment_source(session, task, hardware, case, variant, parent, language):
    payload = {
        "task": task, "hardware": hardware, "parent_source": parent,
        "language": language, "hypothesis": case.hypothesis, "mode": case.mode,
        "route": case.route.model_dump() if case.route else None,
        "changes": variant.changes, "candidate_constraints": candidate_policy.model_contract(),
    }
    request = workflow._request(
        "Coder",
        "Implement the specified experimental variation as one complete source file. "
        "Preserve the original task, typed ABI, language, tolerance and external tensor layout. "
        "For a controlled comparison, keep unrelated implementation details fixed. "
        "All packing and scratch costs belong inside the measured call. Respect candidate_constraints.",
        payload, workflow.CoderOutput,
    )
    output, _, _ = session.call("Coder", request, workflow.CoderOutput)
    if output.task != task["task"] or output.language != language:
        raise ValueError("experimental Coder output changed the task or language")
    if output.status == "blocked":
        raise ValueError(output.reason)
    if not output.source:
        raise ValueError("experimental Coder returned no source")
    return output.source


def _review_source(session, case, variant, parent, source, digest):
    diff = "\n".join(unified_diff(parent.splitlines(), source.splitlines(),
                                  fromfile="parent", tofile="candidate"))
    request = workflow._request(
        "ExperimentReview",
        "Inspect the actual diff. Return only planned edit strings directly supported by the "
        "diff in observed_changes. Report any other material changes in unexpected_changes. "
        "For an interaction experiment, supporting edits and isolated variants must retain "
        "their stated comparison. Preserve the variant name and source SHA-256.",
        {"variant": variant.name, "source_sha256": digest, "hypothesis": case.hypothesis,
         "changes": variant.changes, "diff": diff},
        agent.VariantImplementation,
    )
    review, _, _ = session.call("ExperimentReview", request, agent.VariantImplementation)
    observed = set(review.observed_changes)
    if review.variant != variant.name or review.source_sha256 != digest or observed != set(variant.changes):
        raise ValueError("candidate diff does not establish the specified changes")
    if case.mode == "controlled" and review.unexpected_changes:
        raise ValueError("controlled candidate also changes " + ", ".join(review.unexpected_changes))


def _compare(problem, args, task, hardware, case, parent, language, provider, directory,
             reserve_run, environment, case_number):
    variants = {}
    failures = {}
    correct = set()
    seen = {_tokens(parent, language)}
    for index, variant in enumerate(case.variants, 1):
        here = directory / f"variant_{index:02d}"
        here.mkdir(parents=True)
        stage = "coder"
        try:
            source = parent
            if variant.name != case.control:
                session = workflow.KernelBenchProviderSession(provider, here, 1, max_attempts=1)
                source = _experiment_source(session, task, hardware, case, variant, parent, language)
                (here / f"candidate.{language}").write_text(source, encoding="utf-8")
                stage = "implementation"
                tokens = _tokens(source, language)
                if tokens in seen:
                    raise ValueError("candidate duplicates an existing implementation")
                seen.add(tokens)
                _review_source(session, case, variant, parent, source,
                               workflow.KernelBenchProviderSession._digest(source))
            else:
                (here / f"candidate.{language}").write_text(source, encoding="utf-8")
            variants[variant.name] = source
        except (ValueError, OSError) as exc:
            failures[variant.name] = f"{stage}: {exc}"[:500]
            kernelbench_cpu.save(here / "failure.json", {"reason": failures[variant.name]})

    batches = []
    evaluator = getattr(args, "remote_evaluator", None)
    probe_args = copy(args)
    probe_args.timeout = min(args.timeout, 10.)
    probe_args.clean_outputs = True
    for batch in (1, 2):
        order = variants if batch == 1 else [name for name in reversed(variants) if name in correct]
        samples = []
        for sample, name in enumerate(order, 1):
            started = time.monotonic()
            evaluation_number = args.experiment_variants * (2 * (case_number - 1) + batch - 1) + sample
            try:
                result, artifact = workflow._evaluate_candidate(
                    problem, probe_args, directory.parent, evaluator, variants[name], language,
                    evaluation_number, reserve_run, environment[1], experiment=True,
                )
            except RuntimeError as exc:
                result = {"status": "failed", "failure": {
                    "stage": getattr(exc, "stage", "harness"), "reason": str(exc)[:2000]}}
                artifact = None
            expected = workflow.KernelBenchProviderSession._digest(variants[name])
            ns, _, _ = workflow._timing_values(result.get("timing"))
            valid = (result.get("status") == "passed"
                     and result.get("task") == task["task"]
                     and result.get("candidate", {}).get("source_sha256") == expected
                     and result.get("profile_id") == environment[-1]["profile_id"]
                     and result.get("cpus") == environment[-1]["cpus"]
                     and type(ns) in (int, float) and ns > 0 and math.isfinite(ns))
            kernelbench_cpu.save(directory / f"batch_{batch:02d}_sample_{sample:02d}.json",
                                 {"variant": name, "status": result.get("status"),
                                  "source_sha256": expected, "artifact": str(artifact) if artifact else None,
                                  "seconds": time.monotonic() - started, "result": result})
            if valid:
                correct.add(name)
                samples.append({"variant": name, "ns": ns})
            else:
                failure = workflow._failure_record(result) or {"stage": "harness", "reason": "invalid result identity or timing"}
                failures[name] = f"{failure['stage']}: {failure['reason']}"[:500]
        batches.append(samples)
        if case.control not in correct or len(correct) < 2:
            break
    checks = [{"variant": variant.name, "correct": variant.name in correct,
               "failure": failures.get(variant.name)}
              for variant in case.variants]
    return {"checks": checks, "batches": batches}


def run(problem, args, provider, reserve_run, environment, task, base, state):
    hardware = workflow.architector._hardware(environment, role="Experiment")
    marker = base / "loop" / f"experiment_round_{state['round'] + 1:02d}.json"
    identity = {"task": task, "round": state["round"] + 1,
                "parent": state["best_source_sha256"], "hardware": environment[-1],
                "cases": args.experiment_cases, "variants": args.experiment_variants}
    if marker.is_file():
        record = json.loads(marker.read_text())
        experiment = Path(record["directory"]).resolve()
        if record["identity"] != identity or not experiment.is_relative_to(args.experiment_dir.resolve()):
            raise ValueError("experiment checkpoint differs from this round")
        feedback = experiment / "feedback.json"
        if feedback.is_file():
            return agent.ExperimentFeedback.model_validate_json(feedback.read_text()), experiment
        if not (experiment / "failure.json").exists():
            kernelbench_cpu.save(experiment / "failure.json", {
                "stage": "interrupted", "reason": "Experiment interrupted before completing this round",
            })
        return None, experiment
    experiment = reserve_run(args.experiment_dir, task["task"]).resolve()
    kernelbench_cpu.save(marker, {"directory": str(experiment), "identity": identity})
    try:
        session = workflow.KernelBenchProviderSession(provider, experiment, 1, max_attempts=1)
        sources, language = _sources(base, state, getattr(args, "experiment_parents", {}))
        parent = state["best_source_sha256"]
        budget = agent.ExperimentBudget(cases=args.experiment_cases, variants=args.experiment_variants)
        evidence = {
            "history": workflow.optimization_history(state, "Experiment"),
            "diagnostics": workflow.diagnostic_feedback(state),
            "route": workflow.route_control(state),
            "available_parents": {
                digest: {"excerpt": source[:2200] if len(source) > 2200 else None}
                for digest, source in sources.items()
            },
            **getattr(args, "experiment_evidence", {}),
        }
        kernelbench_cpu.save(experiment / "context.json", {
            **identity, "parents": list(sources),
            "evaluation_seconds": args.evaluation_seconds, "timeout": min(args.timeout, 10.),
            "timing_samples": args.samples,
        })
        case_number = 0

        def evaluate(case, _workload):
            nonlocal case_number
            case_number += 1
            directory = experiment / f"case_{case_number:02d}"
            directory.mkdir()
            kernelbench_cpu.save(directory / "case.json", case.model_dump())
            return _compare(problem, args, task, hardware, case,
                            sources[case.parent_source_sha256 or parent], language, provider,
                            directory, reserve_run, environment, case_number)

        feedback = agent.run_experiment(
            lambda request: session.call("Experiment", request, agent.ExperimentProposal)[2],
            evaluate, task=task["task"], parent_source_sha256=parent,
            question=getattr(args, "experiment_question", "What would be most valuable to try next?"),
            workload=task, hardware=hardware, evidence=evidence, budget=budget,
            allowed_parent_sources=sources, allowed_modes=getattr(args, "experiment_modes", None),
            strict_contract=True,
        )
        kernelbench_cpu.save(experiment / "feedback.json", feedback.model_dump())
    except (ValueError, OSError, RuntimeError) as exc:
        kernelbench_cpu.save(experiment / "failure.json", {
            "stage": getattr(exc, "stage", "experiment"), "reason": str(exc)[:2000],
        })
        feedback = None
    return feedback, experiment
