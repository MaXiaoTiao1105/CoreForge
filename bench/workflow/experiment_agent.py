"""Design task-specific comparisons and report evidence for the next workflow decision."""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Annotated, Iterable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from bench.workflow import role_context


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Nanoseconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
SourceDigest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
OperatorExperimentMode = Literal["controlled", "exploration"]
WorkflowTrigger = Literal["always", "on_stall", "on_route_switch", "on_missing_evidence"]


class ExperimentBudget(BaseModel):
    """Limits set by the caller before asking the Agent to design comparisons."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    cases: int = Field(ge=1)
    variants: int = Field(ge=2)


class WorkloadOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: ShortText
    value: int


class ExperimentVariant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: ShortText
    changes: list[ShortText] = Field(default_factory=list)


class EvidenceBasis(BaseModel):
    """Public rationale that makes an experiment proposal auditable."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    observation: ShortText
    expected_observation: ShortText
    strongest_alternative: ShortText
    evidence_refs: list[ShortText] = Field(min_length=1)


class ExperimentRoute(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: ShortText
    reason: ShortText


class ExperimentCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    hypothesis: ShortText
    overrides: list[WorkloadOverride] = Field(default_factory=list)
    control: ShortText
    variants: list[ExperimentVariant] = Field(min_length=2)
    mode: OperatorExperimentMode = "controlled"
    parent_source_sha256: Optional[SourceDigest] = None
    route: Optional[ExperimentRoute] = None
    basis: Optional[EvidenceBasis] = None

    @model_validator(mode="after")
    def check_comparison(self):
        names = {variant.name for variant in self.variants}
        if len(names) != len(self.variants) or self.control not in names:
            raise ValueError("variant names must be unique and include the declared control")
        if len({tuple(variant.changes) for variant in self.variants}) != len(self.variants):
            raise ValueError("each variant must describe a different set or order of changes")
        if len({override.name for override in self.overrides}) != len(self.overrides):
            raise ValueError("workload overrides must have distinct names")
        if self.mode == "controlled" and self.route is not None:
            raise ValueError("controlled experiments cannot change algorithm route")
        if self.mode == "exploration" and self.route is None and not any(
                variant.changes for variant in self.variants):
            raise ValueError("exploration experiments must propose a route or a change")
        return self


class ExperimentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    level: Literal["operator"] = "operator"
    reason: ShortText
    cases: list[ExperimentCase]


class VariantCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: ShortText
    correct: bool
    failure: Optional[ShortText] = None


class TimingSample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: ShortText
    ns: Nanoseconds


class ExperimentMeasurements(BaseModel):
    """Correctness for every variant and up to two ordered batches of complete timings."""

    model_config = ConfigDict(extra="forbid", strict=True)
    checks: list[VariantCheck]
    batches: list[list[TimingSample]] = Field(max_length=2)


class CaseFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case: ExperimentCase
    outcome: Literal["invalid", "inconclusive", "winner"]
    reason: ShortText
    checks: list[VariantCheck]
    batches: list[list[TimingSample]]
    winner: Optional[ShortText] = None


class ExperimentFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    level: Literal["operator"] = "operator"
    task: ShortText
    parent_source_sha256: SourceDigest
    question: ShortText
    reason: ShortText
    cases: list[CaseFeedback] = Field(default_factory=list)


class WorkflowStage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    stage_id: ShortText
    role: ShortText
    after: list[ShortText] = Field(default_factory=list)
    handoff: list[ShortText] = Field(default_factory=list)


class WorkflowVariant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: ShortText
    stages: list[WorkflowStage] = Field(min_length=1)
    trigger: WorkflowTrigger
    changes: list[ShortText] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_stage_graph(self):
        names = [stage.stage_id for stage in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("workflow stage ids must be unique")
        known = set(names)
        dependencies = {}
        for stage in self.stages:
            if stage.stage_id in stage.after:
                raise ValueError("workflow stage cannot depend on itself")
            if not set(stage.after) <= known:
                raise ValueError("workflow stage dependency is unknown")
            dependencies[stage.stage_id] = set(stage.after)
        while dependencies:
            ready = {name for name, after in dependencies.items() if not after}
            if not ready:
                raise ValueError("workflow stages contain a dependency cycle")
            for name in ready:
                dependencies.pop(name)
            for after in dependencies.values():
                after.difference_update(ready)
        return self


class WorkflowExperimentProposal(BaseModel):
    """A workflow-level comparison over roles, order and handoff rules."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    level: Literal["workflow"] = "workflow"
    reason: ShortText
    question: ShortText
    control: ShortText
    variants: list[WorkflowVariant] = Field(min_length=2)
    basis: EvidenceBasis

    @model_validator(mode="after")
    def check_variants(self):
        names = [variant.name for variant in self.variants]
        if len(names) != len(set(names)) or self.control not in set(names):
            raise ValueError("workflow variant names must be unique and include the control")
        if len({tuple(variant.changes) for variant in self.variants}) != len(self.variants):
            raise ValueError("each workflow variant must describe a different change")
        return self


class VariantImplementation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    variant: ShortText
    source_sha256: SourceDigest
    observed_changes: list[ShortText] = Field(default_factory=list)
    unexpected_changes: list[ShortText] = Field(default_factory=list)


def _source_set(current_parent_source_sha256, allowed_parent_sources=None):
    allowed = {current_parent_source_sha256}
    if allowed_parent_sources:
        allowed.update(allowed_parent_sources.keys()
                       if isinstance(allowed_parent_sources, dict)
                       else allowed_parent_sources)
    return allowed


def validate_operator_proposal(proposal: ExperimentProposal, *, current_parent_source_sha256,
                               evidence=None, allowed_parent_sources: Optional[Iterable[str]] = None,
                               allowed_modes: Optional[Iterable[OperatorExperimentMode]] = None,
                               strict_evidence=False):
    """Validate lineage and public rationale before an evaluator spends budget."""
    allowed = _source_set(current_parent_source_sha256, allowed_parent_sources)
    modes = set(allowed_modes or ("controlled", "exploration"))
    evidence_keys = set(evidence) if isinstance(evidence, dict) else set()
    if strict_evidence and not evidence_keys:
        raise ValueError("experiment evidence must be a nonempty object")
    for case in proposal.cases:
        if case.mode not in modes:
            raise ValueError(f"experiment mode is unavailable: {case.mode}")
        parent = case.parent_source_sha256 or current_parent_source_sha256
        if parent not in allowed:
            raise ValueError("experiment parent source is stale or unavailable")
        if strict_evidence:
            control = next(variant for variant in case.variants if variant.name == case.control)
            if control.changes:
                raise ValueError("the declared control must use the selected parent unchanged")
            if case.basis is None:
                raise ValueError("experiment case must provide an evidence basis")
            missing = set(case.basis.evidence_refs) - evidence_keys
            if missing:
                raise ValueError(f"experiment evidence references are missing: {sorted(missing)}")
    return proposal


def validate_variant_implementations(case: ExperimentCase, checks):
    """Check that every declared edit is present in the candidate evidence."""
    parsed = [check if isinstance(check, VariantImplementation)
              else VariantImplementation.model_validate(check) for check in checks]
    names = {variant.name for variant in case.variants}
    observed_names = [check.variant for check in parsed]
    if set(observed_names) != names or len(observed_names) != len(set(observed_names)):
        raise ValueError("implementation evidence must contain one record for every variant")
    if len({check.source_sha256 for check in parsed}) != len(parsed):
        raise ValueError("experiment variants must have distinct source snapshots")
    expected = {variant.name: set(variant.changes) for variant in case.variants}
    missing = {
        check.variant: sorted(expected[check.variant] - set(check.observed_changes))
        for check in parsed if expected[check.variant] - set(check.observed_changes)
    }
    return {"valid": not missing, "missing_changes": missing}


def validate_workflow_proposal(proposal: WorkflowExperimentProposal, *, evidence=None):
    """Validate evidence references for a workflow-level comparison."""
    evidence_keys = set(evidence) if isinstance(evidence, dict) else set()
    if not evidence_keys:
        raise ValueError("workflow experiment evidence must be a nonempty object")
    missing = set(proposal.basis.evidence_refs) - evidence_keys
    if missing:
        raise ValueError(f"workflow experiment evidence references are missing: {sorted(missing)}")
    return proposal


def design_request(*, task, parent_source_sha256, question, workload, hardware, evidence,
                   budget: ExperimentBudget, adjustable_dimensions=None,
                   allowed_parent_sources=None, allowed_modes=None):
    return {
        "role": "Experiment",
        "system": (
            "Choose experiments that could change the next optimization decision. Propose original "
            "hypotheses, including a different algorithm, internal layout or combination with a "
            "historical implementation. Choose controlled comparisons to isolate a change or "
            "interaction, or exploration to test a new direction. Use workload, hardware and "
            "previous evidence to decide "
            "how many cases are needed and which changes to try together. Cases may use the "
            "original workload (empty overrides) or vary the permitted dimensions within their "
            "inclusive bounds. Keep the external tensor layout, ABI, operator semantics and dtype fixed. Within a "
            "case, all variants run on the same inputs and are compared with the declared control. "
            "A variant's changes are the ordered list of edits to apply together. The control "
            "has an empty changes list and uses the selected parent unchanged. Reuse the same edit descriptions across variants when "
            "testing their interaction. Include individual variants or subsets when needed to "
            "distinguish which changes help. Allow single edits and combinations of any length, "
            "including combinations of three or more. Charge every variant in every case "
            "against the budget. Describe the implementations for Coder without emitting source "
            "code. Every case must state an observation, expected observation, strongest alternative "
            "and exact top-level evidence keys. Cite relevant evidence as context when proposing an "
            "untried idea and label the expected result as a hypothesis. Use only the supplied "
            "parent sources and modes. Avoid repeating a prior attempt on the same source unless "
            "the new result would resolve a specific uncertainty. "
            "Return an empty cases list with a reason if a meaningful test cannot fit."
        ),
        "input": {
            "task": task,
            "parent_source_sha256": parent_source_sha256,
            "question": question,
            "workload": workload,
            "hardware": hardware,
            "evidence": evidence,
            "adjustable_dimensions": adjustable_dimensions or {},
            "allowed_parent_sources": sorted(_source_set(parent_source_sha256, allowed_parent_sources)),
            "allowed_modes": list(allowed_modes or ("controlled", "exploration")),
            "budget": budget.model_dump(),
        },
        "output_schema": ExperimentProposal.model_json_schema(),
    }


def design_workflow_request(*, task, question, current_workflow, hardware, evidence,
                            budget: ExperimentBudget):
    return {
        "role": "Experiment",
        "system": (
            "Design a workflow-level comparison for this CoreForge task. Compare roles, stage "
            "order, handoff contents or experiment triggers. Keep the task, hardware, evaluator "
            "and total budget fixed. Roles may be newly named and are not limited to a fixed list. "
            "Every workflow variant must be executable as a directed acyclic stage graph. State "
            "the observation, expected observation, strongest alternative and exact evidence "
            "references. Return at least a control and one changed workflow."
        ),
        "input": {
            "task": task,
            "question": question,
            "current_workflow": current_workflow,
            "hardware": hardware,
            "evidence": evidence,
            "budget": budget.model_dump(),
        },
        "output_schema": WorkflowExperimentProposal.model_json_schema(),
    }


def _case_feedback(case, measurements):
    names = {variant.name for variant in case.variants}
    checks = {check.variant: check.correct for check in measurements.checks}
    if set(checks) != names or len(checks) != len(measurements.checks):
        raise ValueError("Harness must report one correctness result for every variant")
    valid = {name for name, correct in checks.items() if correct}
    orders = [[sample.variant for sample in batch] for batch in measurements.batches]
    if any(len(order) != len(set(order)) or not set(order) <= valid for order in orders):
        raise ValueError("Harness timing includes duplicated, unknown or incorrect variants")
    result = dict(case=case, checks=measurements.checks, batches=measurements.batches)
    if case.control not in valid or len(valid) < 2:
        return CaseFeedback(**result, outcome="invalid",
                            reason="The control and at least one other variant must pass correctness")
    if len(orders) != 2 or set(orders[0]) != valid or orders[0] != orders[1][::-1]:
        return CaseFeedback(**result, outcome="inconclusive",
                            reason="Two complete timing batches in opposite orders are required")
    times = [{sample.variant: sample.ns for sample in batch} for batch in measurements.batches]
    winner = min(times[0], key=times[0].__getitem__)
    if all(batch[winner] <= 0.95 * ns for batch in times for name, ns in batch.items() if name != winner):
        return CaseFeedback(**result, outcome="winner", winner=winner,
                            reason="This variant took at least 5% less time than every other correct variant in both batches")
    return CaseFeedback(**result, outcome="inconclusive",
                        reason="The two batches did not confirm one winner by the 5% margin")


def run_experiment(provider, evaluate, *, task, parent_source_sha256, question, workload,
                   hardware, evidence, budget: ExperimentBudget, adjustable_dimensions=None,
                   allowed_parent_sources=None, allowed_modes=None, strict_contract=False):
    """Design comparisons once and call the trusted evaluator with each case and its workload.

    Adjustable dimensions are evaluator-declared names and inclusive integer bounds for that
    task. The evaluator resolves the resulting workload with the task's existing contract and
    resources, implements each variant via Coder, and obtains measurements from the Harness.
    """
    context = dict(task=task, parent_source_sha256=parent_source_sha256, question=question)
    feedback = ExperimentFeedback(**context, reason="No comparisons were proposed")
    allowed = adjustable_dimensions or {}
    if any(type(workload.get(name)) is not int or type(low) is not int or type(high) is not int or high < low
           for name, (low, high) in allowed.items()):
        raise ValueError("adjustable dimensions must be existing integer workload fields with ordered integer bounds")
    request = design_request(**context, workload=workload, hardware=hardware, evidence=evidence,
                             budget=budget, adjustable_dimensions=allowed,
                             allowed_parent_sources=allowed_parent_sources,
                             allowed_modes=allowed_modes)
    response = provider(request)
    if isinstance(response, role_context.ProviderResult):
        response = response.output
    proposal = ExperimentProposal.model_validate(json.loads(response) if isinstance(response, str) else response)
    validate_operator_proposal(
        proposal,
        current_parent_source_sha256=parent_source_sha256,
        evidence=evidence,
        allowed_parent_sources=allowed_parent_sources,
        allowed_modes=allowed_modes,
        strict_evidence=strict_contract,
    )
    if len(proposal.cases) > budget.cases or sum(len(case.variants) for case in proposal.cases) > budget.variants:
        raise ValueError("experiment proposal exceeds the case or variant budget")

    # Validate the whole proposal before consuming evaluation budget.
    workloads = []
    proposed_edits = set()
    for case in proposal.cases:
        resolved = deepcopy(workload)
        for override in case.overrides:
            bounds = allowed.get(override.name)
            if bounds is None or not bounds[0] <= override.value <= bounds[1]:
                raise ValueError(f"unsupported workload override: {override.name}")
            resolved[override.name] = override.value
        workloads.append(resolved)
        if strict_contract:
            parent = case.parent_source_sha256 or parent_source_sha256
            for variant in case.variants:
                if variant.name == case.control:
                    continue
                signature = (parent, json.dumps(resolved, sort_keys=True),
                             tuple(change.casefold() for change in variant.changes))
                if signature in proposed_edits:
                    raise ValueError("proposal repeats an edit on the same parent and workload")
                proposed_edits.add(signature)
    feedback.reason = proposal.reason
    for case, resolved in zip(proposal.cases, workloads):
        measurements = ExperimentMeasurements.model_validate(evaluate(case, resolved))
        feedback.cases.append(_case_feedback(case, measurements))
    return feedback
