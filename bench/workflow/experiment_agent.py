"""Design task-specific comparisons and report evidence for the next workflow decision."""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from bench.workflow import role_context


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Nanoseconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
SourceDigest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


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


class ExperimentCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    hypothesis: ShortText
    overrides: list[WorkloadOverride] = Field(default_factory=list)
    control: ShortText
    variants: list[ExperimentVariant] = Field(min_length=2)

    @model_validator(mode="after")
    def check_comparison(self):
        names = {variant.name for variant in self.variants}
        if len(names) != len(self.variants) or self.control not in names:
            raise ValueError("variant names must be unique and include the declared control")
        if len({tuple(variant.changes) for variant in self.variants}) != len(self.variants):
            raise ValueError("each variant must describe a different set or order of changes")
        if len({override.name for override in self.overrides}) != len(self.overrides):
            raise ValueError("workload overrides must have distinct names")
        return self


class ExperimentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    reason: ShortText
    cases: list[ExperimentCase]


class VariantCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    variant: ShortText
    correct: bool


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
    task: ShortText
    parent_source_sha256: SourceDigest
    question: ShortText
    reason: ShortText
    cases: list[CaseFeedback] = Field(default_factory=list)


def design_request(*, task, parent_source_sha256, question, workload, hardware, evidence,
                   budget: ExperimentBudget, adjustable_dimensions=None):
    return {
        "role": "Experiment",
        "system": (
            "Design the smallest set of controlled comparisons that can answer Supervisor's "
            "question about this task. Use its workload, hardware and previous evidence to choose "
            "how many cases are needed and which changes to try together. Cases may use the "
            "original workload (empty overrides) or vary the permitted dimensions within their "
            "inclusive bounds. Keep the operator semantics, layout and dtype fixed. Within a "
            "case, all variants run on the same inputs and are compared with the declared control. "
            "A variant's changes are the ordered list of edits to apply together. An empty list "
            "uses the parent's strategy on this workload. Reuse the same edit descriptions across variants when "
            "testing their interaction. Include individual variants or subsets when needed to "
            "distinguish which changes help. Allow single edits and combinations of any length, "
            "including combinations of three or more. Charge every variant in every case "
            "against the budget. Describe the implementations for Coder without emitting source "
            "code. Return an empty cases list with a reason if a meaningful test cannot fit."
        ),
        "input": {
            "task": task,
            "parent_source_sha256": parent_source_sha256,
            "question": question,
            "workload": workload,
            "hardware": hardware,
            "evidence": evidence,
            "adjustable_dimensions": adjustable_dimensions or {},
            "budget": budget.model_dump(),
        },
        "output_schema": ExperimentProposal.model_json_schema(),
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
                   hardware, evidence, budget: ExperimentBudget, adjustable_dimensions=None):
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
                             budget=budget, adjustable_dimensions=allowed)
    response = provider(request)
    if isinstance(response, role_context.ProviderResult):
        response = response.output
    proposal = ExperimentProposal.model_validate(json.loads(response) if isinstance(response, str) else response)
    if len(proposal.cases) > budget.cases or sum(len(case.variants) for case in proposal.cases) > budget.variants:
        raise ValueError("experiment proposal exceeds the case or variant budget")

    # Validate the whole proposal before consuming evaluation budget.
    workloads = []
    for case in proposal.cases:
        resolved = deepcopy(workload)
        for override in case.overrides:
            bounds = allowed.get(override.name)
            if bounds is None or not bounds[0] <= override.value <= bounds[1]:
                raise ValueError(f"unsupported workload override: {override.name}")
            resolved[override.name] = override.value
        workloads.append(resolved)
    feedback.reason = proposal.reason
    for case, resolved in zip(proposal.cases, workloads):
        measurements = ExperimentMeasurements.model_validate(evaluate(case, resolved))
        feedback.cases.append(_case_feedback(case, measurements))
    return feedback
