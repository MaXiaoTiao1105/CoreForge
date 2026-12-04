"""Design one controlled operator experiment and report evidence for the next decision."""
from __future__ import annotations

import json
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from bench.workflow import role_context


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Nanoseconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
SourceDigest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class DepthwiseWorkload(BaseModel):
    """A small FP32 NCHW 3x3 depthwise convolution, stride 1, no padding or bias."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    batch: int = Field(ge=1, le=4)
    channels: int
    height: int = Field(ge=32, le=128)
    width: int = Field(ge=32, le=128)

    @field_validator("channels")
    @classmethod
    def supported_channel_count(cls, value):
        if value not in (8, 16, 32, 64):
            raise ValueError("channels must be 8, 16, 32, or 64")
        return value


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    workload: DepthwiseWorkload
    control: ShortText
    treatment: ShortText
    if_treatment_faster: ShortText
    if_control_faster: ShortText

    @model_validator(mode="after")
    def distinct_versions(self):
        if self.control == self.treatment:
            raise ValueError("control and treatment must describe different implementations")
        return self


class ExperimentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    plan: Optional[ExperimentPlan]
    reason: ShortText


class TimingPair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    first: Literal["control", "treatment"]
    control_ns: Nanoseconds
    treatment_ns: Nanoseconds


class ExperimentMeasurements(BaseModel):
    """Harness results for the same workload, resources and timing boundary."""

    model_config = ConfigDict(extra="forbid", strict=True)
    control_correct: bool
    treatment_correct: bool
    pairs: list[TimingPair] = Field(max_length=2)


class ExperimentFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: ShortText
    parent_source_sha256: SourceDigest
    question: ShortText
    outcome: Literal["declined", "invalid", "inconclusive", "treatment_faster", "control_faster"]
    plan: Optional[ExperimentPlan] = None
    pairs: list[TimingPair] = Field(default_factory=list)
    reason: ShortText
    next_step: Optional[ShortText] = None


def design_request(*, task, parent_source_sha256, question, hardware, evidence):
    return {
        "role": "Experiment",
        "system": (
            "Design one short controlled experiment for Supervisor's question. Choose one fixed "
            "FP32 NCHW 3x3 depthwise convolution workload with stride 1, no padding or bias, "
            "and one thread. Batch is 1-4, channels 8/16/32/64, and height and width 32-128. "
            "Compare two handwritten implementations under identical conditions. Describe the "
            "control and one treatment clearly for Coder, and give conditional next steps for "
            "each winner. Use the supplied evidence to choose the comparison. Return plan=null "
            "if this workload cannot answer the question. Output descriptions only. Harness "
            "checks correctness and measures complete invocations on the test workload."
        ),
        "input": {
            "task": task,
            "parent_source_sha256": parent_source_sha256,
            "question": question,
            "hardware": hardware,
            "evidence": evidence,
        },
        "output_schema": ExperimentProposal.model_json_schema(),
    }


def run_experiment(provider, evaluate, *, task, parent_source_sha256, question, hardware, evidence):
    """Call the proposer once. The evaluator implements both versions and runs the Harness.

    The evaluator returns ExperimentMeasurements after checking both versions against the
    reference. Each pair is one timed batch, with the order reversed in the second batch.
    Provider and evaluator execution errors propagate to the caller for reporting.
    """
    context = dict(task=task, parent_source_sha256=parent_source_sha256, question=question)
    feedback = ExperimentFeedback(**context, outcome="declined", reason="No experiment proposed")
    response = provider(design_request(**context, hardware=hardware, evidence=evidence))
    if isinstance(response, role_context.ProviderResult):
        response = response.output
    proposal = ExperimentProposal.model_validate(json.loads(response) if isinstance(response, str) else response)
    plan = proposal.plan
    if plan is None:
        feedback.reason = proposal.reason
        return feedback

    measurements = ExperimentMeasurements.model_validate(evaluate(plan))
    feedback.plan = plan
    if not (measurements.control_correct and measurements.treatment_correct):
        feedback.outcome = "invalid"
        feedback.reason = "Both versions must pass correctness before timing can guide a decision"
        return feedback

    pairs = measurements.pairs
    feedback.pairs = pairs
    feedback.outcome = "inconclusive"
    if {pair.first for pair in pairs} != {"control", "treatment"}:
        feedback.reason = "Two paired batches in opposite orders are required"
    elif all(pair.treatment_ns <= 0.95 * pair.control_ns for pair in pairs):
        feedback.outcome = "treatment_faster"
        feedback.reason = "The treatment took at least 5% less time in both test batches"
        feedback.next_step = plan.if_treatment_faster
    elif all(pair.control_ns <= 0.95 * pair.treatment_ns for pair in pairs):
        feedback.outcome = "control_faster"
        feedback.reason = "The control took at least 5% less time in both test batches"
        feedback.next_step = plan.if_control_faster
    else:
        feedback.reason = "Neither version took at least 5% less time in both test batches"
    return feedback
