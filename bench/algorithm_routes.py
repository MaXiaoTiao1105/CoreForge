"""Algorithm choices and feasibility checks; Harness owns the selected route."""
from copy import deepcopy
from typing import Optional, Literal
from pydantic import BaseModel, ConfigDict, Field


class DecisionBasis(BaseModel):
    """Public, testable rationale; evidence references point into this request only."""
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["evidence", "exploration"]
    evidence_refs: list[str]
    observation: str
    hypothesis: str
    expected_observation: str
    alternative: str
    selection_reason: str
    previous_assessment: str
    unknowns: list[str]


def contract(task):
    operator = getattr(task, "OPERATOR", "gemm")
    if getattr(task, "LAYOUT", "row_major") != "row_major":
        raise ValueError("algorithm routes require row-major layout")
    if getattr(task, "OPEN_ALGORITHM_ROUTES", False):
        structure = {"operator": operator, "layout": "row_major", "route_policy": "open",
                     "requirements": "Describe the computation and applicability; preserve ABI, semantics and tolerance."}
        routes = []
    elif operator == "softmax":
        if getattr(task, "REDUCTION_DIM", 1) != 1:
            raise ValueError("Softmax routes require dim=1")
        structure = {"operator": operator, "layout": "row_major", "dim": 1,
                     "reduction_axis": "cols", "preferred_access": "contiguous_cols"}
        routes = [
            {"route_id": "softmax_rows", "family": "standard_softmax", "available": True,
             "conditions": "FP32 row-major dim=1; stable max-subtracted normalization",
             "access": "contiguous_cols"},
            {"route_id": "softmax_cross_rows", "family": "standard_softmax", "available": True,
             "conditions": "Requires explicit workload-specific reason for strided cross-row access",
             "access": "cross_rows"},
            {"route_id": "softmax_online", "family": "online_softmax", "available": False,
             "conditions": "Deferred; no online kernel in this stage", "access": "contiguous_cols"}]
    elif operator == "conv2d":
        structure = {"operator": operator, "layout": "NCHW/OIHW",
                     "reduction_axis": "Cin_per_group, Kh, Kw", "preferred_access": "contiguous_width"}
        routes = [
            {"route_id": "conv2d_direct", "family": "direct_conv2d", "available": True,
             "conditions": "Direct cross-correlation with the fixed group, stride, padding and dilation",
             "access": "spatial_window"},
            {"route_id": "conv2d_im2col", "family": "lowered_conv2d", "available": True,
             "conditions": "Lower patches per group; use hand-written matrix products; measure all workspace and packing",
             "access": "lowered_patches"}]
    elif operator == "attention":
        structure = {"operator": operator, "layout": "BHLD",
                     "reduction_axis": "D for scores; Lkv for softmax and weighted V",
                     "preferred_access": "contiguous_head_dimension"}
        routes = [
            {"route_id": "sdpa_standard", "family": "standard_sdpa", "available": True,
             "conditions": "Separate score, stable softmax and weighted V stages; respect head mapping and masks",
             "access": "scores_then_weighted_values"},
            {"route_id": "sdpa_online", "family": "online_sdpa", "available": True,
             "conditions": "Maintain running max and normalizer over visible keys; include scratch allocation",
             "access": "streaming_key_value"}]
    elif operator == "gemm":
        structure = {"operator": operator, "layout": "row_major", "transpose": False,
                     "reduction_axis": "K", "preferred_access": "contiguous_N"}
        routes = [
            {"route_id": "direct", "family": "classical_gemm", "available": True,
             "conditions": "FP32 non-transposed GEMM; dot products; strided B accesses",
             "access": "dot_product"},
            {"route_id": "blocked_ikj", "family": "classical_gemm", "available": True,
             "conditions": "FP32 non-transposed GEMM; stream B/C along contiguous N",
             "access": "contiguous_N"},
            {"route_id": "packed_gemm", "family": "packed_gemm", "available": True,
             "conditions": "Include packing/workspace allocation in timing; no external prepacking",
             "access": "packed_panels"}]
    else:
        raise ValueError(f"algorithm routes unavailable for {operator}")
    structure.update(dtype="float32", workloads=deepcopy(task.VARIANTS), tolerance=deepcopy(task.TOLERANCE))
    return {"structure": structure, "candidates": routes}


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    basis: Optional[DecisionBasis] = None
    task: str = Field(min_length=1)
    family: str = Field(min_length=1)
    route_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    applicability: str = Field(min_length=1)
    cross_row_reason: Optional[str] = None


def validate(task, selection):
    data = selection.model_dump() if isinstance(selection, Selection) else Selection.model_validate(selection).model_dump()
    if data["task"] != getattr(task, "TASK_NAME", "GEMM_01"):
        raise ValueError("route task identity mismatch")
    view = contract(task)
    if getattr(task, "OPEN_ALGORITHM_ROUTES", False):
        for key in ("family", "route_id", "reason", "applicability"):
            if not data[key].strip():
                raise ValueError(f"empty algorithm {key}")
        return deepcopy({**data, "access": "model_described", "conditions": data["applicability"]})
    route = next((r for r in view["candidates"] if r["route_id"] == data["route_id"]), None)
    if route is None or not route["available"] or data["family"] != route["family"]:
        raise ValueError("unknown, unavailable or mismatched algorithm route")
    if route["access"] == "cross_rows" and not (data.get("cross_row_reason") or "").strip():
        raise ValueError("cross-row Softmax route requires an explicit reason")
    if not data["reason"].strip() or not data["applicability"].strip():
        raise ValueError("route reason and applicability must be nonempty")
    return deepcopy({**data, "access": route["access"], "conditions": route["conditions"]})
