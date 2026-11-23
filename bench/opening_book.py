"""Small, validated advisory catalog for Architector cold starts.

The catalog is deliberately a prior, rather than a route registry.  Every
entry carries its evidence class and measurement fields so synthetic search
results cannot look like ARM measurements.  This module does not select a
route for Harness, P3, or Supervisor; it only prepares bounded context for the
Architector request.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any


CATALOG_PATH = Path(__file__).with_name("opening_book.json")
EVIDENCE_FACTORS = {"real_arm": 1.0, "engineering_prior": 0.55,
                    "synthetic_landscape": 0.35}
REQUIRED_ENTRY_FIELDS = {
    "entry_id", "family", "route_id", "workload", "hardware", "structure",
    "applicability", "entry_cost", "evidence",
}
REQUIRED_EVIDENCE_FIELDS = {
    "kind", "source", "paired_speedup", "absolute_candidate_ns",
    "pmu_summary", "repetitions", "observed_at", "max_age_days", "confidence",
}

# A route summary is useful for choosing a starting point, but it is not enough
# to make a structurally complex first candidate safe.  These obligations turn
# the failure-prone parts of a route into explicit model-facing checks.  They
# are advisory constraints for generation and repair; Harness correctness and
# timing remain authoritative.
ROUTE_VERIFICATION_OBLIGATIONS = {
    "blocked_ikj": [
        "For every output tile, verify A/B/C base offsets and row/column strides before vectorizing.",
        "Handle M/N tails with predicates or scalar cleanup and state the accumulation precision.",
    ],
    "packed_panel": [
        "Define packed A/B panel shapes and source-to-packed index maps; verify the current tile's base offset includes its M/N origin.",
        "Account for packing allocation and copy cost, and test both full tiles and M/N edge tiles.",
        "Keep accumulator initialization and output stores tied to the same C tile; do not reuse a register tile across unrelated panels.",
    ],
    "split_k_partial": [
        "Define partial-C ownership and the K chunk bounds; verify each partial uses the correct A/B offsets.",
        "Specify the reduction order and accumulator precision before the final C store.",
    ],
    "norm_fused_two_pass": [
        "Use the tolerance to choose statistics precision; verify sum/sumsq reduction and variance cancellation before converting to output dtype.",
        "Keep normalized-group boundaries and affine parameter offsets identical in both passes.",
    ],
    "norm_single_pass_fused": [
        "Verify the cached block covers the same normalized group as the statistics and affine pass.",
        "State the statistics precision and variance stabilization used for the task tolerance.",
    ],
    "norm_transposed_layout": [
        "Map every transpose/reorder index back to the original tensor and verify the final output layout and affine offsets.",
        "Include reorder workspace and edge handling in the correctness plan.",
    ],
    "sdpa_online": [
        "When a new block maximum is found, rescale both the running output accumulator and running normalization sum by the old/new factors.",
        "Normalize only after all KV blocks; verify first, middle, last, and partial blocks with the stated tolerance.",
        "Keep score, value, block, head, and sequence offsets explicit; do not infer contiguity from the route summary alone.",
    ],
}


def verification_obligations(entry: dict[str, Any]) -> list[str]:
    """Return deterministic route checks for model generation and repair."""
    route_id = entry.get("route_id")
    obligations = ROUTE_VERIFICATION_OBLIGATIONS.get(route_id)
    if obligations is not None:
        return list(obligations)
    family = entry.get("family")
    if family == "gemm":
        return [
            "Verify every matrix view's base offset, stride, tile origin, and tail before emitting vector code.",
            "State accumulator precision and the cost/shape of any packing or partial-C workspace.",
        ]
    if family in {"sdpa_attention", "softmax"}:
        return [
            "Verify stable max/sum bookkeeping, block or row tails, and final normalization against the task tolerance.",
        ]
    if family == "normalization":
        return [
            "Verify reduction-group boundaries, affine offsets, and numerical precision against the task tolerance.",
        ]
    return [
        "State the index/stride and boundary invariants that make the proposed route preserve the exact task contract.",
    ]


class OpeningBookError(ValueError):
    """Raised when the offline catalog violates its small schema."""


def _number(value, *, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OpeningBookError(f"{name} must be a number or null")
    return float(value)


def validate_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 2:
        raise OpeningBookError("opening book schema_version must be 2")
    families = catalog.get("families")
    if (not catalog.get("catalog_id") or not isinstance(catalog.get("entries"), list)
            or not isinstance(families, list) or len(families) != len(set(families))):
        raise OpeningBookError("catalog_id, unique families, and entries are required")
    ids = set()
    for entry in catalog["entries"]:
        missing = REQUIRED_ENTRY_FIELDS - set(entry)
        if missing:
            raise OpeningBookError(f"entry {entry.get('entry_id', '?')} missing {sorted(missing)}")
        if entry["family"] not in families:
            raise OpeningBookError(f"entry {entry['entry_id']} uses undeclared family {entry['family']}")
        if entry["entry_id"] in ids or entry["route_id"] in ids:
            raise OpeningBookError(f"duplicate entry or route id: {entry['entry_id']}")
        ids.update((entry["entry_id"], entry["route_id"]))
        evidence = entry["evidence"]
        missing = REQUIRED_EVIDENCE_FIELDS - set(evidence)
        if missing:
            raise OpeningBookError(f"entry {entry['entry_id']} missing evidence {sorted(missing)}")
        if evidence["kind"] not in EVIDENCE_FACTORS:
            raise OpeningBookError(f"unknown evidence kind: {evidence['kind']}")
        if not 0 <= float(evidence["confidence"]) <= 1:
            raise OpeningBookError(f"invalid confidence for {entry['entry_id']}")
        if int(evidence["repetitions"]) < 0 or int(evidence["max_age_days"]) <= 0:
            raise OpeningBookError(f"invalid evidence counts for {entry['entry_id']}")
        _number(evidence["paired_speedup"], name="paired_speedup")
        _number(evidence["absolute_candidate_ns"], name="absolute_candidate_ns")
        if int(entry["entry_cost"].get("grace_rounds", 0)) < 0:
            raise OpeningBookError(f"negative grace_rounds for {entry['entry_id']}")
    return catalog


def load(path: Path | str = CATALOG_PATH) -> dict[str, Any]:
    return validate_catalog(json.loads(Path(path).read_text()))


def _text(contract: dict[str, Any]) -> str:
    semantics = contract.get("semantics", {})
    return " ".join(str(semantics.get(key, "")) for key in
                     ("forward_body", "get_inputs_body", "model_init_body")).lower()


def family_for(contract: dict[str, Any]) -> str | None:
    """Infer a catalog family from the frozen semantic contract, conservatively."""
    module_types = {str(row.get("type", "")).lower() for row in contract.get("modules", [])}
    if any("conv" in kind for kind in module_types):
        return "conv2d"
    if module_types & {"maxpool1d", "maxpool2d", "maxpool3d", "avgpool1d", "avgpool2d", "avgpool3d"}:
        return "pooling"
    if module_types & {"batchnorm1d", "batchnorm2d", "batchnorm3d", "instancenorm1d", "instancenorm2d",
                       "instancenorm3d", "groupnorm", "layernorm"}:
        return "normalization"
    if any(kind.endswith("loss") for kind in module_types):
        return "loss"
    text = _text(contract)
    if any(token in text for token in ("cross_entropy", "smooth_l1", "kl_div", "tripletmargin",
                                       "triplet_margin", "hinge", "predictions - targets",
                                       "clamp(1 - predictions")):
        return "loss"
    if any(token in text for token in ("cumsum", "cumprod")):
        return "scan"
    if "scaled_dot_product_attention" in text or "flashattention" in text:
        return "sdpa_attention"
    if "matmul" in text or "mm(" in text or "bmm(" in text or "einsum(" in text:
        return "gemm"
    if "softmax" in text:
        return "softmax"
    if any(token in text for token in ("torch.norm", "rms =", "mean(x ** 2", "mean(torch.abs",
                                       "norm =", "fro")):
        return "normalization"
    if any(token in text for token in ("sum(", "mean(", "torch.max", "torch.min", "argmax", "argmin")):
        return "reduction"
    if any(token in text for token in ("relu", "sigmoid", "tanh", "gelu", "selu", "softplus", "elu",
                                       "hardtanh", "hardsigmoid", "silu", "leaky_relu", "torch.abs",
                                       "torch.pow", " * s", "x *", "unsqueeze")):
        return "elementwise_activation"
    return None


def _hardware_summary(hardware: dict[str, Any] | None) -> dict[str, Any]:
    hardware = hardware if isinstance(hardware, dict) else {}
    return {key: hardware.get(key) for key in ("target", "profile_id", "isa", "runtime", "memory")
            if hardware.get(key) is not None}


def _freshness(evidence: dict[str, Any], today: date) -> float:
    try:
        age = max(0, (today - date.fromisoformat(evidence["observed_at"])).days)
    except (TypeError, ValueError):
        return 0.25
    return max(0.0, min(1.0, 1.0 - age / int(evidence["max_age_days"])))


def _weight(entry: dict[str, Any], hardware: dict[str, Any] | None, today: date) -> tuple[float, dict[str, Any]]:
    evidence = entry["evidence"]
    target = (hardware or {}).get("target")
    expected = entry["hardware"].get("target")
    target_factor = 1.0 if not expected or expected == target else 0.35
    repetitions = int(evidence["repetitions"])
    repetition_factor = min(1.0, repetitions / 4.0) if repetitions else 0.35
    age_factor = _freshness(evidence, today)
    kind_factor = EVIDENCE_FACTORS[evidence["kind"]]
    confidence = float(evidence["confidence"])
    weight = round(max(0.0, min(1.0, kind_factor * target_factor * repetition_factor *
                                max(0.15, age_factor) * confidence)), 4)
    return weight, {"target": target_factor, "evidence_kind": kind_factor,
                    "repetitions": repetition_factor, "freshness": round(age_factor, 4),
                    "confidence": confidence}


def prior_for(contract: dict[str, Any], hardware: dict[str, Any] | None = None,
              *, today: date | None = None, path: Path | str = CATALOG_PATH) -> dict[str, Any] | None:
    catalog = load(path)
    family = family_for(contract)
    if family is None:
        return None
    today = today or date.today()
    routes = []
    for entry in catalog["entries"]:
        if entry["family"] != family:
            continue
        weight, factors = _weight(entry, hardware, today)
        route = {key: entry[key] for key in
                 ("entry_id", "route_id", "workload", "hardware", "structure", "applicability", "entry_cost", "evidence")}
        route["verification_obligations"] = verification_obligations(entry)
        route["advisory_weight"] = weight
        route["weight_factors"] = factors
        route["exploration_hint"] = "probe_or_reopen" if weight < 0.45 else "eligible_for_cold_start"
        routes.append(route)
    if not routes:
        return None
    routes.sort(key=lambda row: (-row["advisory_weight"], row["route_id"]))
    return {
        "catalog_id": catalog["catalog_id"],
        "family": family,
        "advisory_only": True,
        "policy": catalog["policy"],
        "workload_features": {
            "task": contract.get("task"), "problem": contract.get("problem"),
            "inputs": [{"name": x.get("name"), "shape": x.get("shape"), "dtype": x.get("dtype")}
                       for x in contract.get("inputs", [])],
            "modules": contract.get("modules", []),
        },
        "target_hardware": _hardware_summary(hardware),
        "routes": routes,
        "search_control": {
            "use": "advisory ranking for Architector start only",
            "do_not": ["treat routes as a whitelist", "force top-2 probing", "replace P3 route selection",
                       "claim speed from PMU alone"],
            "grace": "A new route may receive entry_cost.grace_rounds before being down-weighted by search control.",
            "directory_free_route": "Architector may return any route outside this catalog with a reason.",
        },
    }
