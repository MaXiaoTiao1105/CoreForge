#!/usr/bin/env python3
"""Compact, role-scoped ACLE facts for generated ARM kernels."""
from __future__ import annotations


SVE_FP32 = {
    "status": "known_signatures",
    "header": "#include <arm_sve.h>",
    "compile_guard": "#if defined(__ARM_FEATURE_SVE)",
    "facts": [
        "svfloat32_t is an SVE vector type; use only when the target compiler enables SVE.",
        "svcntw() returns the active vector length in 32-bit lanes; do not hard-code a width.",
        "svwhilelt_b32(index, limit) produces a tail predicate for 32-bit lanes.",
        "svld1_f32(pg, ptr) and svst1_f32(pg, ptr, value) require a predicate and pointer.",
        "svmla_f32_x(svbool_t pg, svfloat32_t acc, svfloat32_t x, svfloat32_t y) returns svfloat32_t. The unsuffixed svmla_f32 is not a valid form on the target GCC.",
        "Keep predicate, vector, and scalar arguments in their declared ACLE types; compile a tiny intrinsic probe before relying on a form.",
    ],
    "examples": [
        "svfloat32_t acc = svdup_f32(0.0f);",
        "svbool_t pg = svwhilelt_b32((uint64_t)j, (uint64_t)end);",
        "acc = svmla_f32_x(pg, acc, svdup_f32(a), bv);",
    ],
    "source": "GCC/ACLE signature slice; validate against the target compiler and do not infer unsupported forms from names.",
}


def role_view(role: str) -> dict:
    if role in {"P3", "Coder"}:
        return {"sve_fp32": SVE_FP32}
    return {}
