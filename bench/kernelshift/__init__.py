"""Small CoreForge bridge to the official KernelShift local evaluator."""

from .adapter import (
    KernelShiftAdapter,
    KernelShiftConfig,
    KernelShiftError,
    create_trace_snapshot,
)

__all__ = [
    "KernelShiftAdapter",
    "KernelShiftConfig",
    "KernelShiftError",
    "create_trace_snapshot",
]
