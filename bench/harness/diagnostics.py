"""Small, reusable diagnostics for bounded process and tensor failures."""

from __future__ import annotations


STDERR_HEAD_CHARS = 1400
STDERR_TAIL_CHARS = 700
STDERR_MAX_CHARS = 2200
STDERR_MARKER = "\n...[stderr middle truncated]...\n"


def compact_error(text: str | None, *, head: int = STDERR_HEAD_CHARS,
                  tail: int = STDERR_TAIL_CHARS) -> str:
    """Keep the first cause and the final exception from a long process error."""
    text = text or ""
    if len(text) <= STDERR_MAX_CHARS:
        return text
    return text[:head] + STDERR_MARKER + text[-tail:]
