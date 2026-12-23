"""Safe, position-aware static inspection of candidate shared objects.

The audit is diagnostic evidence. It never decides correctness or admission and
returns ``unknown`` when objdump or loop localization is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Iterable


_FUNCTION_RE = re.compile(r"^\s*([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
_ADDRESS_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*?)\s*$")
_RAW_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{2,16}$")
_BRANCH_TARGET_RE = re.compile(r"^#?(?:0x)?([0-9a-f]+)(?=\s|$)", re.I)
_CALL_SYMBOL_RE = re.compile(r"<([^>]+)>")
_VECTOR_ADDRESS_RE = re.compile(r"\[[^\]]*\bz\d+\b[^\]]*\]", re.I)
_STACK_RE = re.compile(r"^\s*(sp|x\d+)\b", re.I)
_DEST_RE = re.compile(r"^\s*(x\d+|sp|x29)\s*,\s*(x\d+|sp|x29)\b", re.I)
# GNU objdump abbreviates consecutive NEON lists as v0.16b-v3.16b.
_REGISTER_RE = re.compile(r"\b([zpqvd])(\d+)\b(?:\.[a-z0-9]+-v(\d+)\b)?", re.I)
_VECTOR_MEMORY = {"str", "ldr", "stur", "ldur", "stp", "ldp", "st1", "ld1"}
_FMA = {"fmla", "fmls", "fmadd", "fmla.s"}
_NON_MATH_RUNTIME_CALLS = {
    "memcpy", "memmove", "memset", "malloc", "calloc", "realloc", "free",
    "posix_memalign", "aligned_alloc", "__memcpy_chk", "__memset_chk",
    "__memmove_chk", "_Znwm", "_Znam", "_ZdlPv", "_ZdaPv",
}
_NEON_BODY = {"ldr", "ldur", "ldp", "ld1", "mov", "dup", "ins", "orr"}
_ABI_REGISTERS = {"z": range(8, 16), "p": range(4, 16), "v": range(8, 16)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Instruction:
    address: int
    mnemonic: str
    operands: str


@dataclass(frozen=True)
class Function:
    name: str
    start: int
    instructions: tuple[Instruction, ...]


def parse_disassembly(text: str) -> tuple[Function, ...]:
    """Parse GNU/LLVM objdump text without depending on host architecture."""
    functions: list[Function] = []
    current_name: str | None = None
    current_start = 0
    current: list[Instruction] = []

    def flush() -> None:
        nonlocal current_name, current_start, current
        if current_name is not None and current:
            functions.append(Function(current_name, current_start, tuple(current)))
        current_name = None
        current = []

    for line in text.splitlines():
        function = _FUNCTION_RE.match(line)
        if function:
            flush()
            current_start = int(function.group(1), 16)
            current_name = function.group(2)
            continue
        instruction = _ADDRESS_RE.match(line)
        if instruction and current_name is not None:
            rest = instruction.group(2)
            tokens = rest.split(None, 2)
            if not tokens:
                continue
            # Raw bytes, when present, occur as consecutive even-length hex
            # tokens before the mnemonic. Mnemonics such as `add` are odd
            # length here and are therefore not mistaken for byte words.
            raw_count = 0
            while raw_count < len(tokens) and len(tokens[raw_count]) % 2 == 0 and _RAW_TOKEN_RE.fullmatch(tokens[raw_count]):
                raw_count += 1
            if raw_count:
                tokens = tokens[raw_count:]
            if not tokens:
                continue
            mnemonic = tokens[0]
            operands = "" if len(tokens) == 1 else (tokens[1] if len(tokens) == 2 else tokens[1] + " " + tokens[2])
            current.append(Instruction(
                int(instruction.group(1), 16), mnemonic.lower(), operands.strip(),
            ))
    flush()
    return tuple(functions)


def _branch_target(mnemonic: str, operands: str) -> int | None:
    if mnemonic not in {"b", "cbz", "cbnz", "tbz", "tbnz"} and not mnemonic.startswith("b."):
        return None
    target = operands.rsplit(",", 1)[-1].strip()
    match = _BRANCH_TARGET_RE.match(target)
    return int(match.group(1), 16) if match else None


def _hot_ranges(function: Function) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for instruction in function.instructions:
        target = _branch_target(instruction.mnemonic, instruction.operands)
        if target is not None and target < instruction.address and target >= function.start:
            ranges.append((target, instruction.address))
    return ranges


def _innermost_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep each distinct back edge that does not enclose another loop."""
    unique = list(dict.fromkeys(ranges))
    return [
        (start, end) for start, end in unique
        if not any(
            start <= inner_start and inner_end <= end
            and (start, end) != (inner_start, inner_end)
            for inner_start, inner_end in unique
        )
    ]


def _is_hot(address: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(start <= address <= end for start, end in ranges)


def _update_stack_aliases(instruction: Instruction, aliases: set[str]) -> None:
    destination = _DEST_RE.match(instruction.operands)
    if not destination or instruction.mnemonic not in {"add", "sub", "mov"}:
        return
    lhs, rhs = destination.group(1).lower(), destination.group(2).lower()
    if rhs in aliases:
        aliases.add(lhs)
    else:
        aliases.discard(lhs)


def _function_record(function: Function) -> dict[str, Any]:
    inner_ranges = _innermost_ranges(_hot_ranges(function))
    counts: dict[str, Any] = {
        "function": function.name,
        "hot_loop_located": bool(inner_ranges),
        "hot_loop_ranges": [[hex(start), hex(end)] for start, end in inner_ranges],
        "hot_loop_instructions": 0,
        "compute_loop_instructions": 0,
        "hot_loop_gather_scatter": 0,
        "hot_loop_scalar_calls": 0,
        "hot_loop_call_targets": [],
        "hot_loop_fmla": 0,
        "hot_loop_ld1rw": 0,
        "hot_loop_dup": 0,
        "hot_loop_z_spills": [],
        "hot_loop_p_spills": [],
        "hot_loop_v_spills": [],
        "abi_z_saves": [],
        "abi_p_saves": [],
        "abi_v_saves": [],
        "unknown_z_stack_accesses": [],
        "unknown_p_stack_accesses": [],
        "unknown_v_stack_accesses": [],
    }
    stack_aliases = {"sp", "x29"}
    body_addresses: list[int] = []
    off_loop_accesses: list[tuple[int, str, int, dict[str, str]]] = []
    for instruction in function.instructions:
        _update_stack_aliases(instruction, stack_aliases)
        mnemonic = instruction.mnemonic
        hot = _is_hot(instruction.address, inner_ranges)
        if hot:
            counts["hot_loop_instructions"] += 1
            if (mnemonic.startswith(("ld1", "ldff1", "ldnf1", "st1"))
                    and not mnemonic.startswith("ld1r")
                    and _VECTOR_ADDRESS_RE.search(instruction.operands)):
                counts["hot_loop_gather_scatter"] += 1
            skip_runtime_call = False
            if mnemonic == "bl":
                match = _CALL_SYMBOL_RE.search(instruction.operands)
                symbol = match.group(1).removesuffix("@plt") if match else None
                skip_runtime_call = symbol in _NON_MATH_RUNTIME_CALLS
                if not skip_runtime_call:
                    targets = counts["hot_loop_call_targets"]
                    if symbol and len(targets) < 4 and symbol not in targets:
                        targets.append(symbol)
            if mnemonic in {"bl", "blr"} and not skip_runtime_call:
                counts["hot_loop_scalar_calls"] += 1
        if hot and mnemonic in _FMA:
            counts["hot_loop_fmla"] += 1
        if hot and mnemonic == "ld1rw":
            counts["hot_loop_ld1rw"] += 1
        if hot and mnemonic == "dup":
            counts["hot_loop_dup"] += 1
        if mnemonic in _FMA or mnemonic == "ld1rw":
            body_addresses.append(instruction.address)
        if mnemonic not in _VECTOR_MEMORY and mnemonic not in _NEON_BODY:
            continue
        registers, _, memory_operand = instruction.operands.partition("[")
        base = _STACK_RE.match(memory_operand)
        on_stack = base is not None and base.group(1).lower() in stack_aliases
        if not on_stack:
            dest = _REGISTER_RE.match(registers.lstrip("{ "))
            if mnemonic in _NEON_BODY and dest and dest.group(1).lower() in "qdv":
                body_addresses.append(instruction.address)
            continue
        for register, first, last in _REGISTER_RE.findall(registers.lower()):
            kind = "v" if register in "qdv" else register
            for number in range(int(first), int(last or first) + 1):
                entry = {"address": hex(instruction.address), "register": f"{kind}{number}",
                         "mnemonic": mnemonic, "operands": instruction.operands}
                if hot:
                    counts[f"hot_loop_{kind}_spills"].append(entry)
                else:
                    off_loop_accesses.append((instruction.address, kind, number, entry))
    for start, end in inner_ranges:
        loop_instructions = [instruction for instruction in function.instructions
                             if start <= instruction.address <= end]
        if any(instruction.mnemonic in _FMA for instruction in loop_instructions):
            counts["compute_loop_instructions"] += len(loop_instructions)
    first_body = min(body_addresses, default=None)
    last_body = max(body_addresses, default=None)
    for address, kind, number, entry in off_loop_accesses:
        in_body = first_body is not None and last_body is not None and first_body <= address <= last_body
        key = (f"abi_{kind}_saves" if not in_body and number in _ABI_REGISTERS[kind]
               else f"unknown_{kind}_stack_accesses")
        counts[key].append(entry)
    return counts


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def flatten(key: str) -> list[dict[str, Any]]:
        return [entry for record in records for entry in record[key]]

    return {
        "hot_loop_z_spills": flatten("hot_loop_z_spills"),
        "hot_loop_p_spills": flatten("hot_loop_p_spills"),
        "hot_loop_v_spills": flatten("hot_loop_v_spills"),
        "abi_z_saves": flatten("abi_z_saves"),
        "abi_p_saves": flatten("abi_p_saves"),
        "abi_v_saves": flatten("abi_v_saves"),
        "unknown_z_stack_accesses": flatten("unknown_z_stack_accesses"),
        "unknown_p_stack_accesses": flatten("unknown_p_stack_accesses"),
        "unknown_v_stack_accesses": flatten("unknown_v_stack_accesses"),
        "hot_loop_instructions": sum(record["hot_loop_instructions"] for record in records),
        "compute_loop_instructions": sum(record["compute_loop_instructions"] for record in records),
        "hot_loop_gather_scatter": sum(record["hot_loop_gather_scatter"] for record in records),
        "hot_loop_scalar_calls": sum(record["hot_loop_scalar_calls"] for record in records),
        "hot_loop_call_targets": list(dict.fromkeys(
            target for record in records for target in record["hot_loop_call_targets"]))[:4],
        "hot_loop_fmla": sum(record["hot_loop_fmla"] for record in records),
        "hot_loop_ld1rw": sum(record["hot_loop_ld1rw"] for record in records),
        "hot_loop_dup": sum(record["hot_loop_dup"] for record in records),
    }


def inspect_binary(binary: str | Path, *, output_dir: str | Path | None = None,
                   objdump: str = "objdump", timeout: float = 2.0) -> dict[str, Any]:
    """Return a non-throwing audit record except for invalid input arguments."""
    path = Path(binary).resolve()
    if timeout <= 0 or timeout > 10 or not path.is_file():
        raise ValueError("binary must exist and timeout must be in (0, 10]")
    binary_sha256 = sha256_file(path)
    common: dict[str, Any] = {
        "schema_version": 1,
        "binary": str(path),
        "binary_sha256": binary_sha256,
        "objdump": objdump,
        "timeout_seconds": timeout,
        "raw_assembly_path": None,
    }
    executable = shutil.which(objdump) if "/" not in objdump else objdump
    if not executable or not Path(executable).exists():
        return {**common, "status": "unknown", "reason": "objdump_unavailable", "functions": [],
                "aggregate": {}}
    started = time.monotonic()
    try:
        version = subprocess.run([executable, "--version"], capture_output=True, text=True,
                                 timeout=min(timeout, 2.0), check=False)
        result = subprocess.run([executable, "-d", "--no-show-raw-insn", str(path)],
                                capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**common, "status": "unknown", "reason": f"objdump_failed:{type(exc).__name__}",
                "functions": [], "aggregate": {}, "elapsed_seconds": time.monotonic() - started}
    if result.returncode != 0:
        return {**common, "status": "unknown", "reason": "objdump_failed",
                "stderr_tail": result.stderr[-2000:], "functions": [], "aggregate": {},
                "elapsed_seconds": time.monotonic() - started}
    raw_path: Path | None = None
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        raw_path = destination / f"{path.name}.{binary_sha256[:12]}.objdump.txt"
        raw_path.write_text(result.stdout, encoding="utf-8")
    functions = parse_disassembly(result.stdout)
    records = [_function_record(function) for function in functions]
    located = [record for record in records if record["hot_loop_located"]]
    status = "ok" if located else ("partial" if records else "unknown")
    reason = None if located else ("hot_loop_not_located" if records else "no_disassemblable_functions")
    return {**common, "status": status, "reason": reason,
            "objdump_version": version.stdout.splitlines()[0] if version.stdout else None,
            "functions": records, "aggregate": _aggregate(records),
            "raw_assembly_path": str(raw_path) if raw_path else None,
            "elapsed_seconds": time.monotonic() - started}


def save_audit(record: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(destination)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args(argv)
    record = inspect_binary(args.binary, output_dir=args.output_dir,
                            objdump=args.objdump, timeout=args.timeout)
    if args.output:
        save_audit(record, args.output)
    print(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


__all__ = ["inspect_binary", "parse_disassembly", "save_audit", "sha256_file"]


if __name__ == "__main__":
    raise SystemExit(main())
