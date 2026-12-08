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
_BRANCH_TARGET_RE = re.compile(r"^\s*([#0-9a-fA-Fx]+)")
_STACK_RE = re.compile(r"\b(?:str|ldr|st1|ld1)\b\s+([zp])(\d+)\b[^\n]*\[\s*(sp|x29|x\d+)\b", re.I)
_DEST_RE = re.compile(r"^\s*(x\d+|sp|x29)\s*,\s*(x\d+|sp|x29)\b", re.I)
_REGISTER_RE = re.compile(r"([zp])(\d+)", re.I)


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


def _branch_target(operands: str) -> int | None:
    # The mnemonic is parsed separately; operands start with the branch target.
    match = _BRANCH_TARGET_RE.match(operands)
    if not match:
        return None
    token = match.group(1).lstrip("#")
    try:
        return int(token, 0)
    except ValueError:
        try:
            return int(token, 16)
        except ValueError:
            return None


def _hot_ranges(function: Function) -> list[tuple[int, int]]:
    addresses = [instruction.address for instruction in function.instructions]
    ranges: list[tuple[int, int]] = []
    for instruction in function.instructions:
        target = _branch_target(instruction.operands)
        if target is not None and target < instruction.address and target >= function.start:
            ranges.append((target, instruction.address))
    return ranges


def _is_hot(address: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(start <= address <= end for start, end in ranges)


def _register_kind(mnemonic: str, operands: str, stack_aliases: set[str]) -> tuple[str, int] | None:
    match = _STACK_RE.search(f"{mnemonic} {operands}")
    if not match or match.group(3).lower() not in stack_aliases:
        return None
    return match.group(1).lower(), int(match.group(2))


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
    ranges = _hot_ranges(function)
    hot_located = bool(ranges)
    first_body = min((instruction.address for instruction in function.instructions
                      if instruction.mnemonic in {"fmla", "fmls", "fmadd", "fmla.s", "ld1rw"}),
                     default=None)
    last_body = max((instruction.address for instruction in function.instructions
                     if instruction.mnemonic in {"fmla", "fmls", "fmadd", "fmla.s", "ld1rw"}),
                    default=None)
    counts: dict[str, Any] = {
        "function": function.name,
        "hot_loop_located": hot_located,
        "hot_loop_ranges": [[hex(start), hex(end)] for start, end in ranges],
        "hot_loop_fmla": 0,
        "hot_loop_ld1rw": 0,
        "hot_loop_dup": 0,
        "hot_loop_z_spills": [],
        "hot_loop_p_spills": [],
        "abi_z_saves": [],
        "abi_p_saves": [],
        "unknown_z_stack_accesses": [],
        "unknown_p_stack_accesses": [],
    }
    stack_aliases = {"sp", "x29"}
    for instruction in function.instructions:
        _update_stack_aliases(instruction, stack_aliases)
        mnemonic = instruction.mnemonic
        hot = _is_hot(instruction.address, ranges)
        if hot and mnemonic in {"fmla", "fmls", "fmadd", "fmla.s"}:
            counts["hot_loop_fmla"] += 1
        if hot and mnemonic == "ld1rw":
            counts["hot_loop_ld1rw"] += 1
        if hot and mnemonic == "dup":
            counts["hot_loop_dup"] += 1
        register = _register_kind(instruction.mnemonic, instruction.operands, stack_aliases)
        if register is None:
            continue
        kind, number = register
        entry = {"address": hex(instruction.address), "register": f"{kind}{number}",
                 "mnemonic": mnemonic, "operands": instruction.operands}
        if hot:
            counts[f"hot_loop_{kind}_spills"].append(entry)
        elif kind == "z" and 8 <= number <= 15 and (first_body is None or instruction.address < first_body or instruction.address > (last_body or instruction.address)):
            counts["abi_z_saves"].append(entry)
        elif kind == "p" and 4 <= number <= 15 and (first_body is None or instruction.address < first_body or instruction.address > (last_body or instruction.address)):
            counts["abi_p_saves"].append(entry)
        else:
            counts[f"unknown_{kind}_stack_accesses"].append(entry)
    return counts


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def flatten(key: str) -> list[dict[str, Any]]:
        return [entry for record in records for entry in record[key]]

    return {
        "hot_loop_z_spills": flatten("hot_loop_z_spills"),
        "hot_loop_p_spills": flatten("hot_loop_p_spills"),
        "abi_z_saves": flatten("abi_z_saves"),
        "abi_p_saves": flatten("abi_p_saves"),
        "unknown_z_stack_accesses": flatten("unknown_z_stack_accesses"),
        "unknown_p_stack_accesses": flatten("unknown_p_stack_accesses"),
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
