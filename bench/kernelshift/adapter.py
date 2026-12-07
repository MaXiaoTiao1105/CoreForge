"""Run the released KernelShift evaluator from a CoreForge workflow.

The official evaluator remains the source of truth for compilation, correctness,
timing, and the expert-relative score. This module only loads public task
metadata, materializes a candidate solution, invokes ``bench.cli`` in a
subprocess, and normalizes its text output for CoreForge state and reports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence


_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_ROW_RE = re.compile(
    r"^\s*(?P<uuid>[0-9a-fA-F]{6,})\s+"
    r"(?P<status>[A-Z][A-Z0-9_]*)(?:\s+(?P<metrics>.*))?\s*$"
)
_METRIC_RE = {
    "min_us": re.compile(r"\bmin=([0-9.eE+-]+)us\b"),
    "p5_us": re.compile(r"\bp5=([0-9.eE+-]+)us\b"),
    "speedup": re.compile(r"\bspeedup=([0-9.eE+-]+)x\b"),
}


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validate_name(value: str, field: str) -> str:
    if not value or not _NAME_RE.fullmatch(value):
        raise ValueError(f"{field} must contain only letters, digits, '.', '_' or '-': {value!r}")
    return value


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value


def _find_json(root: Path, name: str, kind: str) -> Path:
    _validate_name(name, kind)
    matches = sorted(
        path for path in root.rglob(f"{name}.json")
        if ".cache" not in path.parts and path.is_file()
    )
    if not matches:
        raise FileNotFoundError(f"KernelShift {kind} {name!r} was not found under {root}")
    if len(matches) > 1:
        raise ValueError(f"KernelShift {kind} {name!r} has multiple files: {matches}")
    return matches[0]


def _replace_file_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def create_trace_snapshot(source_root: Path, destination_root: Path) -> Path:
    """Create an isolated trace root while reusing immutable files when possible.

    KernelShift writes baseline traces and candidate solutions into the trace
    root. A per-run snapshot prevents those mutable files from leaking between
    CoreForge runs. Hard links keep large tensor files cheap on one filesystem.
    """

    source_root = Path(source_root).resolve()
    destination_root = Path(destination_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"KernelShift dataset root is not a directory: {source_root}")
    if destination_root.exists():
        raise FileExistsError(f"trace snapshot already exists: {destination_root}")
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_root, destination_root, copy_function=_link_or_copy)
    marker = {
        "schema_version": 1,
        "source_root": str(source_root),
        "created_by": "CoreForge KernelShift adapter",
    }
    (destination_root / ".coreforge_kernelshift_snapshot.json").write_text(
        json.dumps(marker, indent=2) + "\n", encoding="utf-8"
    )
    return destination_root


@dataclass(frozen=True)
class KernelShiftConfig:
    """Immutable invocation settings for one KernelShift dataset and ISA."""

    repo_root: Path
    dataset_root: Path
    dataset: str
    isa: Optional[str] = None
    baseline_author: Optional[str] = None
    python_executable: str = sys.executable
    timeout_seconds: float = 1200.0

    def validate(self) -> None:
        if not self.repo_root.is_dir():
            raise FileNotFoundError(f"KernelShift repository root is not a directory: {self.repo_root}")
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"KernelShift dataset root is not a directory: {self.dataset_root}")
        _validate_name(self.dataset, "dataset")
        if self.isa is not None:
            _validate_name(self.isa, "isa")
        if self.baseline_author is not None:
            _validate_name(self.baseline_author, "baseline_author")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")


class KernelShiftError(RuntimeError):
    """A failed official KernelShift command with truncated diagnostic context."""

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        command: Optional[Sequence[str]] = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.stage = stage
        self.command = list(command or [])
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(message)


@dataclass(frozen=True)
class _CommandResult:
    command: List[str]
    returncode: int
    stdout: str
    stderr: str
    seconds: float


class KernelShiftAdapter:
    """Adapter for a single CoreForge run against the released evaluator."""

    def __init__(
        self,
        config: KernelShiftConfig,
        *,
        run_root: Optional[Path] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.source_root = Path(config.dataset_root).resolve()
        if run_root is None:
            self.trace_root = self.source_root
        else:
            self.trace_root = create_trace_snapshot(self.source_root, Path(run_root))
        self.output_dir = Path(output_dir).resolve() if output_dir is not None else None

    def _run(self, arguments: Sequence[str], stage: str) -> _CommandResult:
        command = [
            self.config.python_executable,
            "-m",
            "bench.cli",
            "--root",
            str(self.trace_root),
            *arguments,
        ]
        environment = os.environ.copy()
        # The CoreForge package also has a top-level ``bench`` package. The
        # subprocess must resolve the official KernelShift package from cwd.
        environment.pop("PYTHONPATH", None)
        environment["PYTHONUNBUFFERED"] = "1"
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=self.config.repo_root,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                env=environment,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise KernelShiftError(
                stage,
                f"KernelShift {stage} exceeded {self.config.timeout_seconds:g}s",
                command=command,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
            ) from exc
        result = _CommandResult(
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            seconds=time.monotonic() - started,
        )
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / f"{stage}.stdout.log").write_text(result.stdout, encoding="utf-8")
            (self.output_dir / f"{stage}.stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}")[-4000:]
            raise KernelShiftError(stage, detail, command=command, stdout=result.stdout, stderr=result.stderr)
        return result

    def definition(self, name: str) -> Dict[str, Any]:
        path = _find_json(self.trace_root / "definitions", name, "definition")
        value = _read_json(path)
        if value.get("name") != name:
            raise ValueError(f"definition file {path} contains name {value.get('name')!r}")
        return value

    def solution(self, name: str) -> Dict[str, Any]:
        _validate_name(name, "solution")
        matches = []
        for path in sorted((self.trace_root / "solutions").rglob("*.json")):
            if ".cache" in path.parts or not path.is_file():
                continue
            value = _read_json(path)
            if value.get("name") == name:
                matches.append((path, value))
        if not matches:
            raise FileNotFoundError(f"KernelShift solution {name!r} was not found under {self.trace_root}")
        if len(matches) > 1:
            raise ValueError(f"KernelShift solution {name!r} has multiple files: {[p for p, _ in matches]}")
        return matches[0][1]

    def reference_scalar_solution(self, definition: str) -> str:
        matches = []
        for path in sorted((self.trace_root / "solutions").rglob("*.json")):
            if ".cache" in path.parts:
                continue
            value = _read_json(path)
            if value.get("definition") == definition and value.get("author") == "reference-scalar":
                matches.append(value.get("name"))
        if len(matches) != 1:
            raise ValueError(f"expected one reference-scalar solution for {definition!r}, got {matches}")
        return str(matches[0])

    def materialize_candidate(
        self,
        *,
        definition: str,
        seed_solution: str,
        source: str,
        author: str = "coreforge",
        solution_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a KernelShift solution by replacing only ``kernel.cpp``."""

        _validate_name(author, "author")
        task = self.definition(definition)
        seed = self.solution(seed_solution)
        if seed.get("definition") != definition:
            raise ValueError(f"seed solution {seed_solution!r} targets another definition")
        sources = seed.get("sources")
        if not isinstance(sources, list):
            raise ValueError(f"seed solution {seed_solution!r} has no source list")
        replaced = False
        copied_sources = []
        for item in sources:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError(f"seed solution {seed_solution!r} has an invalid source entry")
            copied = dict(item)
            if copied["path"] == "kernel.cpp":
                copied["content"] = source
                replaced = True
            copied_sources.append(copied)
        if not replaced:
            raise ValueError(f"seed solution {seed_solution!r} has no kernel.cpp source")

        source_sha256 = _digest_bytes(source.encode("utf-8"))
        solution_name = solution_name or f"{author}_{definition}_{source_sha256[:12]}"
        _validate_name(solution_name, "solution_name")
        candidate = dict(seed)
        candidate.update(
            name=solution_name,
            author=author,
            description=f"CoreForge candidate for {definition}; source_sha256={source_sha256}",
            sources=copied_sources,
        )
        op_type = task.get("op_type")
        if not isinstance(op_type, str) or not op_type:
            raise ValueError(f"definition {definition!r} has no op_type")
        path = self.trace_root / "solutions" / self.config.dataset / author / op_type / f"{solution_name}.json"
        _replace_file_atomic(path, json.dumps(candidate, indent=2) + "\n")
        return {
            "name": solution_name,
            "author": author,
            "path": str(path),
            "source_sha256": source_sha256,
            "seed_solution": seed_solution,
        }

    def _workload_file(self, definition: str) -> Path:
        matches = sorted(
            path
            for path in (self.trace_root / "workloads").rglob(f"{definition}.jsonl")
            if ".cache" not in path.parts and path.is_file()
        )
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one workload file for {definition!r}, got {matches}")
        return matches[0]

    def _workload_count(self, definition: str, workload_axes: Optional[Mapping[str, int]]) -> int:
        count = 0
        for line in self._workload_file(definition).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            workload = json.loads(line)
            axes = workload.get("axes", {})
            if workload_axes and any(axes.get(key) != value for key, value in workload_axes.items()):
                continue
            count += 1
        return count

    @staticmethod
    def _parse_rows(stdout: str) -> List[Dict[str, Any]]:
        rows = []
        for line in stdout.splitlines():
            match = _ROW_RE.match(line)
            if not match:
                continue
            row: Dict[str, Any] = {"uuid": match.group("uuid"), "status": match.group("status")}
            metrics = match.group("metrics") or ""
            for key, pattern in _METRIC_RE.items():
                found = pattern.search(metrics)
                if found:
                    row[key] = float(found.group(1))
            rows.append(row)
        return rows

    @staticmethod
    def _geomean(values: Sequence[float]) -> Optional[float]:
        if not values or any(value <= 0 or not math.isfinite(value) for value in values):
            return None
        return math.exp(sum(math.log(value) for value in values) / len(values))

    def collect_baseline(self, definition: str) -> Dict[str, Any]:
        if not self.config.baseline_author:
            raise ValueError("collect_baseline requires KernelShiftConfig.baseline_author")
        arguments = [
            "collect-baselines",
            "--dataset",
            self.config.dataset,
            "--definition",
            definition,
            "--baseline-author",
            self.config.baseline_author,
        ]
        if self.config.isa:
            arguments += ["--isa", self.config.isa]
        result = self._run(arguments, "collect_baseline")
        return {
            "status": "passed",
            "seconds": result.seconds,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    def benchmark(
        self,
        *,
        definition: str,
        solution: str,
        workload_axes: Optional[Mapping[str, int]] = None,
        collect_baseline: bool = False,
    ) -> Dict[str, Any]:
        """Run one official KernelShift benchmark and normalize every workload row."""

        self.definition(definition)
        self.solution(solution)
        baseline = self.collect_baseline(definition) if collect_baseline else None
        arguments = [
            "bench",
            "--definition",
            definition,
            "--solution",
            solution,
            "--dataset",
            self.config.dataset,
        ]
        if self.config.baseline_author:
            arguments += ["--baseline-author", self.config.baseline_author]
        if self.config.isa:
            arguments += ["--isa", self.config.isa]
        if workload_axes:
            arguments += [
                "--workload-axes",
                ",".join(f"{key}={value}" for key, value in sorted(workload_axes.items())),
            ]
        result = self._run(arguments, "benchmark")
        rows = self._parse_rows(result.stdout)
        expected = self._workload_count(definition, workload_axes)
        passed = sum(row["status"] == "PASSED" for row in rows)
        speedups = [row["speedup"] for row in rows if "speedup" in row and row["status"] == "PASSED"]
        normalized = {
            "status": "passed" if expected > 0 and len(rows) == expected and passed == expected else "failed",
            "definition": definition,
            "solution": solution,
            "dataset": self.config.dataset,
            "isa": self.config.isa,
            "baseline_author": self.config.baseline_author,
            "solution_source_sha256": self._solution_source_sha256(solution),
            "workloads_expected": expected,
            "workloads_reported": len(rows),
            "workloads_passed": passed,
            "speedup_geomean": self._geomean(speedups),
            "rows": rows,
            "seconds": result.seconds,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        if baseline is not None:
            normalized["baseline_collection"] = baseline
        if self.output_dir is not None:
            (self.output_dir / "result.json").write_text(
                json.dumps(normalized, indent=2) + "\n", encoding="utf-8"
            )
        return normalized

    def _solution_source_sha256(self, solution: str) -> Optional[str]:
        value = self.solution(solution)
        for item in value.get("sources", []):
            if isinstance(item, dict) and item.get("path") == "kernel.cpp":
                content = item.get("content")
                if isinstance(content, str):
                    return _digest_bytes(content.encode("utf-8"))
        return None


__all__ = [
    "KernelShiftAdapter",
    "KernelShiftConfig",
    "KernelShiftError",
    "create_trace_snapshot",
]
