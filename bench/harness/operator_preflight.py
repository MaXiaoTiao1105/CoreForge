"""Generic C ABI and fixed-seed correctness preflight for non-GEMM tasks."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np
from bench.harness import run_gemm as harness
from bench.harness.diagnostics import compact_error


WORKER = r'''import ctypes,sys,resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
import json
from pathlib import Path
lib = ctypes.CDLL(sys.argv[1])
directory = Path(sys.argv[2])
description = json.loads(sys.argv[3])
function = getattr(lib, description["entry"])
function.argtypes = [ctypes.c_int if kind == "scalar" else ctypes.POINTER(ctypes.c_float)
                     for _, kind, _ in description["args"]]
function.restype = None
args = []
outputs = {}
for name, kind, value in description["args"]:
    if kind == "scalar":
        args.append(value)
    elif kind == "in":
        args.append((ctypes.c_float * value).from_buffer_copy((directory / f"{name}.bin").read_bytes()) if value else None)
    else:
        output = (ctypes.c_float * value)()
        ctypes.memset(ctypes.addressof(output), 0xff, ctypes.sizeof(output))
        outputs[name] = output
        args.append(output)
function(*args)
for name, output in outputs.items():
    (directory / f"{name}.bin").write_bytes(bytes(output))
'''


def check(source_text, environment, directory, timeout, timeout_for=None):
    task, _, compiler, flags, _, _ = environment
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    source = directory / ("candidate" + harness.source_suffix(flags)); library = directory / "candidate.so"
    source.write_text(source_text); header = directory / "contract.h"
    header.write_text(('extern "C" ' if harness.source_suffix(flags) == '.cpp' else '') + task.PROTOTYPE + ';\n')
    records = []; started = time.monotonic(); failure = None

    def command(stage, argv):
        start = time.monotonic(); entry = {"stage": stage, "command": argv}; records.append(entry)
        try:
            result = harness.run_process(argv, timeout=timeout_for(stage) if timeout_for else timeout, stage=stage, env=harness.THREAD_ENV)
            entry.update(returncode=result.returncode)
            (directory / (stage + ".stdout.log")).write_text(result.stdout)
            (directory / (stage + ".stderr.log")).write_text(result.stderr)
            if result.returncode:
                raise harness.StageError(stage, compact_error(result.stderr or result.stdout or "process failed"))
        finally:
            entry["elapsed_seconds"] = time.monotonic() - start

    try:
        harness.check_candidate_source(source_text)
        command("compile", [compiler, *harness.candidate_flags(flags), str(source), "-o", str(library), "-lm"])
        harness.check_candidate_symbols(library, timeout)
        command("abi", [compiler, *flags, "-std=c++17" if harness.source_suffix(flags) == ".cpp" else "-std=c11", "-fsyntax-only", *([] if harness.source_suffix(flags) == ".cpp" else ["-Werror=incompatible-pointer-types"]), "-include", str(header), str(source)])
        command("symbol", [sys.executable, "-c", "import ctypes,sys;getattr(ctypes.CDLL(sys.argv[1]),sys.argv[2])", str(library), task.KERNEL_ENTRY])
        for index, variant in enumerate(task.VARIANTS):
            data = directory / variant["label"]; data.mkdir()
            inputs, _ = harness.correctness_inputs(task, variant, index)[0]
            refs = task.get_reference(inputs, variant)
            for name, kind in task.ARGS:
                if kind == "in": np.ascontiguousarray(inputs[name], dtype=np.float32).tofile(data / f"{name}.bin")
            in_specs, out_specs = harness.output_specs(task, inputs, refs)
            sizes = {**dict(in_specs), **dict(out_specs)}
            description = {
                "entry": task.KERNEL_ENTRY,
                "args": [(name, kind, int(variant[name]) if kind == "scalar" else sizes[name])
                         for name, kind in task.ARGS],
            }
            command("smoke", [sys.executable, "-c", WORKER, str(library), str(data), json.dumps(description)])
            harness.check_outputs(task, data, refs, out_specs, stage="correctness", variant=variant)
    except harness.StageError as exc:
        failure = {"status": "failed", "stage": exc.stage, "reason": exc.reason,
                   "invalid_type": harness.invalid_type(exc.stage, exc.reason),
                   "command": records[-1]["command"] if records else [],
                   "source_sha256": harness.hashlib.sha256(source_text.encode()).hexdigest()}
    finally:
        result = {"materialized_source_sha256": harness.hashlib.sha256(source_text.encode()).hexdigest(),
                  "status": "passed" if failure is None else "failed", "failure": failure,
                  "stages": records, "elapsed_seconds": time.monotonic() - started}
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        library.unlink(missing_ok=True)
        for file in directory.rglob("*.bin"): file.unlink()
    return failure
