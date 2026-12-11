"""Single-configuration C ABI and correctness gate; candidate calls are isolated."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from bench.harness import run_gemm as harness
from bench.harness.diagnostics import compact_error


# ctypes lives only in the child, so a bad candidate cannot kill the controller.
WORKER = '''import ctypes,sys,resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
from pathlib import Path
p=Path(sys.argv[2]); m,n,k=map(int,sys.argv[3:])
lib=ctypes.CDLL(sys.argv[1]); f=lib.gemm_f32
ptr=ctypes.POINTER(ctypes.c_float)
f.argtypes=[ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int];f.restype=None
a=(ctypes.c_float*(m*k)).from_buffer_copy((p/'A.bin').read_bytes())
b=(ctypes.c_float*(k*n)).from_buffer_copy((p/'B.bin').read_bytes())
c=(ctypes.c_float*(m*n))()
ctypes.memset(ctypes.addressof(c),0xff,ctypes.sizeof(c))
f(a,b,c,m,n,k)
(p/'C.bin').write_bytes(bytes(c))
'''


def check(source_text, environment, directory, timeout):
    task, _, compiler, flags, _, _ = environment
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / ('candidate' + harness.source_suffix(flags))
    library = directory / 'candidate.so'
    source.write_text(source_text)
    header = directory / 'contract.h'
    header.write_text(('extern "C" ' if harness.source_suffix(flags) == '.cpp' else '') + task.PROTOTYPE + ';\n')
    records = []
    started = time.monotonic()

    def command(stage, argv):
        start = time.monotonic()
        entry = {'stage': stage, 'command': argv}
        records.append(entry)
        try:
            result = harness.run_process(argv, timeout=timeout, stage=stage,
                                         env=harness.THREAD_ENV)
            entry.update(returncode=result.returncode)
            (directory / (stage + '.stdout.log')).write_text(result.stdout)
            (directory / (stage + '.stderr.log')).write_text(result.stderr)
            if result.returncode:
                reason = compact_error(result.stderr or result.stdout or 'process failed')
                if stage == 'smoke':
                    stage = 'abi' if 'undefined symbol: gemm_f32' in reason else 'runtime'
                raise harness.StageError(stage, reason)
        finally:
            entry['elapsed_seconds'] = time.monotonic() - start

    failure = None
    try:
        harness.check_candidate_source(source_text)
        command('compile', [compiler, *harness.candidate_flags(flags), str(source),
                            '-o', str(library), '-lm'])
        harness.check_candidate_symbols(library, timeout)
        command('abi', [compiler, *flags, '-std=c++17' if harness.source_suffix(flags) == '.cpp' else '-std=c11', '-fsyntax-only',
                        *([] if harness.source_suffix(flags) == '.cpp' else ['-Werror=incompatible-pointer-types']), '-include', str(header), str(source)])
        # Resolve the actual, unmodified library before calling it.
        command('symbol', [sys.executable, '-c',
                'import ctypes,sys;getattr(ctypes.CDLL(sys.argv[1]),"gemm_f32")', str(library)])
        for index, variant in enumerate(task.VARIANTS):
            data = directory / variant['label']
            data.mkdir()
            inputs = task.get_inputs(np.random.default_rng(harness.BASE_SEED + index * 100), variant)
            refs = task.get_reference(inputs, variant)
            for name in ('A', 'B'):
                np.ascontiguousarray(inputs[name], dtype=np.float32).tofile(data / (name + '.bin'))
            command('smoke', [sys.executable, '-c', WORKER, str(library), str(data),
                              *[str(variant[key]) for key in ('M', 'N', 'K')]])
            harness.check_outputs(task, data, refs, [('C', variant['M'] * variant['N'])],
                                  stage='correctness')
    except harness.StageError as exc:
        stage = 'abi' if exc.stage == 'symbol' else exc.stage
        failure = {'status': 'failed', 'stage': stage, 'reason': exc.reason,
                   'invalid_type': harness.invalid_type(stage, exc.reason),
                   'command': records[-1]['command'] if records else [],
                   'source_sha256': harness.hashlib.sha256(source_text.encode()).hexdigest(),
                   'materialized_source_sha256': harness.hashlib.sha256(source_text.encode()).hexdigest()}
    finally:
        result = {'materialized_source_sha256': harness.hashlib.sha256(source_text.encode()).hexdigest(),
                  'status': 'passed' if failure is None else 'failed', 'failure': failure,
                  'stages': records, 'elapsed_seconds': time.monotonic() - started}
        (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        library.unlink(missing_ok=True)
        for file in directory.rglob('*.bin'):
            file.unlink()
    return failure
