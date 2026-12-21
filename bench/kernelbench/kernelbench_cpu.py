"""All frozen KernelBench L1 CPU tasks through one typed native evaluation ABI.

Public entry: bench/run_task.py --kernelbench-problem N --stage ...
Staged commands allow bounded ARM validation without resizing production inputs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time

from bench.kernelbench import kernelbench_tasks as tasks
from bench.harness import run_gemm as harness
from bench.harness.diagnostics import compact_error
from bench.harness import perf_harness
from bench.workflow import binary_audit
from bench.kernelbench import multicore_gates

ROOT=tasks.ROOT
NATIVE_DIR=tasks.ABI.parent
PROTOCOL='kernelbench_cpu_native_v1'
NATIVE_FILES=('kernelbench_driver.cpp','kernelbench_reference.cpp','kernelbench_reference.h','kernelbench_abi.h','perf_region.h')


def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def profile(path,cores,threads=1,allow_smt=False):
    data=harness.load_profile(Path(path).resolve())
    raw=data.get('profile',{});snapshot=dict(raw);identity=snapshot.pop('profile_id',None)
    if (sys.platform!='linux' or os.uname().machine not in ('aarch64','arm64') or
        raw.get('target')!='armv8_sve_codex' or raw.get('hostname')!=os.uname().nodename or
        hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=identity):
        raise ValueError('a measured local armv8_sve_codex profile is required')
    selected=harness.parse_cores(cores)
    available=set(raw['cpu']['available_cpus'])
    multicore_gates.validate_cpu_selection(selected, available, threads, allow_smt)
    return data


def spawn(command,directory,timeout,memory_bytes,cores=None,*,threads=1,numa_placement='local',nodes=None,
          check_env_hygiene=False,env=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    if not math.isfinite(timeout) or timeout<=0:raise ValueError('positive finite timeout required')
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if memory_bytes and sys.platform == 'linux':
            hard=resource.getrlimit(resource.RLIMIT_AS)[1]
            if hard!=resource.RLIM_INFINITY and memory_bytes>hard:raise ValueError('memory cap exceeds existing hard limit')
            resource.setrlimit(resource.RLIMIT_AS,(memory_bytes,hard))
        if cores and hasattr(os,'sched_setaffinity'):
            os.sched_setaffinity(0,harness.parse_cores(cores))
    merged_env=os.environ.copy();merged_env.update(harness.THREAD_ENV);merged_env['LC_ALL']='C'
    if env: merged_env.update(env)
    selected=harness.parse_cores(cores) if cores else set()
    if threads>1:
        thread_env={'OMP_NUM_THREADS':str(threads),'OPENBLAS_NUM_THREADS':str(threads),
                    'MKL_NUM_THREADS':str(threads),'OMP_PROC_BIND':'true','OMP_PLACES':'cores',
                    'GOMP_CPU_AFFINITY':','.join(map(str,sorted(selected)))}
        merged_env.update(thread_env)
    else:
        thread_env=dict(harness.THREAD_ENV)
    nodes=set(nodes or multicore_gates.involved_nodes(selected)) if selected else set()
    if threads > 1:
        wrapped,used_numactl=multicore_gates.numactl_command(list(map(str,command)),selected,numa_placement,nodes)
    else:
        wrapped,used_numactl=list(map(str,command)),False
    start=time.monotonic();record=dict(command=wrapped,timeout_seconds=timeout,memory_limit_bytes=memory_bytes,
        cpus=sorted(selected) if selected else None,threads=threads,
        thread_env=thread_env,numa_placement=numa_placement,
        numactl=used_numactl,
        numactl_status=('wrapped' if used_numactl else ('sched_setaffinity_only' if threads>1 else 'legacy')))
    child=subprocess.Popen(record['command'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                           env=merged_env,preexec_fn=limits,start_new_session=True,cwd=ROOT)
    try:
        stdout,stderr=child.communicate(timeout=timeout)
        record.update(status='passed' if child.returncode==0 else 'process_failed',returncode=child.returncode)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);stdout,stderr=child.communicate()
        record.update(status='timeout',returncode=child.returncode)
    record['seconds']=time.monotonic()-start
    (directory/'stdout.log').write_text(stdout);(directory/'stderr.log').write_text(stderr)
    save(directory/'process.json',record)
    if record['status']!='passed':
        detail = compact_error(stderr) or f"process_exit={child.returncode}"
        raise harness.StageError(record['status'], f"{command[0]}: " + (detail if record['status'] != 'timeout' else f"exceeded {timeout:g}s: {detail}"))
    return stdout,record


def build_sources():
    return {name:tasks.digest(NATIVE_DIR/name) for name in NATIVE_FILES}


def build_plan(directory,hardware):
    import torch
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    config=harness.native_build_config(hardware,torch);root=Path(config['torch_root'])
    commands={};objects=[]
    for part in ('driver','reference'):
        obj=directory/f'{part}.o';objects.append(str(obj))
        commands[part]=[config['compiler'],*config['flags'],'-I',str(root/'include'),'-c',
            str(NATIVE_DIR/f'kernelbench_{part}.cpp'),'-o',str(obj)]
    binary=directory/'kernelbench_driver'
    commands['link']=[config['compiler'],*objects,'-L',str(root/'lib'),
        *[f'-Wl,-rpath,{p}' for p in config['library_dirs']],
        *[f'-Wl,-rpath-link,{p}' for p in config['library_dirs']],'-ltorch_cpu','-lc10','-ldl','-o',str(binary)]
    plan=dict(protocol=PROTOCOL,sources=build_sources(),torch_version=torch.__version__,native_build=config,
              profile_id=hardware['profile_id'],commands=commands,binary=str(binary))
    save(directory/'build_plan.json',plan);return plan


def build_part(directory,part,timeout,memory_bytes):
    directory=Path(directory);plan=json.loads((directory/'build_plan.json').read_text())
    if plan['sources']!=build_sources():raise ValueError('driver source changed since build plan')
    spawn(plan['commands'][part],directory/f'{part}_log',timeout,memory_bytes)
    if part=='link':
        save(directory/'driver.json',dict(plan,binary_sha256=tasks.digest(plan['binary'])))
    return plan


def verify_driver(binary,case=None):
    binary=Path(binary).resolve();record=json.loads((binary.parent/'driver.json').read_text())
    if (record['protocol']!=PROTOCOL or record['sources']!=build_sources() or
        record['binary_sha256']!=tasks.digest(binary) or Path(record['binary']).resolve()!=binary):
        raise ValueError('native driver identity changed; rebuild')
    if case and case['torch_version']!=record['torch_version']:raise ValueError('case and native PyTorch versions differ')
    return record


def compile_candidate(problem,source,directory,hardware,timeout,memory_bytes,timeout_for=None,threads=1,
                      allow_openmp=None):
    source=Path(source).resolve();directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    language=harness.source_language(source);text=source.read_text()
    harness.check_candidate_source(text, allow_openmp=(threads > 1 if allow_openmp is None else allow_openmp))
    saved=directory/('candidate'+source.suffix);saved.write_bytes(source.read_bytes())
    compiler,flags=harness.compiler_for(hardware,language)
    library=directory/'candidate.so'
    command=[compiler,*harness.candidate_flags(flags),*(['-fopenmp'] if threads>1 else []),'-include',str(tasks.ABI),str(saved),'-o',str(library),'-lm']
    limit=lambda:timeout_for() if timeout_for else timeout
    compile_timeout = limit()
    try:
        spawn(command,directory/'compile',compile_timeout,memory_bytes)
    except harness.StageError as exc:
        if 'internal compiler error' not in exc.reason.lower():
            raise
        hint = ('\n[GCC 10.3.1 SVE ICE hint: materialize svcnt*() through a volatile size_t scalar '
                'before division/SIZE_MAX checks, avoid __builtin_mul_overflow on SVE-derived sizes, '
                'and keep sizeless sv* types in standalone variables.]')
        raise harness.StageError(exc.stage, exc.reason + hint) from exc
    stdout,_=spawn(['nm','-D','--undefined-only',str(library)],directory/'undefined_symbols',limit(),memory_bytes)
    harness.candidate_policy.check_symbols(stdout, allow_openmp=(threads > 1 if allow_openmp is None else allow_openmp))
    stdout,_=spawn(['nm','-D','--defined-only',str(library)],directory/'entry_symbol',limit(),memory_bytes)
    if not any(line.split()[-1:] == ['coreforge_kernel'] for line in stdout.splitlines()):
        raise ValueError('missing exported coreforge_kernel')
    try:
        audit = binary_audit.inspect_binary(library, timeout=min(limit(), 2.0))
        status = audit.get('status', 'unknown')
        if status != 'ok':
            audit_summary = {'status': status, 'reason': audit.get('reason') or 'hot_loop_unavailable'}
        else:
            aggregate = audit.get('aggregate') or {}
            z_spills = aggregate.get('hot_loop_z_spills')
            p_spills = aggregate.get('hot_loop_p_spills')
            v_spills = aggregate.get('hot_loop_v_spills', [])
            if all(isinstance(spills, list) for spills in (z_spills, p_spills, v_spills)):
                instructions = aggregate.get('hot_loop_instructions', 0)
                fmla = aggregate.get('hot_loop_fmla')
                audit_summary = {
                    'status': 'ok',
                    'hot_loop_fmla': fmla,
                    'hot_loop_instructions': instructions,
                    'hot_loop_fmla_ratio': round(fmla / instructions, 3) if instructions > 0 else None,
                    'hot_loop_gather_scatter': aggregate.get('hot_loop_gather_scatter', 0),
                    'hot_loop_scalar_calls': aggregate.get('hot_loop_scalar_calls', 0),
                    'hot_loop_spills': len(z_spills) + len(p_spills) + len(v_spills),
                    'hot_loop_z_spills': len(z_spills),
                    'hot_loop_p_spills': len(p_spills),
                    'hot_loop_v_spills': len(v_spills),
                }
                if targets := aggregate.get('hot_loop_call_targets'):
                    audit_summary['hot_loop_call_targets'] = targets[:4]
            else:
                audit_summary = {'status': 'unknown', 'reason': 'hot_loop_statistics_unavailable'}
    except harness.StageError as exc:
        audit_summary = {'status': 'unknown', 'reason': exc.stage}
    except (OSError, ValueError, KeyError, TypeError, TimeoutError) as exc:
        audit_summary = {'status': 'unknown', 'reason': f'binary_audit_failed:{type(exc).__name__}'}
    record=dict(problem=problem,source_sha256=tasks.digest(saved),library_sha256=tasks.digest(library),
        abi_sha256=tasks.digest(tasks.ABI),compiler=compiler,flags=harness.candidate_flags(flags),language=language)
    record['binary_xray'] = audit_summary
    save(directory/'candidate.json',record);return library


def verify_library(library,case):
    library=Path(library).resolve();record=json.loads((library.parent/'candidate.json').read_text())
    if (record['problem']!=case['problem'] or record['abi_sha256']!=case['abi_sha256'] or
        tasks.digest(library)!=record['library_sha256']):raise ValueError('candidate identity differs from prepared task')
    return record


def native(side,mode,case_dir,output_dir,driver,library,cores,timeout,memory_bytes,target_seconds=.05,threads=1,
           numa_placement='local',nodes=None,check_env_hygiene=False):
    case_dir=Path(case_dir).resolve();output_dir=Path(output_dir).resolve()
    if case_dir==output_dir or case_dir in output_dir.parents:raise ValueError('native output must be outside prepared case')
    case=tasks.load_case(case_dir);verify_driver(driver,case)
    if side=='candidate':verify_library(library,case)
    if check_env_hygiene and threads>1:
        selected_for_gate=harness.parse_cores(cores)
        process_env=multicore_gates.check_env_hygiene(
            selected_for_gate, set(nodes or multicore_gates.involved_nodes(selected_for_gate)))
    else:
        process_env=None
    command=[str(Path(driver).resolve()),side,mode,str(case_dir),str(output_dir),
             str(Path(library).resolve()) if library else 'unused',str(target_seconds)]
    if threads != 1: command.append(str(threads))
    stdout,process=spawn(command,output_dir,timeout,memory_bytes,cores,threads=threads,
                         numa_placement=numa_placement,nodes=nodes)
    match=re.search(r'KB_RUNTIME threads=(\d+) interop=1 blas=(-?\d+) readonly=mmap_protected state_reset=outside_timing',stdout)
    if not match or int(match[1]) != threads or int(match[2]) not in (-1,threads,1 if threads==1 else threads):raise ValueError('missing/mismatched native thread and state-reset evidence')
    sample=re.search(r'KB_SAMPLE ns=([0-9.eE+-]+) iters=(\d+)',stdout)
    result=dict(side=side,mode=mode,problem=case['problem'],case_kind=case['kind'],process=process,
        threads=threads,interop_threads=1,blas_threads=None if int(match[2])==-1 else int(match[2]),
        ns=float(sample[1]) if sample else None,iterations=int(sample[2]) if sample else None)
    if mode!='correct' and (not sample or not math.isfinite(result['ns']) or result['ns']<=0 or result['iterations']<1):
        raise ValueError('invalid timing evidence')
    if process_env is not None: result['env_hygiene']=process_env
    save(output_dir/'native.json',result);return result


def profile_native(side, case_dir, output_dir, driver, library, cores, timeout,
                   context, source_sha256):
    """Collect optional region-controlled PMU evidence for one full operator.

    This path is diagnostic only. It uses the same pinned CPU and native driver
    as official evaluation, while perf_harness degrades unavailable counters to
    an explicit ``unknown`` record.
    """
    case_dir=Path(case_dir).resolve();output_dir=Path(output_dir).resolve()
    output_dir.mkdir(parents=True,exist_ok=False)
    command=[str(Path(driver).resolve()),side,'profile',str(case_dir),str(output_dir),
             str(Path(library).resolve()) if library else 'unused','0.05']
    if cores:
        command=['taskset','-c',str(cores),*command]
    return perf_harness.collect(command,timeout=timeout,env=harness.THREAD_ENV,
                                context=context,source_sha256=source_sha256)


def compare_arrays(actual,expected,spec,*,exact=False):
    import numpy as np
    actual,expected=Path(actual),Path(expected)
    for p in (actual,expected):
        if not p.is_file() or p.stat().st_size!=spec['nbytes']:raise ValueError('missing or incorrectly sized tensor output')
    dtype={'float32':np.float32,'int64':np.int64,'bool':np.uint8}[spec['dtype']]
    left=np.memmap(actual,mode='r',dtype=dtype);right=np.memmap(expected,mode='r',dtype=dtype)
    max_error=0.
    failed = False
    for first in range(0,left.size,2**20):
        a,b=left[first:first+2**20],right[first:first+2**20]
        if spec['dtype']=='bool' and (np.any(a>1) or np.any(b>1)):raise ValueError('invalid boolean representation')
        if exact or spec['dtype']!='float32':valid=np.array_equal(a,b)
        else:
            valid=np.allclose(a,b,rtol=1e-4,atol=1e-4,equal_nan=False)
            finite=np.isfinite(a)&np.isfinite(b)
            if finite.any():max_error=max(max_error,float(np.max(np.abs(a[finite]-b[finite]))))
        failed = failed or not valid
    if failed:
        # Keep the normal passing path unchanged; only failures pay for this
        # full census and coordinate reconstruction.
        shape = tuple(int(dim) for dim in spec.get('shape', [left.size]))
        mismatch_count = 0
        nonfinite_count = 0
        first_bad = None
        interior_bad = 0
        finite_mismatch_seen = False
        shape_array = np.asarray(shape)
        interior_dims = tuple(index for index, dim in enumerate(shape) if dim > 2)
        for first in range(0,left.size,2**20):
            a,b=left[first:first+2**20],right[first:first+2**20]
            bad = (a != b) if exact or spec['dtype']!='float32' else ~np.isclose(a,b,rtol=1e-4,atol=1e-4,equal_nan=False)
            indices = np.flatnonzero(bad)
            mismatch_count += int(indices.size)
            nonfinite_count += int(np.count_nonzero(~np.isfinite(a) | ~np.isfinite(b)))
            if spec['dtype'] == 'float32':
                finite_bad = np.isfinite(a) & np.isfinite(b) & bad
                if finite_bad.any():
                    finite_mismatch_seen = True
            if indices.size:
                if first_bad is None:
                    index = int(indices[0])
                    first_bad = (first + index, a[index].item(), b[index].item())
                coords = np.stack(np.unravel_index(first + indices, shape), axis=1)
                if interior_dims:
                    interior_coords = coords[:, interior_dims]
                    interior_shape = shape_array[list(interior_dims)]
                    interior_bad += int(np.count_nonzero(
                        np.all((interior_coords > 0) & (interior_coords < interior_shape - 1), axis=1)))
        coord = tuple(int(value) for value in (np.unravel_index(first_bad[0], shape) if first_bad is not None else ()))
        if not interior_dims:
            boundary = 'no-interior'
        else:
            boundary = 'border-only' if interior_bad == 0 else 'interior'
        if nonfinite_count and not finite_mismatch_seen:
            max_error = float('nan')
        total = left.size
        raise ValueError(
            f"{spec['name']} differs from official eager reference (max_abs_err={max_error:g}; "
            f"mismatch_count={mismatch_count}/{total} ({mismatch_count / total:.3g}); "
            f"nonfinite_count={nonfinite_count}; first_bad_coord={tuple(coord)} "
            f"got={first_bad[1]:g} expected={first_bad[2]:g}; {boundary})")
    return max_error


def compare(case_dir,output_dir,*,clean=False):
    case_dir,output_dir=Path(case_dir),Path(output_dir);case=tasks.load_case(case_dir)
    error=compare_arrays(output_dir/'output.bin',case_dir/'expected_output.bin',case['output'])
    for index,spec in enumerate(case['state']):
        compare_arrays(output_dir/f'state_{index}.bin',case_dir/f'expected_state_{index}.bin',spec,exact=spec['flags']!=2)
    result=dict(status='passed',problem=case['problem'],case_kind=case['kind'],max_abs_err=error,
                output_dtype=case['output']['dtype'],state_checked=[t['name'] for t in case['state']],integer_comparison='exact')
    save(output_dir/'comparison.json',result)
    if clean:
        for name in ['output.bin']+[f'state_{i}.bin' for i in range(len(case['state']))]:(output_dir/name).unlink()
    return result


def concurrency_gate(case, output_root, driver, library, cores, threads, timeout,
                     memory_bytes, target_seconds, numa_placement, nodes, clean_outputs=False,
                     probe_alt=False):
    """Run deterministic repeat and reduced-thread correctness checks for seed 42."""
    if threads <= 1:
        return {'enabled': False}
    selected = sorted(harness.parse_cores(cores))
    alt_threads = max(1, threads // 2)
    alt_cpus = selected[:alt_threads]
    root = Path(output_root)
    outputs = []
    for index in range(2):
        out = root / f'concurrency_target_{index}'
        native('candidate', 'correct', case, out, driver, library, cores, timeout,
               memory_bytes, target_seconds, threads, numa_placement, nodes)
        names = ['output.bin'] + [f'state_{i}.bin' for i in range(len(tasks.load_case(case)['state']))]
        outputs.append({name: tasks.digest(out / name) for name in names})
        compare(case, out, clean=clean_outputs)
    repeat_consistent = outputs[0] == outputs[1]
    alt_cores = ','.join(map(str, alt_cpus))
    alt_out = root / 'concurrency_alt'
    alt_probe = {}
    if probe_alt:
        alt_probe_out = root / 'concurrency_alt_probe'
        alt_probe = native('candidate', 'probe', case, alt_probe_out, driver, library, alt_cores, timeout,
                           memory_bytes, target_seconds, alt_threads, numa_placement,
                           multicore_gates.involved_nodes(set(alt_cpus)))
    native('candidate', 'correct', case, alt_out, driver, library, alt_cores, timeout,
           memory_bytes, target_seconds, alt_threads, numa_placement,
           multicore_gates.involved_nodes(set(alt_cpus)))
    compare(case, alt_out, clean=clean_outputs)
    result = {'enabled': True, 'target_threads': threads, 'alt_threads': alt_threads,
              'target_cpus': selected, 'alt_cpus': alt_cpus,
              'alt_probe_ns': alt_probe.get('ns') if isinstance(alt_probe, dict) else None,
              'repeat_consistent': repeat_consistent, 'alt_correctness': True}
    if not repeat_consistent:
        raise harness.StageError('concurrency_race', 'seed 42 repeated output differs at target thread count')
    return result


def failure_stage(exc, active_stage, remaining_seconds):
    original_stage = getattr(exc, 'stage', None)
    preserved = ('evaluation_budget', 'resource_blocked', 'concurrency_race', 'env_noisy')
    stage = original_stage if original_stage in preserved else active_stage
    if remaining_seconds <= 0:
        stage = 'evaluation_budget'
    return stage, original_stage


def worker(phase,args):
    if phase=='prepare':
        result=tasks.prepare(args.kernelbench_problem,args.work_dir,args.seed,variant=args.variant)
        print(json.dumps(dict(problem=result['problem'],kind=result['kind'],seed=result['seed'],eager_forward_seconds=result['eager_forward_seconds'])))
    elif phase=='compare':print(json.dumps(compare(args.work_dir,args.output_dir,clean=args.clean_outputs)))
    else:raise ValueError('unknown worker phase')


def worker_command(phase,args):
    return [sys.executable,str(ROOT/'bench/run_task.py'),'--kernelbench-problem',str(args.kernelbench_problem),
            '--worker',phase,'--work-dir',str(args.work_dir),'--output-dir',str(args.output_dir),
            '--seed',str(args.seed),'--variant',getattr(args,'variant','original'),*(['--clean-outputs'] if args.clean_outputs else [])]


def execute(args,hardware,reserve_run,candidate_override=None,allow_slow_candidate=False):
    if reserve_run is None:raise ValueError('use bench/run_task.py for complete evaluations')
    if (args.candidate is None and candidate_override is None) or args.evaluation_seconds is None:
        raise ValueError('candidate and explicit total evaluation seconds required')
    task=tasks.contract(args.kernelbench_problem)
    base=reserve_run(args.runs_root.resolve(),task['task'])
    for part in ('start','admission','loop'):(base/part).mkdir()
    (base/'loop/report.md').write_text('Candidate evaluation only; no model/search rounds executed.\n')
    selected_cpus=sorted(harness.parse_cores(args.cores))
    nodes=multicore_gates.involved_nodes(set(selected_cpus))
    record=dict(protocol=PROTOCOL,task=task['task'],problem=args.kernelbench_problem,source=task['source'],
        inventory_sha256=task['inventory_sha256'],abi_sha256=task['abi_sha256'],profile_id=hardware['profile_id'],
        cpus=selected_cpus,threads=args.threads,memory_limit_bytes=args.memory_limit_mib*2**20,
        budget=dict(total_seconds=args.evaluation_seconds,command_seconds=args.timeout,samples=args.samples,target_seconds=args.target_seconds,slowdown_allowance=args.slowdown_allowance,execution_floor_seconds=args.execution_floor_seconds,process_overhead_seconds=args.process_overhead_seconds),
        status='pending',cases=[],timing={'candidate_ns':[],'reference_ns':[],'order':[]},
        python_protocol_sha256=tasks.digest(__file__),reference_adapter_sha256=tasks.digest(tasks.__file__),
        native_reference='official scripted unfused forward, checked against eager output/state',paid_calls=0)
    record['correctness_policy']='official_inputs_only'
    if args.threads > 1 and args.check_env_hygiene:
        try:
            record['env_hygiene']=multicore_gates.check_env_hygiene(
                set(selected_cpus),nodes,min_core_idle=args.min_core_idle,
                min_node_free_mib=args.min_node_free_mib)
        except multicore_gates.EnvironmentNoisyError as exc:
            record.update(status='failed', failure={'stage':'env_noisy','reason':str(exc)})
            save(base/'results.json',record)
            (base/'results.jsonl').write_text(json.dumps(record,allow_nan=False)+'\n')
            (base/'report.md').write_text(f"# {task['task']} CPU evaluation\n\nStatus: failed.\n\nEnvironment hygiene gate: {exc}\n")
            raise harness.StageError('env_noisy',str(exc)) from exc
    start=time.monotonic();deadline=start+args.evaluation_seconds
    def limit():
        remaining=deadline-time.monotonic()
        if remaining<=0:raise harness.StageError('evaluation_budget','total evaluation budget exhausted')
        return min(args.timeout,remaining)
    active_stage = 'driver_failure'
    def measured_native(side,*pos,**kw):
        nonlocal active_stage
        active_stage = 'reference_failure' if side == 'reference' else 'candidate'
        return native(side,*pos,**kw)
    def child(phase,case,out,tag,seed,variant='original'):
        nonlocal active_stage
        active_stage = ('resource_blocked' if phase == 'prepare' else
                        'reference_failure' if 'reference' in tag else 'correctness')
        local=argparse.Namespace(**vars(args));local.work_dir=case;local.output_dir=out;local.seed=seed;local.clean_outputs=True;local.variant=variant
        return spawn(worker_command(phase,local),base/'start'/tag,limit(),record['memory_limit_bytes'],args.cores,
                     threads=1,numa_placement=args.numa_placement,nodes=nodes)
    try:
        if 3*task['resources']['single_case_tensor_payload_bytes']+2**30>record['memory_limit_bytes']:
            raise harness.StageError('resource_blocked','conservative case preparation scenario exceeds memory budget')
        driver=verify_driver(args.driver);record['native_driver']=driver
        active_stage = 'compile'
        library=compile_candidate(args.kernelbench_problem,candidate_override or args.candidate,base/'start/candidate',hardware,
                                  limit(),record['memory_limit_bytes'],timeout_for=limit,threads=args.threads,
                                  allow_openmp=(args.threads > 1 or getattr(args, 'topo_mode', 'off') != 'off'))
        record['candidate']=json.loads((library.parent/'candidate.json').read_text())
        # Formal acceptance follows the official get_inputs distribution only.
        # Extra variants remain available through explicit diagnostic stages.
        cases=[('original',1000+7*i) for i in range(5)]+[('original',42)]
        for index,(variant,seed) in enumerate(cases):
            case=base/'start'/f'case_{index:02d}'
            child('prepare',case,base/'start'/f'unused_{index}',f'prepare_{index:02d}',seed,variant)
            metadata=tasks.load_case(case,formal=True)
            if metadata['kind']!=variant:raise ValueError('correctness variant or original geometry changed')
            record['cases'].append(dict(index=index,kind=variant,seed=seed,model_sha256=metadata['model_sha256'],
                manifest_sha256=metadata['native_manifest_sha256'],inputs=metadata['inputs'],state=metadata['state']))
            for side in ('reference','candidate'):
                out=base/'start'/f'correct_{index:02d}_{side}'
                measured_native(side,'correct',case,out,args.driver,library,args.cores,limit(),record['memory_limit_bytes'],args.target_seconds,args.threads,args.numa_placement,nodes)
                child('compare',case,out,f'compare_{index:02d}_{side}',seed)
            if variant=='original' and seed==42:
                if args.threads > 1:
                    try:
                        record['concurrency_gate']=concurrency_gate(
                            case,base/'start',args.driver,library,args.cores,args.threads,
                            limit(),record['memory_limit_bytes'],args.target_seconds,
                            args.numa_placement,nodes,clean_outputs=args.clean_outputs,probe_alt=True)
                    except harness.StageError:
                        raise
                    except Exception as exc:
                        raise harness.StageError('correctness',str(exc)) from exc
                reference_probe=measured_native('reference','probe',case,base/'start/reference_probe',args.driver,library,args.cores,limit(),record['memory_limit_bytes'],args.target_seconds,args.threads,args.numa_placement,nodes)
                child('compare',case,base/'start/reference_probe','compare_reference_probe',seed)
                overhead=max(args.process_overhead_seconds,reference_probe['process']['seconds']-3*reference_probe['ns']/1e9)
                probe_allowance=2*overhead+max(args.execution_floor_seconds,args.slowdown_allowance*reference_probe['ns']/1e9)
                candidate_probe_timeout = limit() if allow_slow_candidate else min(limit(), probe_allowance)
                candidate_probe=measured_native('candidate','probe',case,base/'start/candidate_probe',args.driver,library,args.cores,candidate_probe_timeout,record['memory_limit_bytes'],args.target_seconds,args.threads,args.numa_placement,nodes)
                child('compare',case,base/'start/candidate_probe','compare_candidate_probe',seed)
                record['timing']['probe']={'reference':reference_probe,'candidate':candidate_probe}
                for sample in range(args.samples):
                    order=('candidate','reference') if sample%2==0 else ('reference','candidate')
                    record['timing']['order'].append(list(order))
                    for side in order:
                        measured=(candidate_probe if side=='candidate' else reference_probe)['ns']/1e9
                        allowance=2*overhead+max(args.execution_floor_seconds,args.slowdown_allowance*reference_probe['ns']/1e9,5*measured+args.target_seconds)
                        out=base/'start'/f'sample_{sample:02d}_{side}'
                        sample_timeout = limit() if (allow_slow_candidate and side == 'candidate') else min(limit(), allowance)
                        value=measured_native(side,'sample',case,out,args.driver,library,args.cores,sample_timeout,record['memory_limit_bytes'],args.target_seconds,args.threads,args.numa_placement,nodes)
                        child('compare',case,out,f'check_sample_{sample:02d}_{side}',seed)
                        record['timing'][side+'_ns'].append(value['ns'])
                diagnostic_context={
                    'protocol': 'kernelbench_cpu_native_v1',
                    'task': task['task'], 'problem': args.kernelbench_problem,
                    'case_kind': variant, 'seed': seed, 'profile_id': hardware['profile_id'],
                    'cpus': sorted(harness.parse_cores(args.cores)), 'threads': 1,
                    'driver_sha256': tasks.digest(args.driver) if Path(args.driver).is_file() else None,
                    'abi_sha256': tasks.digest(tasks.ABI),
                }
                remaining=max(0.0,deadline-time.monotonic())
                diagnostic_timeout=max(args.timeout,
                                       8.0*max(reference_probe['ns'],candidate_probe['ns'])/1e9
                                       + args.process_overhead_seconds + 2.0)
                # Six perf subprocesses are needed for two sides x three batches.
                # Keep diagnostics inside the explicit evaluation budget; if the
                # budget is nearly exhausted, preserve an explicit unknown record.
                if remaining >= 3.0 and Path(args.driver).is_file() and Path(library).is_file():
                    diagnostic_timeout=min(diagnostic_timeout,max(.5,(remaining-.5)/6.0))
                    record['perf']={
                        'candidate': profile_native(
                            'candidate',case,base/'start'/'perf_candidate',args.driver,library,
                            args.cores,diagnostic_timeout,diagnostic_context,
                            record['candidate']['source_sha256']),
                        'reference': profile_native(
                            'reference',case,base/'start'/'perf_reference',args.driver,library,
                            args.cores,diagnostic_timeout,diagnostic_context,'pytorch'),
                    }
                    record['perf_comparison']=perf_harness.compare(
                        record['perf']['reference'],record['perf']['candidate'])
                else:
                    reason='diagnostic budget exhausted'
                    if not Path(args.driver).is_file() or not Path(library).is_file():
                        reason='native driver or candidate library unavailable'
                    record['perf']={'status':'unknown','reason':reason}
                    record['perf_comparison']={'status':'unknown','reason':'diagnostics not executed'}
            # Keep contract/seed/script evidence; release large, reproducible raw tensors.
            for file in case.glob('*.bin'):file.unlink()
        candidate=statistics.median(record['timing']['candidate_ns']);reference=statistics.median(record['timing']['reference_ns'])
        record['timing'].update(candidate_median_ns=candidate,reference_median_ns=reference,speedup=reference/candidate)
        record['status']='passed'
        save(base/'admission/state.json',dict(kind='kernelbench_candidate_evaluation',task=task['task'],
             source_sha256=record['candidate']['source_sha256'],result='valid',search_rounds=0))
        save(base/'start/frozen.json',dict(source_sha256=record['candidate']['source_sha256'],problem=args.kernelbench_problem,protocol=PROTOCOL))
    except Exception as exc:
        stage, original_stage = failure_stage(exc, active_stage, deadline-time.monotonic())
        exc.stage = stage
        record.update(status='failed',failure=dict(stage=stage,original_stage=original_stage,reason=str(exc)))
        raise
    finally:
        record['seconds']=time.monotonic()-start
        save(base/'results.json',record)
        (base/'results.jsonl').write_text(json.dumps(record,allow_nan=False)+'\n')
        report=(f"# {task['task']} CPU evaluation\n\nStatus: {record['status']}.\n\n"
            "Correctness: official get_inputs only; five correctness seeds and the timing seed. Extra robustness inputs are separate diagnostics.\n\n"
            "Reference: official unfused ScriptModule, checked against eager output and state. Candidate: shared typed native ABI.\n"
            "Both include output allocation/release and internal scratch; buffer reset, I/O and process setup are outside kernel ns.\n\n")
        if record['status']=='passed':
            report+=f"Native median: reference {reference/1e6:.6f} ms; candidate {candidate/1e6:.6f} ms; speedup {reference/candidate:.4f}.\n"
        else:
            report+=json.dumps(record.get('failure'))+'\n'
        if 'perf' in record:
            if isinstance(record['perf'],dict) and 'candidate' in record['perf']:
                report+=(f"PMU diagnostics: candidate={record['perf']['candidate'].get('status')}; "
                         f"reference={record['perf']['reference'].get('status')}; "
                         f"comparison={record.get('perf_comparison',{}).get('status','unknown')}.\n")
            else:
                report+=f"PMU diagnostics: {record['perf'].get('status','unknown')} ({record['perf'].get('reason','unknown')}).\n"
        (base/'report.md').write_text(report)
        print(str(base),flush=True)
    return base


def main(argv=None,*,reserve_run=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernelbench-problem',type=int,required=True)
    parser.add_argument('--stage',choices=['inspect','build','compile','prepare','reference','candidate','compare','evaluate','architector-request','architector-evaluate','workflow'],default='inspect')
    parser.add_argument('--worker',choices=['prepare','compare'],help=argparse.SUPPRESS)
    parser.add_argument('--work-dir',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--part',choices=['plan','reference','driver','link'])
    parser.add_argument('--candidate',type=Path);parser.add_argument('--library',type=Path);parser.add_argument('--driver',type=Path)
    parser.add_argument('--hw-profile',type=Path,default=ROOT/'profiles/armv8_sve_codex/hw_profile.json')
    parser.add_argument('--cores',default='0');parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--numa-placement',choices=['local','interleave','auto'],default='local')
    parser.add_argument('--allow-smt',action='store_true',default=False)
    parser.add_argument('--check-env-hygiene',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--min-core-idle',type=float,default=.80)
    parser.add_argument('--min-node-free-mib',type=int,default=4096)
    parser.add_argument('--timeout',type=float,default=8.)
    parser.add_argument('--memory-limit-mib',type=int,default=65536)
    parser.add_argument('--variant',choices=['original','robustness'],default='original')
    parser.add_argument('--seed',type=int,default=1000);parser.add_argument('--mode',choices=['correct','probe','sample'],default='correct')
    parser.add_argument('--target-seconds',type=float,default=.05);parser.add_argument('--samples',type=int,default=9)
    parser.add_argument('--evaluation-seconds',type=float)
    parser.add_argument('--opening-book',action='store_true',
                        help='inject the advisory Opening Book into Architector cold-start context')
    from bench.kernelbench import ablation
    ablation.add_arguments(parser)
    parser.add_argument('--round-budget',type=int,default=1)
    parser.add_argument('--remote-harness',action='store_true')
    parser.add_argument('--ssh-host',default='lab317_cnndev@172.16.42.4')
    parser.add_argument('--remote-root',default='/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge')
    parser.add_argument('--slowdown-allowance',type=float,default=50.)
    parser.add_argument('--execution-floor-seconds',type=float,default=.25)
    parser.add_argument('--process-overhead-seconds',type=float,default=2.)
    parser.add_argument('--clean-outputs',action='store_true')
    parser.add_argument('--runs-root',type=Path,default=ROOT/'runs/armv8_sve_codex')
    args=parser.parse_args(argv);tasks.entry(args.kernelbench_problem)
    if args.threads < 1: parser.error('--threads must be positive')
    if args.check_env_hygiene is None: args.check_env_hygiene = args.threads > 1
    if not 0 <= args.min_core_idle <= 1: parser.error('--min-core-idle must be in [0,1]')
    if args.min_node_free_mib < 0: parser.error('--min-node-free-mib must be non-negative')
    if args.worker:return worker(args.worker,args)
    for value in (args.timeout,args.target_seconds,args.slowdown_allowance,args.execution_floor_seconds,args.process_overhead_seconds):
        if not math.isfinite(value) or value<=0:parser.error('time policies must be positive and finite')
    if args.memory_limit_mib<=0 or args.samples<3 or args.samples%2==0:parser.error('positive memory limit and odd samples >=3 required')
    if args.evaluation_seconds is not None and (not math.isfinite(args.evaluation_seconds) or args.evaluation_seconds<=0):parser.error('positive finite evaluation seconds required')
    if args.stage=='inspect':print(json.dumps(tasks.contract(args.kernelbench_problem),indent=2));return
    if args.stage in ('architector-request','architector-evaluate'):
        from bench.kernelbench import kernelbench_architector as architector
        from bench.workflow import role_context
        env = architector.environment(args.kernelbench_problem, args.hw_profile, args.cores)
        if args.stage == 'architector-request':
            print(json.dumps(architector.request(args.kernelbench_problem, env,
                evaluation_seconds=args.evaluation_seconds,
                memory_limit_bytes=args.memory_limit_mib*2**20, cores=args.cores,
                opening_book_enabled=args.opening_book), indent=2))
            return
        if reserve_run is None:
            raise ValueError('architector-evaluate requires the run_task.py entry point')
        if args.evaluation_seconds is None:
            parser.error('architector-evaluate requires --evaluation-seconds')
        provider = role_context.OpenAIResponses()
        return architector.construct(args.kernelbench_problem, env, provider, args, reserve_run)
    if args.stage == 'workflow':
        if reserve_run is None:
            raise ValueError('workflow requires the run_task.py entry point')
        if args.evaluation_seconds is None or args.round_budget < 1:
            parser.error('workflow requires positive --evaluation-seconds and --round-budget')
        from bench.kernelbench import kernelbench_workflow as workflow
        from bench.workflow import role_context
        if args.remote_harness:
            from bench.kernelbench.remote_harness import RemoteHarness
            args.remote_evaluator = RemoteHarness(ssh_host=args.ssh_host,
                                                  remote_root=args.remote_root)
        provider = role_context.OpenAIResponses()
        return workflow.run(args.kernelbench_problem, args, provider, reserve_run)
    hardware=profile(args.hw_profile,args.cores,args.threads,args.allow_smt);memory=args.memory_limit_mib*2**20
    if args.stage=='build':
        if args.work_dir is None or args.part is None:parser.error('build requires work-dir and part')
        if args.part=='plan':return build_plan(args.work_dir.resolve(),hardware)
        return build_part(args.work_dir.resolve(),args.part,args.timeout,memory)
    if args.stage=='compile':return compile_candidate(args.kernelbench_problem,args.candidate,args.output_dir.resolve(),hardware,args.timeout,memory,threads=args.threads)
    if args.stage=='prepare':
        needed=3* tasks.entry(args.kernelbench_problem)['resources']['single_case_tensor_payload_bytes']+2**30
        if needed>memory:raise ValueError('conservative case preparation scenario exceeds memory budget')
        if args.work_dir is None:parser.error('prepare requires work-dir')
        args.work_dir=args.work_dir.resolve();args.output_dir=(args.output_dir or args.work_dir.parent/(args.work_dir.name+'_prepare_log')).resolve()
        return spawn(worker_command('prepare',args),args.output_dir,args.timeout,memory,args.cores)
    if args.stage in ('reference','candidate'):
        if args.work_dir is None or args.output_dir is None or args.driver is None:parser.error('native stage requires case, output and driver')
        case=tasks.load_case(args.work_dir)
        if case['problem']!=args.kernelbench_problem:raise ValueError('prepared task differs from requested problem')
        nodes=multicore_gates.involved_nodes(harness.parse_cores(args.cores))
        if args.threads > 1 and args.check_env_hygiene:
            try:
                hygiene=multicore_gates.check_env_hygiene(harness.parse_cores(args.cores),nodes,
                    min_core_idle=args.min_core_idle,min_node_free_mib=args.min_node_free_mib)
            except multicore_gates.EnvironmentNoisyError as exc:
                raise harness.StageError('env_noisy',str(exc)) from exc
        return native(args.stage,args.mode,args.work_dir,args.output_dir,args.driver,args.library,args.cores,args.timeout,memory,args.target_seconds,args.threads,args.numa_placement,nodes)
    if args.stage=='compare':
        if args.work_dir is None or args.output_dir is None:parser.error('compare requires case and output')
        log=args.output_dir.resolve().parent/(args.output_dir.name+'_compare_log')
        return spawn(worker_command('compare',args),log,args.timeout,memory,args.cores)
    if args.stage=='evaluate':return execute(args,hardware,reserve_run)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f"KernelBench CPU stage failed: {type(exc).__name__}: {exc}",file=sys.stderr)
        raise SystemExit(1)
