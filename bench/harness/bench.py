#!/usr/bin/env python3
"""bench.py — 候选 kernel 的编译 / 正确性 / 计时 / 竞态检测（v1, float32, CPU）

设计要点（对应 02/03 文档的规矩）：
- 编译、计时、正确性计算都在 C 侧（代码生成的 driver），Python 只编排
  —— 排除 Python/ctypes 调用开销污染计时
- 正确性与计时使用不同随机数据（防"记住输入"）；计时时仍输出一份结果做反作弊抽查
- 多 shape 抽查：task 的 VARIANTS（主 variant 5 组随机输入，其余 2 组）
- 竞态检测：--race-threads T 时，线程数 {1,T} × 3 次，同线程数结果须逐位相等，
  跨线程数在容差内
- 计时：自适应 iters（单次测量 ≥50ms）→ warmup 2 → 9 次取中位数
- 钉核：--cores 传给 taskset；线程数经 OMP_NUM_THREADS 控制（默认 1，与基线对齐）

任务文件契约（task 模块需提供，float32）：
  KERNEL_ENTRY : str          kernel 函数名
  PROTOTYPE    : str          完整 C 原型
  ARGS         : [(name, kind)]  kind ∈ {"in","out","scalar"}，顺序与原型一致
  SHAPES       : dict         主 variant 标量值
  VARIANTS     : [dict]       各 variant 标量值 + "label"（缺省为 [SHAPES]）
  FLOPS(s)     : fn           每 variant 的 FLOPs 数
  BYTES(s)     : fn           每 variant 访存字节数
  TOLERANCE    : {"rtol":..,"atol":..}
  get_inputs(rng, s)          -> {in_arg_name: float32 array}
  get_reference(inp, s)       -> {out_arg_name: float32 array}

用法：
  python3 bench.py --task task_gemm.py --candidate cand_naive.c \
      [--hw-profile hw_profile.json] [--cores 0-15] [--race-threads 16]
"""
import argparse
import importlib.util
import json
import os
import re
import statistics
import subprocess

import numpy as np
from bench.harness.diagnostics import compact_error

# 首个 GEMM 起点不依赖 OpenMP；需要 OpenMP 的候选由后续编译配置显式接入。
# 这样在 macOS 自带 clang（通常没有 libomp）上仍可做接口烟测，ARM 目标
# 上的正式编译选项仍由目标画像与后续候选需求决定。
FLAGS = ["-O3", "-march=native", "-D_POSIX_C_SOURCE=200809L"]
N_CORRECT_VARIANT = 5    # 每个 variant 的固定正确性随机组数
N_TIMING_REPS = 9        # 计时重复次数（取中位数）
MEASURE_TARGET_SEC = 0.05
BASE_SEED = 1000
TIMING_SEED = 42         # 计时数据与正确性数据不同源

DRIVER_TEMPLATE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MEASURE_TARGET_SEC {{TARGET}}
#define NREPS {{NREPS}}

{{PROTOTYPE}}

static char path_buf[1024];
static const char* cat(const char* dir, const char* name){
  snprintf(path_buf, sizeof(path_buf), "%s/%s", dir, name); return path_buf;
}
static double now_sec(void){
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  return ts.tv_sec + 1e-9*ts.tv_nsec;
}
static float* load_bin(const char* path, size_t n){
  float* p=(float*)malloc(n*sizeof(float)); if(!p){fprintf(stderr,"oom\n");exit(1);}
  FILE* f=fopen(path,"rb"); if(!f){fprintf(stderr,"missing %s\n",path);exit(1);}
  if(fread(p,sizeof(float),n,f)!=n){fprintf(stderr,"short read %s\n",path);exit(1);}
  fclose(f); return p;
}
static void save_bin(const char* path,const float* p,size_t n){
  FILE* f=fopen(path,"wb"); fwrite(p,sizeof(float),n,f); fclose(f);
}

int main(int argc,char** argv){
  if(argc<4){fprintf(stderr,"usage: bin mode in_dir out_dir\n");return 2;}
  const char* mode=argv[1]; const char* in_dir=argv[2]; const char* out_dir=argv[3];
{{LOAD_CODE}}
  if(strcmp(mode,"correct")==0){
    {{CALL}}
{{SAVE_OUTS}}
  }else if(strcmp(mode,"time")==0){
    double t0=now_sec(); {{CALL}} double single=now_sec()-t0;
    int iters=(int)(MEASURE_TARGET_SEC/single)+1;
    if(iters<1)iters=1; if(iters>1000000)iters=1000000;
    for(int w=0;w<2;w++){ {{CALL}} }
    double times[NREPS];
    for(int r=0;r<NREPS;r++){
      t0=now_sec();
      for(int i=0;i<iters;i++){ {{CALL}} }
      times[r]=(now_sec()-t0)/iters;
    }
    for(int i=1;i<NREPS;i++){double v=times[i];int j=i-1;
      while(j>=0&&times[j]>v){times[j+1]=times[j];j--;}times[j+1]=v;}
    double med=times[NREPS/2];
    {{CALL}}  /* 反作弊抽查：计时后仍输出一份真实结果 */
{{SAVE_OUTS}}
    printf("BENCH_RESULT ns_per_iter=%.1f iters=%d\n", med*1e9, iters);
  }else if(strcmp(mode,"sample")==0){
    /* One adaptive sample for the unified runner's alternating measurements. */
    {{CALL}}
    double t0=now_sec(); {{CALL}} double single=now_sec()-t0;
    int iters=(int)(MEASURE_TARGET_SEC/(single > 1e-12 ? single : 1e-12))+1;
    if(iters<1)iters=1; if(iters>1000000)iters=1000000;
    for(int w=0;w<2;w++){ for(int i=0;i<iters;i++){ {{CALL}} } }
    t0=now_sec(); for(int i=0;i<iters;i++){ {{CALL}} }
    double elapsed=now_sec()-t0;
    {{CALL}}
{{SAVE_OUTS}}
    printf("BENCH_SAMPLE ns_per_iter=%.1f iters=%d\n", elapsed*1e9/iters, iters);
  }else{fprintf(stderr,"bad mode\n");return 2;}
  return 0;
}
"""


def load_task(path):
    spec = importlib.util.spec_from_file_location("task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                          env=merged_env)


def build_driver(task, variant, in_specs, out_specs):
    """in_specs/out_specs: [(name, nelem)]；标量值来自 variant dict"""
    scalar_lines = [f"  const int {n} = {variant[n]};"
                    for (n, k) in task.ARGS if k == "scalar"]
    load_lines = [f'  float* {n} = load_bin(cat(in_dir, "{n}.bin"), {ne});'
                  for (n, ne) in in_specs]
    malloc_lines = [f'  float* {n} = (float*)malloc({ne}*sizeof(float));'
                    for (n, ne) in out_specs]
    call = f"{task.KERNEL_ENTRY}({', '.join(n for n, _ in task.ARGS)});"
    save = "\n".join(f'  save_bin(cat(out_dir, "{n}.bin"), {n}, {ne});'
                     for (n, ne) in out_specs)
    code = (DRIVER_TEMPLATE
            .replace("{{PROTOTYPE}}", task.PROTOTYPE.rstrip() + ";")
            .replace("{{TARGET}}", str(MEASURE_TARGET_SEC))
            .replace("{{NREPS}}", str(N_TIMING_REPS))
            .replace("{{LOAD_CODE}}",
                     "\n".join(scalar_lines + load_lines + malloc_lines))
            .replace("{{CALL}}", call)
            .replace("{{SAVE_OUTS}}", save))
    return code


def compare(out, ref, tol):
    return bool(np.allclose(out, ref, rtol=tol["rtol"], atol=tol["atol"]))


def main():
    ap = argparse.ArgumentParser(description="编译+正确性+计时+竞态检测")
    ap.add_argument("--task", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--hw-profile", default="profiles/hw_profile.json")
    ap.add_argument("--cores", default=None, help="taskset 钉核，如 0-15")
    ap.add_argument("--race-threads", type=int, default=None,
                    help="启用竞态检测，T 为候选最大线程数")
    ap.add_argument("--out", default=None, help="结果 JSON 输出路径")
    ap.add_argument("--work-dir", default=None,
                    help="中间文件目录；默认 runs/<task>/<candidate>")
    args = ap.parse_args()

    task = load_task(args.task)
    cand_path = os.path.abspath(args.candidate)
    cand_name = os.path.splitext(os.path.basename(cand_path))[0]
    task_id = os.path.splitext(os.path.basename(args.task))[0]
    work = args.work_dir or os.path.join("runs", task_id, cand_name)
    os.makedirs(work, exist_ok=True)

    hw = {}
    for p in (args.hw_profile, os.path.join(os.path.dirname(__file__),
                                            "../../example_hw_profile.json")):
        if p and os.path.exists(p):
            hw = json.load(open(p))
            break
    peak_gflops = hw.get("calibration", {}).get("measured_gflops_blas")

    variants = list(getattr(task, "VARIANTS", [task.SHAPES]))
    result = {"task": task_id, "candidate": cand_name, "variants": []}
    ok_all = True

    for vi, variant in enumerate(variants):
        label = variant.get("label", f"v{vi}")
        vres = {"label": label, "correct": False}
        n_groups = N_CORRECT_VARIANT
        vdir = os.path.join(work, f"variant_{label}")
        os.makedirs(vdir, exist_ok=True)

        # ---- 输入与参考输出（正确性组 + 计时组，数据不同源） ----
        in_specs = out_specs = None
        group_dirs = []
        for g in range(n_groups):
            rng = np.random.default_rng(BASE_SEED + vi * 100 + g * 7)
            inp = task.get_inputs(rng, variant)
            ref = task.get_reference(inp, variant)
            if in_specs is None:
                in_specs = [(n, inp[n].size) for (n, k) in task.ARGS if k == "in"]
                out_specs = [(n, np.asarray(ref[n]).size)
                             for (n, k) in task.ARGS if k == "out"]
            gdir = os.path.join(vdir, f"io_g{g}")
            os.makedirs(gdir, exist_ok=True)
            for n, _ in in_specs:
                np.ascontiguousarray(inp[n], dtype=np.float32).tofile(
                    os.path.join(gdir, f"{n}.bin"))
            group_dirs.append((gdir, ref))

        rng = np.random.default_rng(TIMING_SEED)
        inp_t = task.get_inputs(rng, variant)
        ref_t = task.get_reference(inp_t, variant)
        tdir = os.path.join(vdir, "io_t")
        os.makedirs(tdir, exist_ok=True)
        for n, _ in in_specs:
            np.ascontiguousarray(inp_t[n], dtype=np.float32).tofile(
                os.path.join(tdir, f"{n}.bin"))

        # ---- 代码生成 + 编译 ----
        driver = build_driver(task, variant, in_specs, out_specs)
        driver_path = os.path.join(vdir, "gen_driver.c")
        with open(driver_path, "w") as f:
            f.write(driver)
        flags = [f for f in FLAGS
                 if not (f == "-march=native"
                         and hw.get("toolchain", {}).get("march_native_ok") is False)]
        bin_path = os.path.join(vdir, "kernel_bin")
        comp = run_cmd(f"gcc {' '.join(flags)} -std=c11 {cand_path} "
                       f"{driver_path} -o {bin_path} -lm")
        if comp.returncode != 0:
            vres["compile_error"] = compact_error(comp.stderr)
            result["variants"].append(vres)
            ok_all = False
            continue

        prefix = f"taskset -c {args.cores}" if args.cores else ""

        # ---- 正确性 ----
        all_ok = True
        for g, (gdir, ref) in enumerate(group_dirs):
            r = run_cmd(f"{prefix} {bin_path} correct {gdir} {gdir}",
                        env={"OMP_NUM_THREADS": "1"}).returncode
            if r != 0:
                vres["runtime_error"] = "correct 模式运行失败"
                all_ok = False
                break
            for n, _ in out_specs:
                out = np.fromfile(os.path.join(gdir, f"{n}.bin"), dtype=np.float32)
                refn = np.asarray(ref[n], dtype=np.float32).ravel()
                if not compare(out, refn, task.TOLERANCE):
                    all_ok = False
                    vres["mismatch"] = {"arg": n, "group": g,
                                        "max_abs_err":
                                        float(np.max(np.abs(out - refn)))}
                    break
            if not all_ok:
                break
        vres["correct"] = all_ok
        ok_all &= all_ok

        # ---- 竞态检测（可选） ----
        if args.race_threads and all_ok:
            gdir, _ = group_dirs[0]
            runs_out = {1: [], args.race_threads: []}
            race_ok = True
            for t in (1, args.race_threads):
                for _ in range(3):
                    r = run_cmd(f"{prefix} {bin_path} correct {gdir} {gdir}",
                                env={"OMP_NUM_THREADS": str(t)})
                    if r.returncode != 0:
                        race_ok = False
                        break
                    runs_out[t].append({n: np.fromfile(
                        os.path.join(gdir, f"{n}.bin"), dtype=np.float32)
                        for n, _ in out_specs})
            if race_ok:
                for t, lst in runs_out.items():
                    if not all(np.array_equal(lst[0][n], b[n])
                               for b in lst[1:] for n in lst[0]):
                        race_ok = False
                        vres["race"] = f"同线程数 t={t} 结果不确定 → 竞态"
                if race_ok and not all(
                        compare(runs_out[1][0][n], runs_out[args.race_threads][0][n],
                                task.TOLERANCE) for n, _ in out_specs):
                    race_ok = False
                    vres["race"] = "跨线程数结果超容差"
            vres["race_ok"] = race_ok
            ok_all &= race_ok

        # ---- 计时 ----
        if all_ok:
            r = run_cmd(f"{prefix} {bin_path} time {tdir} {tdir}",
                        env={"OMP_NUM_THREADS": "1"})
            m = re.search(r"BENCH_RESULT ns_per_iter=([\d.]+)", r.stdout)
            if not m:
                vres["time_error"] = compact_error(r.stderr or r.stdout)
            else:
                ns = float(m.group(1))
                gflops = task.FLOPS(variant) / (ns * 1e-9) / 1e9
                gbps = task.BYTES(variant) / (ns * 1e-9) / 1e9
                vres.update({"ns_per_iter": ns, "gflops": round(gflops, 2),
                             "gbps": round(gbps, 2)})
                if peak_gflops:
                    vres["roofline_ratio"] = round(gflops / peak_gflops, 4)
                # 反作弊抽查：计时模式的输出必须与参考一致
                cheat_ok = all(compare(
                    np.fromfile(os.path.join(tdir, f"{n}.bin"), dtype=np.float32),
                    np.asarray(ref_t[n], dtype=np.float32).ravel(),
                    task.TOLERANCE) for n, _ in out_specs)
                vres["anticheat_ok"] = cheat_ok
                ok_all &= cheat_ok

        result["variants"].append(vres)

    result["all_ok"] = ok_all
    out_path = args.out or os.path.join("runs", task_id, f"{cand_name}_result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
