#!/usr/bin/env python3
"""
hw_probe.py — 硬件画像采集 + 性能标定（每台机器只跑一次，输出 hw_profile.json）

产出两类信息：
  1. 静态画像：CPU 拓扑 / 缓存层级 / ISA / NUMA / 编译环境
  2. 性能标定：实测可达带宽（stream triad）+ 实测峰值 GFLOPS（BLAS matmul）
     —— 归一化指标的分母必须用这里的实测值，不用理论值

用法: python3 hw_probe.py -o hw_profile.json
"""
import argparse
import json
import math
import os
import re
import subprocess
import time


def run(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def parse_lscpu():
    out = run("lscpu")
    d = {}
    def grab(key):
        m = re.search(rf"^{re.escape(key)}:\s*(.+)$", out, re.M)
        return m.group(1).strip() if m else None
    d["model_name"] = grab("Model name")
    d["architecture"] = grab("Architecture")
    d["cpu_count_logical"] = grab("CPU(s)")
    d["sockets"] = grab("Socket(s)")
    d["cores_per_socket"] = grab("Core(s) per socket")
    d["threads_per_core"] = grab("Thread(s) per core")
    d["numa_nodes"] = grab("NUMA node(s)")
    d["base_mhz"] = grab("CPU MHz")
    d["max_mhz"] = grab("CPU max MHz")
    d["numa_cpu_list"] = grab("NUMA node0 CPU(s)")
    # 缓存：优先 lscpu，失败走 sysfs
    caches = {}
    for m in re.finditer(r"L(\d)([di]):\s+(.+?)\s+\(", out):
        caches[f"L{m.group(1)}{m.group(2)}"] = m.group(3).strip()
    if not caches:
        for idx in range(6):
            base = f"/sys/devices/system/cpu/cpu0/cache/index{idx}"
            try:
                with open(f"{base}/type") as f:
                    t = f.read().strip()          # Data / Instruction / Unified
                with open(f"{base}/size") as f:
                    sz = f.read().strip()
                with open(f"{base}/coherency_line_size") as f:
                    line = f.read().strip()
                key = {"Data": "L1d", "Instruction": "L1i", "Unified": f"L{idx}"}
                level = ""
                with open(f"{base}/level") as f:
                    level = f.read().strip()
                key = f"L{level}" + ("" if t == "Unified" else ("d" if t == "Data" else "i"))
                caches[key] = f"{sz} (line {line}B)"
            except OSError:
                continue
    d["caches"] = caches
    if not d.get("max_mhz") or not d.get("base_mhz"):
        try:
            with open("/proc/cpuinfo") as f:
                mhzs = [float(m) for m in re.findall(r"cpu MHz\s*:\s*([\d.]+)", f.read())]
            if mhzs:
                d["base_mhz"] = d.get("base_mhz") or f"{min(mhzs):.0f}"
                d["max_mhz"] = d.get("max_mhz") or f"{max(mhzs):.0f}"
        except (OSError, ValueError):
            pass
    # ISA 关键 flag
    flags_line = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    flags_line = line
                    break
    except OSError:
        pass
    wanted = ["avx2", "avx512f", "avx512_vnni", "fma", "bf16", "amx_bf16",
              "avx_vnni", "sse4_2", "aes"]
    flags = {w: (w in flags_line) for w in wanted}
    d["isa"] = flags
    d["vec_width_fp32"] = 16 if flags["avx512f"] else (8 if flags["avx2"] else 4)
    return d


def theoretical_peak_gflops(probe):
    try:
        cores = int(probe.get("cores_per_socket") or 1) * int(probe.get("sockets") or 1)
        freq_ghz = float((probe.get("max_mhz") or "0").replace(",", "")) / 1000 or \
                   float((probe.get("base_mhz") or "0").replace(",", "")) / 1000
    except (ValueError, TypeError):
        return None
    width = probe.get("vec_width_fp32", 8)
    # 每核每周期 2 条 FMA 端口（服务器 CPU 典型值），每条 FMA = 2 FLOP
    return round(cores * freq_ghz * width * 2 * 2, 1)


def measure_bandwidth_gbps(n=32 * 1024 * 1024, iters=10, trials=5):
    """stream triad: c = a + s*b，每次迭代读 2 写 1 个 fp32 数组"""
    import numpy as np
    a = np.ones(n, dtype=np.float32)
    b = np.ones(n, dtype=np.float32)
    c = np.empty(n, dtype=np.float32)
    best = 0.0
    for _ in range(trials):
        c[:] = 0
        t0 = time.perf_counter()
        for _ in range(iters):
            np.add(a, b, out=c)      # 读 2 写 1
            c *= 1.0000001           # 防优化
        dt = time.perf_counter() - t0
        gbps = 3 * n * 4 * iters / dt / 1e9
        best = max(best, gbps)
    return round(best, 1)


def measure_gflops_blas(m=2048, trials=5):
    """大矩阵乘（BLAS 多线程）作为『可达峰值』参考"""
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.standard_normal((m, m), dtype=np.float32)
    b = rng.standard_normal((m, m), dtype=np.float32)
    best = 0.0
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(3):
            c = a @ b
        dt = (time.perf_counter() - t0) / 3
        gflops = 2 * m * m * m / dt / 1e9
        best = max(best, gflops)
    return round(best, 1)


def check_toolchain():
    out = run("gcc --version")
    gcc_ver = (out.splitlines() or ["unknown"])[0]
    native_ok = "-march=native" in run(
        'echo "int main(){return 0;}" | gcc -O2 -march=native -x c - -o /tmp/_t 2>&1'
    ) is False or "error" not in run(
        'echo "int main(){return 0;}" | gcc -O2 -march=native -x c - -o /tmp/_t 2>&1'
    )
    omp_ok = "error" not in run(
        'echo "int main(){return 0;}" | gcc -O2 -fopenmp -x c - -o /tmp/_t2 2>&1'
    )
    return {"gcc": gcc_ver, "march_native_ok": bool(native_ok), "openmp_ok": omp_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="hw_profile.json")
    ap.add_argument("--skip-calibration", action="store_true",
                    help="跳过带宽/FLOPS 实测（约需 30-60 秒）")
    args = ap.parse_args()

    probe = parse_lscpu()
    probe["toolchain"] = check_toolchain()
    probe["theoretical_peak_gflops"] = theoretical_peak_gflops(probe)

    if not args.skip_calibration:
        try:
            probe["calibration"] = {
                "measured_bandwidth_GBps": measure_bandwidth_gbps(),
                "measured_gflops_blas": measure_gflops_blas(),
                "note": "分母请用实测值；机器负载/频率策略变化后建议重测",
            }
        except Exception as e:
            probe["calibration"] = {"error": str(e)}

    probe["_meta"] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "hostname": os.uname().nodename}
    with open(args.out, "w") as f:
        json.dump(probe, f, indent=2, ensure_ascii=False)
    print(json.dumps(probe, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
