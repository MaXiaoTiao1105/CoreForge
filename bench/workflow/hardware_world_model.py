"""JSON-based hardware predictions and residual auditing, without model or tool calls.

The outer contract dispatches by op_family. The GEMM adapter includes the frozen
Batch 4 cost equations for reproducible replay; their assumptions are reported
explicitly. Candidate admission, execution and round accounting remain in Harness.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import statistics
from types import SimpleNamespace


class _GemmCostModel:
    def __init__(self, probes: dict, cold_probe: dict | None = None):
        self.probes = probes
        self.cold_b_gbps = cold_probe["probe4b_cold_matrix_gbps"] if cold_probe else None
        self.vl = int(probes["svcntw"])
        self.peak_fma_gflops = max(probes["probe1_sve_fma_gflops"].values())

        # Parse Probe 3 cache BW ladder into sorted (bytes, gbps)
        self.bw_ladder: list[tuple[int, float]] = []
        for k, v in probes["probe3_cache_bw_gbps"].items():
            kb = int(k.replace("KiB", ""))
            self.bw_ladder.append((kb * 1024, float(v)))
        self.bw_ladder.sort()
        self.dram_bw_gbps = self.bw_ladder[-1][1]
        self.l1_bw_gbps = max(v for b, v in self.bw_ladder if b <= 65536)

        # Parse Probe 2 microkernel L1 ceilings
        self.mk_gflops = probes["probe2_microkernel_l1_gflops"]
        # Parse Probe 4A multi-row A stride latency (ns/k)
        self.a_stride_ns = probes["probe4a_multirow_a_ns_per_k"]
        # Parse Probe 4B unpacked B-strip BW (GB/s)
        self.b_strip_gbps = probes["probe4b_bstrip_gbps"]

    def interp_seq_bw_gbps(self, working_set_bytes: float) -> float:
        ws = max(1.0, float(working_set_bytes))
        if ws <= self.bw_ladder[0][0]:
            return self.bw_ladder[0][1]
        if ws >= self.bw_ladder[-1][0]:
            return self.bw_ladder[-1][1]
        for (b0, v0), (b1, v1) in zip(self.bw_ladder, self.bw_ladder[1:]):
            if b0 <= ws <= b1:
                t = (math.log2(ws) - math.log2(b0)) / (math.log2(b1) - math.log2(b0))
                return v0 + t * (v1 - v0)
        return self.dram_bw_gbps

    def _is_power_of_two_multiple(self, stride_bytes: int, base: int = 16384) -> bool:
        return stride_bytes >= base and (stride_bytes % base == 0)

    def lookup_a_excess_ns_per_k(self, stride_bytes: int, mr: int) -> float:
        """Excess stall per k step from Probe 4A for simultaneous MR-row strided A reads."""
        mr_key = "MR4" if mr <= 4 else ("MR6" if mr <= 6 else "MR8")
        base_ns = self.a_stride_ns["256B"][mr_key]
        if stride_bytes <= 256:
            return 0.0
        # Check exact 16 KiB way-aliasing condition discovered by Probe 4A (64 KiB 4-way L1D)
        if self._is_power_of_two_multiple(stride_bytes, 16384):
            meas = self.a_stride_ns["32KiB"][mr_key]
            return max(0.0, meas - base_ns)
        # Non-power-of-two stride: Probe 4A shows near-zero aliasing
        if stride_bytes >= 8192:
            meas = self.a_stride_ns["16KiB_plus_256B"][mr_key]
            return max(0.0, meas - base_ns)
        return 0.0

    def lookup_b_strip_bw_gbps(self, stride_bytes: int, kc: int, b_total_bytes: float) -> float:
        """Effective useful GB/s for unpacked strided B reads from Probe 4B + cache-capacity decay."""
        kc_key = "kc128" if kc <= 160 else "kc256"
        if stride_bytes <= 128:
            bw = self.b_strip_gbps["96B_packed"][kc_key]
        elif stride_bytes <= 256:
            bw = self.b_strip_gbps["256B"][kc_key]
        elif stride_bytes <= 1024:
            bw = self.b_strip_gbps["1KiB"][kc_key]
        elif stride_bytes <= 4096:
            bw = self.b_strip_gbps["4KiB"][kc_key]
        elif stride_bytes <= 8192:
            bw = self.b_strip_gbps["8KiB"][kc_key]
        elif stride_bytes <= 16384:
            if stride_bytes % 4096 == 0:
                bw = self.b_strip_gbps["16KiB"][kc_key]
            else:
                bw = self.b_strip_gbps["16KiB_plus_256B"][kc_key]
        else:
            bw = self.b_strip_gbps["32KiB"][kc_key]
        # Probe 4B measures a single hot B-strip in L2/L3; when full B exceeds L3 (>16 MiB)
        # and each row-tile re-scans a 16 KiB-strided strip of size kc*stride_bytes, scale by
        # L3/DRAM vs L2 ratio from Probe 3.
        strip_span = kc * stride_bytes
        if stride_bytes >= 4096 and strip_span >= 2 * 1024 * 1024:
            # 16 KiB stride wastes 128B/64B cache lines + TLB misses across 4 KiB pages
            # Scale proportionally by Probe 3 bandwidth drop at the strip working set
            scale = self.interp_seq_bw_gbps(min(b_total_bytes, strip_span)) / self.interp_seq_bw_gbps(256 * 1024)
            bw *= scale
        return max(1.0, bw)

    def lookup_microkernel_gflops(self, mr: int, nr_vl: int, unroll_k: int) -> float:
        key = f"{mr}x{nr_vl}VL_u{unroll_k}"
        if key in self.mk_gflops:
            return float(self.mk_gflops[key])
        base_key = f"{mr}x{nr_vl}VL_u1"
        if base_key in self.mk_gflops:
            return float(self.mk_gflops[base_key])
        return self.peak_fma_gflops * 0.5

    # ------------------------------------------------------------------
    # MODEL V0: Naive Textbook Roofline + Sequential Cache BW (Probes 1 & 3 ONLY)
    # ------------------------------------------------------------------
    def predict_v0(self, s: KernelSpec) -> dict:
        flops = 2.0 * s.M * s.K * s.N
        nr = s.NR_VL * self.vl
        t_compute = flops / (self.peak_fma_gflops * 1e9)

        # Working sets (naive: ignores stride aliasing, register pressure, microkernel geometry)
        mc_eff = min(s.M, s.MC)
        kc_eff = min(s.K, s.KC)
        nc_eff = min(s.N, s.NC)
        ws_b = (kc_eff * nc_eff * 4.0) if s.pack_b else (kc_eff * s.N * 4.0)
        ws_a = (mc_eff * kc_eff * 4.0) if s.pack_a else (mc_eff * s.K * 4.0)
        ws_c = s.M * s.N * 4.0

        m_tiles = math.ceil(s.M / s.MR)
        n_tiles = math.ceil(s.N / nr)
        k_blocks = math.ceil(s.K / s.KC)
        m_blocks = math.ceil(s.M / s.MC)

        bytes_b_stream = m_tiles * s.K * s.N * 4.0
        bytes_a_stream = n_tiles * s.M * s.K * 4.0
        bytes_c_rmw = 2.0 * k_blocks * s.M * s.N * 4.0

        t_mem = (
            bytes_b_stream / (self.interp_seq_bw_gbps(ws_b) * 1e9)
            + bytes_a_stream / (self.interp_seq_bw_gbps(ws_a) * 1e9)
            + bytes_c_rmw / (self.interp_seq_bw_gbps(ws_c) * 1e9)
        )
        bytes_pack = 0.0
        if s.pack_b:
            bytes_pack += 2.0 * m_blocks * s.K * s.N * 4.0
        if s.pack_a:
            bytes_pack += 2.0 * s.M * s.K * 4.0
        t_pack = bytes_pack / (self.dram_bw_gbps * 1e9)

        pred_s = max(t_compute, t_mem) + t_pack
        return {
            "pred_s": pred_s,
            "pred_gflops": (flops / pred_s / 1e9) if pred_s > 0 else 0.0,
            "t_compute": t_compute,
            "t_mem": t_mem,
            "t_pack": t_pack,
        }

    def lookup_b_cold_bw_gbps(self, N: int, kc: int, nr_vl: int) -> float:
        """Residual-triggered Probe 4B-cold: real cold-matrix strided B bandwidth vs N, kc, nr_vl."""
        vkey = f"{'2vl' if nr_vl <= 2 else '3vl'}_{'kc128' if kc <= 160 else 'kc256'}"
        pts = [(64, self.cold_b_gbps["N64"][vkey]),
               (256, self.cold_b_gbps["N256"][vkey]),
               (1024, self.cold_b_gbps["N1024"][vkey]),
               (4096, self.cold_b_gbps["N4096"][vkey])]
        if N <= pts[0][0]:
            return float(pts[0][1])
        if N >= pts[-1][0]:
            return float(pts[-1][1])
        for (n0, b0), (n1, b1) in zip(pts, pts[1:]):
            if n0 <= N <= n1:
                t = (math.log2(N) - math.log2(n0)) / (math.log2(n1) - math.log2(n0))
                return float(b0 + t * (b1 - b0))
        return float(pts[-1][1])

    # ------------------------------------------------------------------
    # MODEL V1 / V2: Residual-Refined Physics Model (Probes 1-4 [+ 4B-cold for V2], ZERO per-kernel fitting!)
    # ------------------------------------------------------------------
    def predict_v1(self, s: KernelSpec, *, use_cold_b: bool = False) -> dict:
        flops = 2.0 * s.M * s.K * s.N
        nr = s.NR_VL * self.vl
        mc_eff = min(s.M, s.MC)
        kc_eff = min(s.K, s.KC)
        nc_eff = min(s.N, s.NC)
        m_tiles = math.ceil(s.M / s.MR)
        n_tiles = math.ceil(s.N / nr)
        k_blocks = math.ceil(s.K / s.KC)
        m_blocks = math.ceil(s.M / s.MC)

        # 1. Microkernel sustained L1 compute ceiling (directly from Probe 2!)
        g_mk = self.lookup_microkernel_gflops(s.MR, s.NR_VL, s.unroll_k)
        # Edge/odd-tail predicate overhead when M or N not divisible by MR/NR
        m_pad = m_tiles * s.MR
        n_pad = n_tiles * nr
        pad_ratio = (m_pad * n_pad) / max(1.0, float(s.M * s.N))
        t_mk = (flops * pad_ratio) / (g_mk * 1e9)

        # 2. A-matrix fetch & multi-row L1 set-aliasing penalty (directly from Probe 4A!)
        if s.pack_a:
            t_a_alias = 0.0
            # Packing A cost: read A + write packa
            if s.layout == "km":
                # Contiguous along M -> 1-vector SVE pack!
                a_pack_bw = self.interp_seq_bw_gbps(s.M * s.K * 4.0)
                t_pack_a = (2.0 * s.M * s.K * 4.0) / (a_pack_bw * 1e9)
            else:
                # Strided transpose pack along K (reading MR rows at stride K*4B)
                stride_a_bytes = s.K * 4
                ns_per_k = self.a_stride_ns["32KiB" if self._is_power_of_two_multiple(stride_a_bytes, 16384) else "16KiB_plus_256B"][
                    "MR4" if s.MR <= 4 else ("MR6" if s.MR <= 6 else "MR8")
                ]
                # Packing visits M/MR row-tiles once across K (NOT repeated N/NR times!)
                t_pack_a = (m_tiles * s.K * ns_per_k * 1e-9) + (s.M * s.K * 4.0) / (self.dram_bw_gbps * 1e9)
        else:
            t_pack_a = 0.0
            if s.layout == "km":
                # A[k, m0..m0+7] is contiguous along M, but consecutive k steps stride by M*4B!
                # Check 4-way L1/TLB stride penalty along k for 1 contiguous 32B vector
                stride_k_bytes = s.M * 4
                if self._is_power_of_two_multiple(stride_k_bytes, 8192):
                    # Single-vector strided stream excess from Probe 4B ratio (96B vs 8KiB/16KiB)
                    bw_packed = self.b_strip_gbps["96B_packed"]["kc128"]
                    bw_strided = self.b_strip_gbps["8KiB" if stride_k_bytes == 8192 else "16KiB"]["kc128"]
                    a_bytes = n_tiles * s.M * s.K * 4.0
                    t_a_alias = a_bytes * (1.0 / (bw_strided * 1e9) - 1.0 / (bw_packed * 1e9))
                else:
                    t_a_alias = 0.0
            else:
                # Standard A[M, K] unpacked: simultaneous MR-row strided reads inside microkernel!
                stride_a_bytes = s.K * 4
                excess_ns = self.lookup_a_excess_ns_per_k(stride_a_bytes, s.MR)
                # Total microkernel k-steps = m_tiles * n_tiles * K;
                # Out-of-order core overlaps load latency with FMA up to the FMA issue window;
                # excess L1 conflict misses stall the inner loop proportionally to cache-line refills
                # (1 cache line = 16 floats, but under 8-way->4-way thrashing every step misses L1!).
                # Use the exact ratio of excess_ns to (MR*NR_VL / 2 FMA cycles = ~4 ns for 8x3)
                # i.e. load stalls beyond L1 hit time add to microkernel time:
                t_a_alias = (m_tiles * n_tiles * s.K) * (excess_ns * 1e-9)

        # 3. B-matrix streaming & packing cost (directly from Probe 3 + Probe 4B!)
        bytes_b_stream = m_tiles * s.K * s.N * 4.0
        b_total_bytes = s.K * s.N * 4.0
        if s.pack_b:
            packb_bytes = kc_eff * nc_eff * 4.0
            packa_active = (mc_eff * kc_eff * 4.0) if s.pack_a else 0.0
            # Effective working set competing in L2 during inner (t, g) loop:
            # packb + active A strip (MR*kc*4) + C rows touched in L2
            ws_inner = packb_bytes + min(packa_active, 256 * 1024)
            bw_b_eff = self.interp_seq_bw_gbps(ws_inner)
            bw_l1_ref = self.l1_bw_gbps
            # Excess B-streaming cost when packb drops out of L1/L2 bandwidth
            t_b_excess = bytes_b_stream * max(0.0, 1.0 / (bw_b_eff * 1e9) - 1.0 / (bw_l1_ref * 1e9))
            # Packing B happens m_blocks times! (Huge penalty when MC is small, like 100_P MC=128!)
            # Source B reads are strided across N*4B when packing g-panels
            b_src_bw = self.interp_seq_bw_gbps(b_total_bytes)
            t_pack_b = m_blocks * (b_total_bytes / (b_src_bw * 1e9) + b_total_bytes / (self.interp_seq_bw_gbps(packb_bytes) * 1e9))
        else:
            t_pack_b = 0.0
            if use_cold_b and self.cold_b_gbps is not None:
                bw_b_unpacked = self.lookup_b_cold_bw_gbps(s.N, kc_eff, s.NR_VL)
            else:
                stride_b_bytes = s.N * 4
                bw_b_unpacked = self.lookup_b_strip_bw_gbps(stride_b_bytes, kc_eff, b_total_bytes)
            t_b_stream = bytes_b_stream / (bw_b_unpacked * 1e9)
            t_b_excess = max(0.0, t_b_stream - bytes_b_stream / (self.l1_bw_gbps * 1e9))

        # 4. Output C read-modify-write traffic (directly from Probe 3!)
        # In kij loop order, C[M, N] is visited k_blocks times; in mkn order, C[mb, N] is visited k_blocks times.
        c_ws = (s.M * s.N * 4.0) if s.loop_order == "kij" else (mc_eff * s.N * 4.0)
        bytes_c_rmw = 2.0 * k_blocks * s.M * s.N * 4.0
        t_c_rmw = bytes_c_rmw / (self.interp_seq_bw_gbps(c_ws) * 1e9)

        # Combine compute pipeline + memory/aliasing stalls (smooth hardware overlap via L2-norm / bottleneck)
        # Compute + non-overlapped stalls: in-core FMA and memory stalls overlap partially, while pack & C-RMW
        # occur outside the hot k-loop.
        t_stall = t_a_alias + t_b_excess
        # When stalls dominate (unpacked B or severe L1 aliasing), memory bounds execution;
        # when compute dominates, moderate stalls partially hide behind FMA.
        t_core = math.sqrt(t_mk * t_mk + t_stall * t_stall) if (s.pack_b and s.pack_a) else (
            max(t_mk, t_stall) + 0.35 * min(t_mk, t_stall)
        )
        pred_s = t_core + t_pack_a + t_pack_b + t_c_rmw
        return {
            "pred_s": pred_s,
            "pred_gflops": (flops / pred_s / 1e9) if pred_s > 0 else 0.0,
            "t_mk": round(t_mk, 5),
            "t_a_alias": round(t_a_alias, 5),
            "t_b_excess": round(t_b_excess, 5),
            "t_pack_a": round(t_pack_a, 5),
            "t_pack_b": round(t_pack_b, 5),
            "t_c_rmw": round(t_c_rmw, 5),
        }


def digest(value):
    """Hash canonical JSON, rejecting NaN and infinity rather than hiding them."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _seal(value):
    value = deepcopy(value)
    value["sha256"] = digest(value)
    return value


def _check_seal(value):
    if value.get("sha256") != digest({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError("JSON content differs from its frozen SHA-256")


def _positive(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    if integer and type(value) is not int:
        raise ValueError(f"{name} must be a fixed integer")
    return value


def snapshot(environment, families, *, parent_sha256=None, evidence=()):
    """Create an immutable-by-identity model; each caller owns its JSON copy."""
    if not isinstance(environment, dict) or not environment:
        raise ValueError("a measured environment identity is required")
    if not isinstance(families, dict):
        raise ValueError("families must be an op_family mapping")
    return _seal({"schema_version": 1, "environment": environment, "families": families,
                  "parent_sha256": parent_sha256, "evidence": list(evidence)})


def _missing(mechanism, **scope):
    return {"mechanism": mechanism, "scope": scope}


def _validate_probes(value):
    if isinstance(value, dict):
        for key, child in value.items():
            _validate_probes(child)
    elif isinstance(value, (int, float)):
        _positive(value, "probe value")
    else:
        raise ValueError("probe tables must contain positive numeric measurements")


def _gemm_spec(task, design):
    workload, impl = task["workload"], design["implementation"]
    if task.get("dtype") != "float32":
        return None, [_missing("dtype", dtype=task.get("dtype"))]
    if workload.get("B_layout", "kn") != "kn":
        return None, [_missing("transposed_b_access", layout=workload["B_layout"])]
    shape = {key: _positive(workload[key], key, integer=True) for key in ("M", "K", "N")}
    layout = workload.get("A_layout", "mk")
    if layout not in ("mk", "km"):
        return None, [_missing("input_layout", layout=layout)]
    geometry = {key: _positive(impl["microkernel"].get(key, 1 if key == "unroll_k" else None), key, integer=True)
                for key in ("MR", "NR_VL", "unroll_k")}
    tiles = {key: _positive(impl["tiling"][key], key, integer=True) for key in ("MC", "KC", "NC")}
    order = impl["loop_order"]
    if sorted(order) != ["k0", "m0", "n0"]:
        raise ValueError("GEMM loop_order must be a permutation of k0, m0, n0")
    if impl.get("isa_path", "sve_fp32_fmla") != "sve_fp32_fmla":
        return None, [_missing("instruction_path", isa_path=impl["isa_path"])]
    packing = impl["packing"]
    for operand, needed in (("A", {"k0", "m0"}), ("B", {"k0", "n0"})):
        row = packing[operand]
        if type(row["enabled"]) is not bool:
            raise ValueError("packing.enabled must be boolean")
        if row["enabled"]:
            scope = row["scope"]
            if scope != order[:len(scope)] or not needed.issubset(scope):
                raise ValueError("packing scope must be a loop prefix containing its panel axes")
    spec = SimpleNamespace(**shape, **geometry, **tiles,
                           pack_a=int(packing["A"]["enabled"]), pack_b=int(packing["B"]["enabled"]),
                           layout="km" if layout == "km" else "ab",
                           loop_order="kij" if order.index("k0") < order.index("m0") else "mkn")
    expected_a = [shape["K"]*4, 4] if layout == "mk" else [4, shape["M"]*4]
    for operand, expected in (("A", expected_a), ("B", [shape["N"]*4, 4])):
        strides = workload.get(f"{operand}_strides_bytes", expected)
        if strides != expected:
            return None, [_missing("tensor_strides", operand=operand, strides_bytes=strides)]
    return spec, []


def _gemm_predict(family, task, design, version, replay):
    if version not in ("V0", "V1", "V2"):
        raise ValueError("unsupported GEMM cost version")
    if not replay and version == "V0":
        raise ValueError("V0 is available through explicit historical replay only")
    if replay:
        spec = SimpleNamespace(**design["implementation"])
        missing = []
    else:
        spec, missing = _gemm_spec(task, design)
    if missing:
        return {"pred_s": None, "unknown_mechanism": missing}
    probes = family.get("probes")
    if not probes:
        return {"pred_s": None, "unknown_mechanism": [_missing("hardware_calibration")]}
    _validate_probes(probes)
    cold = family.get("cold_probes")
    if cold:
        _validate_probes(cold)
    key = f"{spec.MR}x{spec.NR_VL}VL_u{spec.unroll_k}"
    if not replay and version != "V0" and key not in probes["probe2_microkernel_l1_gflops"]:
        return {"pred_s": None, "unknown_mechanism": [_missing(
            "microkernel_l1", MR=spec.MR, NR_VL=spec.NR_VL, unroll_k=spec.unroll_k)]}
    if not replay and version == "V2" and not spec.pack_b and not cold:
        return {"pred_s": None, "unknown_mechanism": [_missing(
            "cold_b_matrix", N=spec.N, KC=spec.KC, NR_VL=spec.NR_VL)]}
    model = _GemmCostModel(probes, cold)
    if not replay and version == "V2" and not spec.pack_b:
        cold_key = f"{spec.NR_VL}vl_kc{min(spec.K, spec.KC)}"
        points = sorted((int(name[1:]), row[cold_key]) for name, row in
                        cold["probe4b_cold_matrix_gbps"].items() if cold_key in row)
        if not points or not points[0][0] <= spec.N <= points[-1][0]:
            return {"pred_s": None, "unknown_mechanism": [_missing(
                "cold_b_matrix", N=spec.N, KC=min(spec.K, spec.KC), NR_VL=spec.NR_VL)]}
        def exact_cold(n, kc, nr):
            for size, value in points:
                if n == size:
                    return value
            for (n0, b0), (n1, b1) in zip(points, points[1:]):
                if n0 < n < n1:
                    return b0+(b1-b0)*math.log2(n/n0)/math.log2(n1/n0)
            raise ValueError("cold stride probe outside supported range")
        model.lookup_b_cold_bw_gbps = exact_cold
    result = model.predict_v0(spec) if version == "V0" else model.predict_v1(spec, use_cold_b=version == "V2")
    if not replay:
        impl = design["implementation"]
        blocks = {"m0": math.ceil(spec.M/spec.MC), "k0": math.ceil(spec.K/spec.KC),
                  "n0": math.ceil(spec.N/spec.NC)}
        for operand, own_axes in (("A", {"k0", "m0"}), ("B", {"k0", "n0"})):
            pack = impl["packing"][operand]
            if not pack["enabled"]:
                continue
            method = pack["method"]
            calibrated = family.get("packing_gbps", {}).get(operand, {}).get(method)
            if calibrated is not None:
                _positive(calibrated, "packing bandwidth")
                elements = spec.M*spec.K if operand == "A" else spec.K*spec.N
                original = 2*elements*4/(calibrated*1e9)
            elif (operand, method) in (("A", "scalar_interleave"), ("B", "vector_copy")):
                original = result["t_pack_a" if operand == "A" else "t_pack_b"]
                if operand == "B":
                    original /= blocks["m0"]
            else:
                return {"pred_s": None, "unknown_mechanism": [_missing(
                    "packing_method", operand=operand, method=method)]}
            repeats = math.prod(blocks[axis] for axis in pack["scope"] if axis not in own_axes)
            term = "t_pack_a" if operand == "A" else "t_pack_b"
            replacement = original*repeats
            result["pred_s"] += replacement-result[term]
            result[term] = replacement
        result["pred_gflops"] = 2*spec.M*spec.K*spec.N/result["pred_s"]/1e9
    result["unknown_mechanism"] = []
    result["support"] = "historical_replay" if replay else "measured_components_with_heuristics"
    result["assumptions"] = {"overlap_coefficient": .35, "active_a_cap_bytes": 256*1024,
                             "alias_period_bytes": 16384, "cost_form": "batch4_mvp"}
    result["mechanisms"] = []
    if not spec.pack_b:
        result["mechanisms"].append(_missing("cold_b_matrix", N=spec.N, KC=min(spec.K, spec.KC), NR_VL=spec.NR_VL))
    result["mechanisms"].append(_missing("microkernel_l1", MR=spec.MR, NR_VL=spec.NR_VL,
                                         unroll_k=spec.unroll_k))
    result["diversity_key"] = [spec.MR, spec.NR_VL, spec.pack_a, spec.pack_b, spec.loop_order]
    result["evidence_refs"] = ["/families/gemm/probes"]+(["/families/gemm/cold_probes"] if cold else [])
    return result


FAMILY_ADAPTERS = {"gemm": _gemm_predict}
PROBE_REGISTRY = {
    "gemm": {
        "microkernel_l1": {"probe_id": "gemm_microkernel_l1", "metric": "gflops", "max_seconds": 10.,
                           "expected_observation": "Matched shared-library template sustains less throughput than its calibration",
                           "alternative_observation": "Matched template reproduces calibration; investigate outer-loop traffic or measurement context"},
        "cold_b_matrix": {"probe_id": "gemm_cold_b_matrix", "metric": "gbps", "max_seconds": 10.,
                          "expected_observation": "Full cold-matrix traversal loses bandwidth relative to the calibrated strip",
                          "alternative_observation": "Cold traversal matches calibration; investigate packing counts or compiler behavior"},
    }
}


def predict(model, task, design, *, version="V2", replay=False, adapters=None):
    """Predict a JSON design; family-specific fields stay inside its adapter."""
    _check_seal(model)
    if not isinstance(version, str) or not version:
        raise ValueError("cost version must be a nonempty identifier")
    family = task["op_family"]
    if design["op_family"] != family:
        raise ValueError("task and design op_family differ")
    if design["kind"] not in ("independent", "incremental"):
        raise ValueError("design kind must be independent or incremental")
    for field in ("route_id", "base_source_sha256"):
        if not isinstance(design.get(field), str) or not design[field]:
            raise ValueError(f"design requires {field}")
    registry = FAMILY_ADAPTERS if adapters is None else adapters
    adapter = registry.get(family)
    data = model["families"].get(family, {})
    value = (adapter(data, task, design, version, replay) if adapter else
             {"pred_s": None, "unknown_mechanism": [_missing("op_family", op_family=family)]})
    if value.get("pred_s") is not None:
        _positive(value["pred_s"], "predicted seconds")
    identity = {k: v for k, v in design.items() if k not in
                ("design_id", "reason", "hypothesis", "expected_observation")}
    return _seal({"model_sha256": model["sha256"], "environment_sha256": digest(model["environment"]),
                  "task_sha256": digest(task), "design_sha256": digest(identity), "design": design,
                  "cost_version": version, "replay": replay, **value})


def replay_mvp(model, spec, *, version="V2"):
    """Explicit compatibility path for old descriptors, never a live task adapter."""
    clean = {k: v for k, v in spec.items() if k not in ("actual_s", "name", "suite")}
    task = {"op_family": "gemm", "dtype": "float32",
            "workload": {k: clean[k] for k in ("M", "K", "N", "layout")}}
    design = {"op_family": "gemm", "kind": "independent", "route_id": "gemm",
              "base_source_sha256": "historical-replay", "implementation": clean}
    return predict(model, task, design, version=version, replay=True)


def reusable(design, *, task_matches, environment_matches, route_id,
             baseline_source_sha256, best_source_sha256):
    """Independent designs keep their frozen baseline after best improves."""
    if design["kind"] not in ("independent", "incremental"):
        raise ValueError("unknown design kind")
    if not task_matches or not environment_matches or design["route_id"] != route_id:
        return False
    parent = baseline_source_sha256 if design["kind"] == "independent" else best_source_sha256
    return design["base_source_sha256"] == parent


def shortlist(predictions, *, remaining_rounds, limit=3):
    """Return best, an exploration design, then next best; no execution occurs."""
    if type(remaining_rounds) is not int or remaining_rounds < 0 or type(limit) is not int or limit < 1:
        raise ValueError("invalid shortlist budget")
    unique = {}
    context = None
    for value in predictions:
        _check_seal(value)
        identity = tuple(value[key] for key in ("task_sha256", "environment_sha256", "model_sha256", "cost_version"))
        if context is not None and context != identity:
            raise ValueError("shortlist predictions must share task, environment and model")
        context = identity
        unique.setdefault(value["design_sha256"], value)
    rows = sorted(unique.values(), key=lambda p: (p.get("pred_s") is None, p.get("pred_s") or math.inf,
                                                  p["design_sha256"]))
    count = min(remaining_rounds, limit, len(rows))
    if not count:
        return []
    chosen = [rows[0]]
    rest = rows[1:]
    if count > 1:
        candidates = [p for p in rest if p.get("pred_s") is None or
                      p.get("diversity_key") != chosen[0].get("diversity_key")]
        if candidates:
            exploration = min(candidates, key=lambda p: (p.get("pred_s") is not None,
                                                         p.get("pred_s") or math.inf, p["design_sha256"]))
        else:
            exploration = rest[0]
        chosen.append(exploration)
        rest.remove(exploration)
    chosen.extend(rest[:count-len(chosen)])
    return deepcopy(chosen)


def audit(predictions, observations, bindings, *, probe_budget_seconds=0.,
          ratio_threshold=1.30, probe_registry=None):
    """Audit only identity-bound, confirmed measurements; emit probe requests."""
    _positive(ratio_threshold, "ratio threshold")
    if ratio_threshold <= 1 or not math.isfinite(probe_budget_seconds) or probe_budget_seconds < 0:
        raise ValueError("invalid residual policy")
    lookup = {}
    for prediction in predictions:
        _check_seal(prediction)
        lookup[prediction["sha256"]] = prediction
    eligible, excluded, events = [], [], []
    seen = set()
    for observation in observations:
        identity = observation.get("prediction_sha256")
        prediction = lookup.get(identity)
        binding = bindings.get(identity, {})
        reason = None
        if identity in seen:
            reason = "duplicate_observation"
        elif prediction is None:
            reason = "unknown_prediction"
        elif observation.get("status") != "passed" or observation.get("variant") != "original":
            reason = "invalid_or_nonoriginal"
        elif observation.get("measurement_confirmed") is not True:
            reason = "measurement_unconfirmed"
        elif observation.get("implementation_matches") is not True:
            reason = "implementation_mismatch"
        elif any(not binding.get(key) or observation.get(key) != binding[key]
                 for key in ("source_sha256", "binary_sha256")):
            reason = "source_or_binary_mismatch"
        elif binding.get("design_sha256") != prediction["design_sha256"] or any(
                observation.get(key) != prediction[key] for key in ("task_sha256", "environment_sha256")):
            reason = "context_mismatch"
        elif prediction.get("pred_s") is None:
            reason = "uncovered_prediction"
        else:
            try:
                _positive(observation.get("actual_s"), "actual seconds")
                uncertainty = observation.get("uncertainty_s")
                if isinstance(uncertainty, bool) or not isinstance(uncertainty, (int, float)) or not math.isfinite(uncertainty) or uncertainty < 0:
                    raise ValueError("unknown measurement uncertainty")
            except ValueError:
                reason = "invalid_measurement"
        if reason:
            excluded.append({"prediction_sha256": identity, "reason": reason})
            continue
        seen.add(identity)
        row = {"prediction": prediction, "observation": deepcopy(observation),
               "log_residual": math.log(observation["actual_s"]/prediction["pred_s"])}
        eligible.append(row)
        if abs(row["log_residual"]) > math.log(ratio_threshold):
            events.append({"trigger": "ratio_error", "prediction_sha256": identity,
                           "log_residual": row["log_residual"]})
    for index, left in enumerate(eligible):
        p, a = left["prediction"], left["observation"]
        for right in eligible[index+1:]:
            q, b = right["prediction"], right["observation"]
            if any(p[key] != q[key] for key in ("task_sha256", "environment_sha256", "model_sha256", "cost_version")):
                continue
            gap = a["actual_s"]-b["actual_s"]
            if (p["pred_s"]-q["pred_s"])*gap < 0 and abs(gap) > a["uncertainty_s"]+b["uncertainty_s"]:
                events.append({"trigger": "rank_reversal", "prediction_sha256": p["sha256"],
                               "other_prediction_sha256": q["sha256"]})
    registry = PROBE_REGISTRY if probe_registry is None else probe_registry
    requests = []
    unknown = [{"op_family": p["design"]["op_family"], "prediction_sha256": p["sha256"],
                "mechanism": "unknown_mechanism", "missing_relations": p.get("unknown_mechanism", [])}
               for p in lookup.values() if p.get("pred_s") is None]
    triggered = {event[key] for event in events for key in ("prediction_sha256", "other_prediction_sha256") if key in event}
    for row in eligible:
        p, observation = row["prediction"], row["observation"]
        if p["sha256"] not in triggered:
            continue
        family = p["design"]["op_family"]
        mechanisms = p.get("mechanisms", [])
        if observation.get("diagnostics", {}).get("confirmed_hot_loop_spill"):
            mechanisms = [m for m in mechanisms if m["mechanism"] == "microkernel_l1"]
        available = [(m, registry.get(family, {}).get(m["mechanism"])) for m in mechanisms]
        available = [(m, rule) for m, rule in available if rule]
        if not available:
            unknown.append({"op_family": family, "prediction_sha256": p["sha256"],
                            "mechanism": "unknown_mechanism", "observation": "prediction residual lacks a registered discriminating probe"})
        elif not requests and probe_budget_seconds > 0:
            mechanism, rule = available[0]
            requests.append(_seal({"op_family": family, "model_sha256": p["model_sha256"],
                                   "environment_sha256": p["environment_sha256"], "probe_id": rule["probe_id"],
                                   "metric": rule["metric"], "scope": mechanism["scope"],
                                   "max_seconds": min(probe_budget_seconds, rule["max_seconds"]),
                                   "trigger_prediction_sha256": p["sha256"],
                                   "hypothesis": mechanism["mechanism"],
                                   "candidate_binding": deepcopy(bindings[p["sha256"]]),
                                   "expected_observation": rule["expected_observation"],
                                   "alternative_observation": rule["alternative_observation"],
                                   "alternative": "implementation or timing context differs from calibration"}))
    return {"residuals": [{"prediction_sha256": row["prediction"]["sha256"],
                           "log_residual": row["log_residual"]} for row in eligible],
            "events": events, "probe_requests": requests, "unknown_mechanism": unknown, "excluded": excluded}


def _gemm_update(data, request, measured):
    scope = request["scope"]
    if request["probe_id"] == "gemm_microkernel_l1":
        key = f"{scope['MR']}x{scope['NR_VL']}VL_u{scope['unroll_k']}"
        data["probes"]["probe2_microkernel_l1_gflops"][key] = measured
    elif request["probe_id"] == "gemm_cold_b_matrix":
        key = f"{scope['NR_VL']}vl_kc{scope['KC']}"
        table = data.setdefault("cold_probes", {}).setdefault("probe4b_cold_matrix_gbps", {})
        table.setdefault(f"N{scope['N']}", {})[key] = measured
    else:
        return None
    return data


FAMILY_UPDATERS = {"gemm": _gemm_update}


def update_from_probe(model, request, result, holdouts, *, updaters=None, adapters=None):
    """Promote a family-scoped relation only after checking held-out observations."""
    _check_seal(model)
    _check_seal(request)
    if request["model_sha256"] != model["sha256"] or request["environment_sha256"] != digest(model["environment"]):
        raise ValueError("probe belongs to a different model or environment")
    if (result.get("request_sha256") != request["sha256"] or result.get("status") != "passed" or
            result.get("environment_sha256") != request["environment_sha256"] or
            result.get("scope") != request["scope"] or result.get("metric") != request["metric"]):
        raise ValueError("probe result identity, status or metric differs")
    elapsed = _positive(result.get("elapsed_seconds"), "probe elapsed seconds")
    if elapsed > request["max_seconds"]:
        raise ValueError("probe exceeded its explicit budget")
    samples = result.get("samples", [])
    if len(samples) < 3:
        raise ValueError("at least three raw probe samples are required")
    measured = statistics.median(_positive(value, "probe sample") for value in samples)
    families = deepcopy(model["families"])
    family = request["op_family"]
    registry = FAMILY_UPDATERS if updaters is None else updaters
    updater = registry.get(family)
    if updater is None:
        return {"status": "unknown_mechanism", "model": deepcopy(model)}
    updated = updater(families.get(family, {}), request, measured)
    if updated is None:
        return {"status": "unknown_mechanism", "model": deepcopy(model)}
    families[family] = updated
    candidate = snapshot(model["environment"], families, parent_sha256=model["sha256"],
                         evidence=[*model["evidence"], {"request": request, "result": result}])
    checks = []
    for item in holdouts:
        old = item["prediction"]
        _check_seal(old)
        if old["sha256"] == request["trigger_prediction_sha256"] or old["model_sha256"] != model["sha256"]:
            raise ValueError("holdout must be distinct from the trigger and use the previous model")
        observation = item["observation"]
        validation = audit([old], [observation], {old["sha256"]: item["binding"]})
        if validation["excluded"] or not validation["residuals"]:
            raise ValueError("holdout must carry a bound, confirmed original measurement")
        actual = observation["actual_s"]
        task = item["task"]
        if digest(task) != old["task_sha256"]:
            raise ValueError("holdout task identity differs")
        new = predict(candidate, task, old["design"], version=old["cost_version"], replay=old["replay"], adapters=adapters)
        if old["pred_s"] is not None and new["pred_s"] is not None:
            checks.append({"old_error": abs(math.log(actual/old["pred_s"])),
                           "new_error": abs(math.log(actual/new["pred_s"])), "prediction_sha256": old["sha256"]})
    improved = checks and statistics.mean(c["new_error"] for c in checks) < statistics.mean(c["old_error"] for c in checks)
    return {"status": "accepted" if improved else "rejected", "holdout_checks": checks,
            "model": candidate if improved else deepcopy(model)}
