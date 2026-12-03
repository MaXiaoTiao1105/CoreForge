#!/usr/bin/env python3
"""Compatibility entry point for the native unified GEMM runner.

Use the same arguments as run_gemm.py, including --run-dir (replaces --out).
The report contains PyTorch and candidate timings; no Python timer is retained.
"""
from bench.harness.run_gemm import main


if __name__ == "__main__":
    raise SystemExit(main())
