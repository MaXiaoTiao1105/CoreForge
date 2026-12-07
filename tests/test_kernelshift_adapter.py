from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench.kernelshift.adapter import (
    KernelShiftAdapter,
    KernelShiftConfig,
    _CommandResult,
    create_trace_snapshot,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class KernelShiftAdapterTests(unittest.TestCase):
    def make_dataset(self, root: Path) -> None:
        _write_json(
            root / "definitions/gemm/toy.json",
            {
                "name": "toy",
                "op_type": "gemm",
                "axes": {"M": {"type": "var"}},
                "inputs": {},
                "outputs": {},
                "reference": "def run(): return 0",
            },
        )
        workloads = [
            {"axes": {"M": 1}, "uuid": "abcdef01", "inputs": {}},
            {"axes": {"M": 2}, "uuid": "abcdef02", "inputs": {}},
        ]
        workload_path = root / "workloads/gemm/toy.jsonl"
        workload_path.parent.mkdir(parents=True, exist_ok=True)
        workload_path.write_text("".join(json.dumps(row) + "\n" for row in workloads), encoding="utf-8")
        _write_json(
            root / "solutions/kleidiai/reference-scalar/gemm/reference-scalar_toy.json",
            {
                "name": "reference-scalar_toy",
                "definition": "toy",
                "dataset": "kleidiai",
                "author": "reference-scalar",
                "spec": {"entry_point": "gemm.cpp::entry"},
                "sources": [
                    {"path": "gemm.cpp", "content": ""},
                    {"path": "kernel.cpp", "content": "old"},
                ],
            },
        )

    def test_materialize_candidate_replaces_only_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "trace"
            repo = Path(temporary) / "repo"
            root.mkdir()
            repo.mkdir()
            self.make_dataset(root)
            adapter = KernelShiftAdapter(KernelShiftConfig(repo, root, "kleidiai"))
            result = adapter.materialize_candidate(
                definition="toy",
                seed_solution="reference-scalar_toy",
                source="new kernel",
            )
            candidate = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
            self.assertEqual(candidate["author"], "coreforge")
            self.assertEqual(candidate["sources"][0]["content"], "")
            self.assertEqual(candidate["sources"][1]["content"], "new kernel")
            self.assertEqual(len(result["source_sha256"]), 64)

    def test_benchmark_normalizes_rows_and_workload_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "trace"
            repo = Path(temporary) / "repo"
            root.mkdir()
            repo.mkdir()
            self.make_dataset(root)
            adapter = KernelShiftAdapter(
                KernelShiftConfig(repo, root, "kleidiai", baseline_author="reference-scalar")
            )
            command_result = _CommandResult(
                command=[],
                returncode=0,
                stdout="abcdef01  PASSED  min=2.00us  p5=2.10us  speedup=1.50x\n",
                stderr="",
                seconds=0.2,
            )
            with patch.object(adapter, "_run", return_value=command_result) as run:
                result = adapter.benchmark(
                    definition="toy",
                    solution="reference-scalar_toy",
                    workload_axes={"M": 1},
                )
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["workloads_expected"], 1)
            self.assertEqual(result["workloads_passed"], 1)
            self.assertAlmostEqual(result["speedup_geomean"], 1.5)
            run.assert_called_once()
            self.assertIn("M=1", run.call_args.args[0])

    def test_snapshot_has_its_own_mutable_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            destination = Path(temporary) / "run"
            source.mkdir()
            (source / "definitions.json").write_text("static", encoding="utf-8")
            create_trace_snapshot(source, destination)
            (destination / "mutable.json").write_text("trace", encoding="utf-8")
            self.assertTrue((destination / ".coreforge_kernelshift_snapshot.json").is_file())
            self.assertFalse((source / "mutable.json").exists())


if __name__ == "__main__":
    unittest.main()
