import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (ROOT / "artifacts/arm_results.jsonl").read_text().splitlines()]
configs = [row for row in rows if row.get("record_type") == "configuration"]
results = [result for row in configs for result in row["results"].values()]
failures = [result["failure"] for result in results if result.get("failure")]
stages = sorted({failure["stage"] for failure in failures})
reasons = sorted({failure["reason"].splitlines()[-1].strip() for failure in failures})
print({"configurations": len(configs), "workload_results": len(results),
       "failures": len(failures), "failure_stages": stages,
       "unique_last_error_lines": reasons[:3]})
assert len(configs) == 16 and len(results) == 64 and len(failures) == 64
assert stages == ["compile"]
