#!/usr/bin/env python3
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench"))
import test_role_context as fixtures
import role_context as roles

case = fixtures.RoleContextTests("test_r1_role_prompts_schemas_and_code_isolation")
case.setUp()
try:
    base = case.responses()["P2"]
    rows = []
    for count in (0, 1, 3, 5, 10, 20):
        state = case.state()
        state["history"] = []
        for number in range(1, count + 1):
            card = deepcopy(base)
            card["changes"] = [f"unique change {number}"]
            card["risks"] = [f"unique risk {number}"]
            state["history"].append({
                "round": number,
                "supervisor": case.responses()["Supervisor"],
                "strategy": card,
                "workloads": {label: {"outcome": "not_faster"} for label in state["workloads"]},
            })
        values = {}
        for role in ("Supervisor", "P2", "Coder"):
            request = case.request(role, state=state)
            values[role] = {
                "estimate": request["budget"]["input_tokens_estimate"],
                "recent": len(request["input"]["history"]["recent"]),
                "older": len(request["input"]["history"]["older"]),
            }
        rows.append({"history_rounds": count, "roles": values})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
finally:
    case.doCleanups()
