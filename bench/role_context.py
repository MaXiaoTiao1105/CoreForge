#!/usr/bin/env python3
"""Build isolated GEMM role requests; validate a replaceable local call boundary.

No model SDK or measurements live here. Pydantic owns output contracts,
Tree-sitter extracts C context, and tiktoken reports offline token estimates.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import time
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
import tiktoken
from tree_sitter import Language, Parser
import tree_sitter_c

import round_loop

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hw_probe

sweep = round_loop.sweep
Text = sweep.Text
BUDGETS = {"Supervisor": 1500, "P1": 2000, "P2": 2000, "P3": 2000, "Coder": 6000}
PROMPT_SECTIONS = {"Coder": "5.0", "Supervisor": "5.1", "P1": "5.2", "P2": "5.3", "P3": "5.4"}


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fact: Text
    value: JsonValue


class Decision(round_loop.Supervisor):
    diagnosis: Text
    evidence: Annotated[list[Evidence], Field(min_length=1)]


class Code(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["ok"]
    language: Literal["c"]  # Existing sweep currently compiles C only.
    source: Text
    changes: Annotated[list[Text], Field(min_length=1)]


class Blocked(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["blocked"]
    reason: Text


CODER = TypeAdapter(Annotated[Union[Code, Blocked], Field(discriminator="status")])


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def prompt(role):
    section = PROMPT_SECTIONS[role]
    document = (ROOT / "doc/01_architecture_and_prompts.md").read_text()
    match = re.search(r"^### " + re.escape(section) + r"[^\n]*\n\n```text\n(.*?)\n```", document, re.M | re.S)
    if match is None:
        raise ValueError(f"missing role prompt: {role}")
    return match[1]


def code_view(source, role):
    """Syntax facts only; access expressions are not alias/stride proofs."""
    data = source.encode()
    tree = Parser(Language(tree_sitter_c.language())).parse(data)
    if tree.root_node.has_error:
        return {"status": "unknown", "reason": "C syntax extraction failed; no inferred loop facts"}
    loops, accesses, inner = [], [], []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        if node.type in ("for_statement", "while_statement", "do_statement"):
            body = node.child_by_field_name("body")
            if body is not None:
                loops.append(data[node.start_byte:body.start_byte].decode().strip())
                # Local snippets are syntax nodes, never a substring of the whole file.
                if not any(c.type in ("for_statement", "while_statement", "do_statement")
                           for c in walk(body)):
                    inner.append(data[body.start_byte:body.end_byte].decode())
        if node.type == "subscript_expression":
            accesses.append(data[node.start_byte:node.end_byte].decode())
    result = {"status": "parsed", "loop_headers": loops,
              "scope": "syntactic summary; aliasing, runtime strides and compiler diagnostics unknown"}
    if role in ("P2", "P3"):
        result["array_accesses"] = list(dict.fromkeys(accesses))
        result["inner_fragments"] = list(dict.fromkeys(inner))
    return result


def walk(node):
    stack = list(node.named_children)
    while stack:
        child = stack.pop()
        yield child
        stack.extend(child.named_children)


def version_metadata(admission, cid, label):
    for event in reversed(admission["history"]):
        if event.get("candidate") != cid or label not in event.get("outcomes", {}):
            continue
        strategy = event.get("input_run", {}).get("strategy", {})
        return {"algorithm": strategy.get("algorithm", "unknown"),
                "layout": strategy.get("layout", "row_major external; internal unknown")}
    return {"algorithm": "unknown", "layout": "row_major external; internal unknown"}


def history_view(state, role, decision=None):
    """Retain denied directions/failures; compact repeated older attempts by meaning."""
    relevant = [e for e in state["history"] if role == "Supervisor" or
                e.get("strategy", {}).get("planner") == role or
                (decision is not None and e["supervisor"]["route_id"] == decision["route_id"])]
    recent = relevant[-3:]
    groups = defaultdict(list)
    for event in relevant[:-3]:
        card = event.get("strategy", {})
        outcomes = {k: v["outcome"] for k, v in event["workloads"].items()}
        key = dumps({"route": event["supervisor"]["route_id"], "algorithm": card.get("algorithm"),
                     "layout": card.get("layout"), "changes": card.get("changes"),
                     "reason": card.get("reason"), "outcomes": outcomes,
                     "failures": event.get("failure_summaries", {})})
        groups[key].append(event["round"])
    older = [{**json.loads(key), "rounds": numbers, "count": len(numbers)} for key, numbers in groups.items()]
    result = {"older": older, "recent": [{"round": e["round"], "route": e["supervisor"]["route_id"],
            "card": deepcopy(e["strategy"]), "outcomes": {k: v["outcome"] for k, v in e["workloads"].items()}}
            for e in recent]}
    for row, event in zip(result["recent"], recent):
        row["failures"] = deepcopy(event.get("failure_summaries", {}))
        row["measurements"] = deepcopy(event.get("measurements", {}))
    if role == "Coder":
        # Only this round's selected card is supplied in full to Coder.
        for row in result["recent"]:
            row["reason"] = row.pop("card").get("reason")
        for row in result["older"]:
            for key in ("algorithm", "layout", "changes"):
                row.pop(key, None)
    return result


def facts_from(state, admission):
    facts = {"remaining_rounds": state["budget"] - state["round"]}
    for label, row in admission["workloads"].items():
        result = row["best_result"]
        timing = result["timing"]
        for key, value in (("candidate_ns", timing["candidate_median_ns"]),
                           ("pytorch_ns", timing["pytorch_median_ns"]),
                           ("speedup", timing["pytorch_median_ns"] / timing["candidate_median_ns"]),
                           ("correct", result["correct"]), ("max_abs_err", result["max_abs_err"])):
            facts[f"{label}.best.{key}"] = value
    return facts


def task_view(task):
    return {"name": "GEMM_01", "semantics": "C[M,N] = A[M,K] @ B[K,N]; no transpose",
            "dtype": "float32", "layout": "contiguous row_major", "workloads": task.VARIANTS,
            "buffers": {"A": {"shape": ["M", "K"], "stride": ["K", 1], "access": "read"},
                        "B": {"shape": ["K", "N"], "stride": ["N", 1], "access": "read"},
                        "C": {"shape": ["M", "N"], "stride": ["N", 1], "access": "write"}},
            "tolerance": task.TOLERANCE,
            "seeds": {"correctness_base": round_loop.accept.harness.BASE_SEED,
                      "correctness_groups": round_loop.accept.harness.N_CORRECT,
                      "per_workload_offset": 100, "per_group_offset": 7,
                      "timing": round_loop.accept.harness.TIMING_SEED}}


def build_request(role, state, admission, directory, environment, *, decision=None, card=None, budget=None):
    if role not in BUDGETS:
        raise ValueError("role unavailable in single-thread stage")
    task, profile, _, flags, _, context = environment
    hardware = hw_probe.role_view(profile["profile"], role, threads=1, available_cpus=context["cpus"])
    # Full compiler banners/probe stdout are provenance, not useful request input.
    if "toolchain" in hardware:
        original = hardware["toolchain"]
        hardware["toolchain"] = {"fixed_flags": flags, "language": "c11",
            "c": {"path": original.get("c", {}).get("path"),
                  "compile_run": original.get("c", {}).get("compile_run", {}).get("ok")}}
    payload = {"task": task_view(task), "hardware": hardware,
               "round": state["round"] + 1, "round_budget": state["budget"],
               "facts": facts_from(state, admission), "workloads": {},
               "history": history_view(state, role, decision)}
    for label, row in state["workloads"].items():
        payload["workloads"][label] = {k: deepcopy(row[k]) for k in
            ("versions", "route_id", "no_improvement_streak", "must_switch_route")}
        payload["workloads"][label]["version_metadata"] = {
            cid: version_metadata(admission, cid, label) for cid in set(row["versions"].values())}
    if role == "Supervisor":
        contract = Decision.model_json_schema()
    else:
        if decision is None or (role != "Coder" and role != decision["planner"]):
            raise ValueError("only the selected Planner may receive this round")
        payload["focus"] = decision["focus"]
        payload["parent"] = decision["parent"]
        payload["parent_versions"] = {label: row[decision["parent"]] for label, row in admission["workloads"].items()}
        sources = {}
        for cid in set(payload["parent_versions"].values()):
            path = (directory / admission["versions"][cid]["source"]).resolve()
            if not path.is_relative_to(directory.resolve()) or round_loop.accept.digest(path) != cid:
                raise ValueError("parent source snapshot is corrupt")
            sources[cid] = path.read_text()
        if role == "Coder":
            if card is None:
                raise ValueError("Coder requires the selected strategy")
            payload["strategy"] = card.model_dump()
            payload["sources"] = sources
            payload["interface"] = {"prototype": task.PROTOTYPE, "language": "c11",
                "timing": "native shared driver; internal packing/conversion included; no harness changes"}
            payload["errors"] = {"status": "unknown", "reason": "No compiler/perf diagnostics collected for this parent"}
            contract = CODER.json_schema()
        else:
            payload["code"] = {cid: code_view(text, role) for cid, text in sources.items()}
            contract = sweep.CARD.json_schema()
    request = {"role": role, "system": prompt(role), "output_schema": contract, "input": payload}
    return fit_budget(request, BUDGETS[role] if budget is None else budget)


def fit_budget(request, budget):
    """Reference budgets are soft; never truncate required source or task state."""
    if type(budget) is not int or budget < 1:
        raise ValueError("input token budget must be a positive integer")
    encoding = tiktoken.get_encoding("cl100k_base")
    count = lambda: len(encoding.encode(dumps(request), disallowed_special=()))
    before = count()
    actions = []
    if before > budget:
        for row in request["input"]["history"]["recent"]:
            if "card" not in row:
                continue
            card = row["card"]
            row["card"] = {k: card[k] for k in
                ("planner", "status", "algorithm", "layout", "changes", "reason") if k in card}
        actions.append("recent cards compressed; directions/outcomes/reasons retained")
    after = count()
    request["budget"] = {"reference": budget, "before": before, "input_tokens_estimate": after,
        "method": "tiktoken/cl100k_base serialized request excluding budget metadata; offline estimate",
        "provider_input_tokens": None, "over_reference": after > budget, "actions": actions,
        "reason": "required task/state/source or retained failure history exceeds reference" if after > budget else None}
    return request


class LocalMock:
    """Replace with any callable(request)->JSON object/text; no role sees fixtures."""
    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = []

    def __call__(self, request):
        self.calls.append(request["role"])
        if request["role"] not in self.responses:
            raise ValueError(f"mock response missing: {request['role']}")
        return deepcopy(self.responses[request["role"]])


def load_mock(path):
    responses = json.loads(path.read_text())
    if not isinstance(responses, dict) or set(responses) - set(BUDGETS):
        raise ValueError("mock fixture must map supported roles to output JSON")
    code = responses.get("Coder", {})
    if isinstance(code, dict) and "source_file" in code:
        if "source" in code:
            raise ValueError("mock Coder must choose source or source_file")
        code["source"] = (path.parent / code.pop("source_file")).resolve().read_text()
    return LocalMock(responses)


class RoleRound:
    """One callable boundary; transcripts are artifacts, never execution authority."""
    def __init__(self, call):
        self.call = call

    def prepare(self, state, admission, directory, environment, output):
        # Stable attempt numbers allow inspecting/retrying rejected model responses.
        base = output / f"requests_round_{state['round'] + 1:02d}"
        base.mkdir(exist_ok=True)
        attempt = 1
        while (base / f"attempt_{attempt:02d}").exists():
            attempt += 1
        target = base / f"attempt_{attempt:02d}"
        target.mkdir()
        records = []
        def invoke(role, validator, **kwargs):
            request = build_request(role, state, admission, directory, environment, **kwargs)
            (target / f"{role}.request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            start = time.monotonic()
            response = self.call(deepcopy(request))
            elapsed = time.monotonic() - start
            (target / f"{role}.response.json").write_text(dumps(response) + "\n")
            records.append({"role": role, "elapsed_seconds": elapsed, "input": request["budget"],
                "output_tokens_estimate": len(tiktoken.get_encoding("cl100k_base").encode(
                    response if isinstance(response, str) else dumps(response), disallowed_special=())),
                "provider_output_tokens": None, "mode": "local_call"})
            (target / "calls.jsonl").write_text("".join(dumps(r) + "\n" for r in records))
            return validator.validate_json(response) if isinstance(response, str) else validator.validate_python(response)
        try:
            decision = invoke("Supervisor", TypeAdapter(Decision))
            facts = facts_from(state, admission)
            for evidence in decision.evidence:
                if evidence.fact not in facts or dumps(evidence.value) != dumps(facts[evidence.fact]):
                    raise ValueError("Supervisor evidence must match an input fact")
            routing = decision.model_dump(include=set(round_loop.Supervisor.model_fields))
            round_loop.validate_decision(state, routing)
            card = invoke(decision.planner, sweep.CARD, decision=routing)
            if card.parent != decision.parent or card.planner != decision.planner:
                raise ValueError("Supervisor and strategy must use the same parent and Planner")
            template = ""
            if isinstance(card, sweep.Strategy):
                code = invoke("Coder", CODER, decision=routing, card=card)
                if isinstance(code, Blocked):
                    card = sweep.Decline(schema_version=1, task="GEMM_01", planner=card.planner,
                                         parent=card.parent, status="decline", reason="Coder blocked: " + code.reason)
                else:
                    template = code.source
                    sweep.validate_template(card, template, ".c")
            total = sum(r["input"]["input_tokens_estimate"] + r["output_tokens_estimate"] for r in records)
            (target / "status.json").write_text(dumps({"status": "prepared", "total_tokens_estimate": total,
                "over_round_reference": total > 10000, "provider_usage": None}) + "\n")
            return routing, card, template, str(target.relative_to(output))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            (target / "status.json").write_text(dumps({"status": "rejected", "reason": str(exc)}) + "\n")
            raise
