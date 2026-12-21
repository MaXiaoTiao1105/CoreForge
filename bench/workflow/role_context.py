#!/usr/bin/env python3
"""Build isolated GEMM role requests; validate a replaceable local call boundary.

Pydantic owns output contracts, Tree-sitter extracts C context, and tiktoken
reports offline token estimates. The official SDK boundary is lazy-loaded;
all correctness, timing and admission remain owned by the ARM Harness.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import time
import statistics
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator
import tiktoken
from tree_sitter import Language, Parser
import tree_sitter_c
import tree_sitter_cpp

from bench.workflow import round_loop
from bench.workflow import acle_knowledge
from bench.workflow import algorithm_routes
from bench.kernelbench import ablation, topo_xray

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import hw_probe

sweep = round_loop.sweep
Text = sweep.Text
BUDGETS = {"Supervisor": 1500, "P1": 2000, "P2": 2000, "P3": 2000, "Coder": 6000}
MAX_OLDER_HISTORY = 8
PROMPT_SECTIONS = {"Coder": "5.0", "Supervisor": "5.1", "P1": "5.2", "P2": "5.3", "P3": "5.4"}


class _FallbackEncoding:
    """Keep offline token accounting observable when the BPE file is unavailable."""
    def encode(self, value, disallowed_special=()):
        return list(range(max(1, (len(value.encode("utf-8")) + 3) // 4)))


def token_encoding():
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return _FallbackEncoding()


def bind_task_identity(value, expected_task):
    """Bind the selected task in code while rejecting cross-task responses."""
    if not isinstance(value, dict):
        return value
    result = dict(value)
    raw = result.get("task")
    if raw is None:
        result["task"] = expected_task
        return result
    if raw == expected_task:
        return result
    raise ValueError(f"task identity mismatch: expected {expected_task}, got {raw!r}")


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fact: Text
    value: JsonValue


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    basis: Optional[algorithm_routes.DecisionBasis] = None
    parent: Literal["start", "best", "exploration"]
    action: Literal["continue", "switch"]
    route_id: Optional[Text] = None
    planner: Optional[Literal["P1", "P2"]] = None
    focus: Optional[Text] = None
    diagnosis: Text
    evidence: Annotated[list[Evidence], Field(min_length=1)]


class Dispatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    basis: Optional[algorithm_routes.DecisionBasis] = None
    planner: Literal["P1", "P2"]
    focus: Text
    diagnosis: Text
    evidence: Annotated[list[Evidence], Field(min_length=1)]


def validate_evidence(decision, facts):
    for evidence in decision.evidence:
        expected = facts.get(evidence.fact)
        actual = evidence.value
        numeric = type(actual) in (int, float) and type(expected) in (int, float)
        matches = actual == expected if numeric else dumps(actual) == dumps(expected)
        if evidence.fact not in facts or not matches:
            raise ValueError("Supervisor evidence must match an input fact")


def parent_versions(admission, directory, parent):
    versions = {label: row[parent] for label, row in admission["workloads"].items()}
    for cid in set(versions.values()):
        path = (directory / admission["versions"][cid]["source"]).resolve()
        if not path.is_relative_to(directory.resolve()) or round_loop.accept.digest(path) != cid:
            raise ValueError("parent source snapshot is corrupt")
    return versions


class Code(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["ok"]
    language: Literal["c", "cpp"]
    source: Text
    changes: Annotated[list[Text], Field(min_length=1)]


class Blocked(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["blocked"]
    reason: Text


class Plan(sweep.CardBase):
    basis: Optional[algorithm_routes.DecisionBasis] = None
    planner: Literal["P1", "P2"]
    status: Literal["propose"]
    algorithm: Text
    algorithm_family: Text
    route_id: Text
    layout: Text
    changes: Annotated[list[Text], Field(min_length=1)]
    coupling_reason: Optional[Text] = None
    parameters: dict[str, sweep.Parameter]
    expected_impact: Text
    risks: Annotated[list[Text], Field(min_length=1)]
    validation: Text
    execution_policy: Optional[dict] = None

    @model_validator(mode="after")
    def check_strategy_contract(self):
        # The fixed plan must satisfy the same coupling/parameter-name rules
        # before it can be recorded as a validated Planner response.
        self.strategy()
        return self

    def strategy(self):
        data = self.model_dump(exclude={"parameters", "algorithm_family", "route_id", "basis"})
        return sweep.Strategy(**data, parameter_grid={k: [v] for k, v in self.parameters.items()})


PLANNER = TypeAdapter(Annotated[Union[Plan, sweep.Decline], Field(discriminator="status")])


def parent_perf(admission, cid, label):
    """Diagnostics must belong to the selected source, including exploration."""
    row = admission["workloads"][label]
    if row["best"] == cid:
        measured = row["best_result"]
    else:
        measured = {}
        for event in reversed(admission["history"]):
            if event.get("candidate") == cid:
                outcome = event.get("outcomes", {}).get(label, {})
                measured = outcome.get("imported_result") or outcome.get("initial_measurement") or {}
                if measured.get("perf"):
                    break
    return {"source_sha256": cid, "diagnostics": round_loop.accept.harness.perf_harness.compact(deepcopy(measured.get("perf", {
        "status": "unknown", "reason": "No perf collected for this source/workload"}))) }


CODER = TypeAdapter(Annotated[Union[Code, Blocked], Field(discriminator="status")])


@dataclass
class ProviderResult:
    """Normalized result returned by a real model provider."""

    output: object
    metadata: dict


class ProviderCallError(ValueError):
    """A provider call failed before a role response could be validated."""


def _usage_dict(usage):
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump(mode="json")
    elif isinstance(usage, dict):
        usage = dict(usage)
    else:
        usage = {name: getattr(usage, name) for name in
                 ("input_tokens", "output_tokens", "total_tokens")
                 if getattr(usage, name, None) is not None}
    return {key: value for key, value in usage.items()
            if key in ("input_tokens", "output_tokens", "total_tokens")}


def _responses_schema(schema):
    """Adapt Pydantic's root refs/unions to the provider's object-root rule."""
    schema = deepcopy(schema)
    if "type" in schema:
        return _provider_schema_nodes(schema)
    if "$ref" in schema:
        definitions = schema.get("$defs", {})
        name = schema["$ref"].rsplit("/", 1)[-1]
        if name not in definitions:
            raise ProviderCallError(f"output schema reference is missing: {name}")
        resolved = deepcopy(definitions[name])
        if definitions:
            resolved["$defs"] = definitions
        return _provider_schema_nodes(resolved)
    if "anyOf" in schema or "oneOf" in schema:
        # The service's strict subset does not accept a root union. The first
        # branch is the normal successful path (Strategy or Code); the local
        # Pydantic union remains authoritative if the provider emits another
        # status or malformed fields.
        definitions = schema.get("$defs", {})
        branches = schema.get("anyOf", schema.get("oneOf", []))
        if not branches:
            raise ProviderCallError("output schema union has no branches")
        branch = branches[0]
        if "$ref" in branch:
            branch = definitions.get(branch["$ref"].rsplit("/", 1)[-1], {})
        branch = deepcopy(branch)
        retained = {}
        pending = [branch]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                if "$ref" in node:
                    name = node["$ref"].rsplit("/", 1)[-1]
                    if name not in retained:
                        if name not in definitions:
                            raise ProviderCallError("nested output schema reference is missing")
                        retained[name] = deepcopy(definitions[name])
                        pending.append(retained[name])
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        if retained:
            branch["$defs"] = retained
        return _provider_schema_nodes(branch)
    raise ProviderCallError("output schema must have a typed object root")


def _provider_schema_nodes(node):
    """Give unconstrained Pydantic JsonValue nodes a provider-safe type."""
    if isinstance(node, dict):
        if not node:
            return {"type": "number"}
        unsupported = {"title", "description", "minLength", "maxLength", "pattern",
                       "minItems", "maxItems", "minProperties", "maxProperties",
                       "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
        result = {key: _provider_schema_nodes(value) for key, value in node.items()
                  if key not in unsupported}
        if result.get("type") == "object" and isinstance(result.get("properties"), dict):
            result["required"] = list(result["properties"])
        return result
    if isinstance(node, list):
        return [_provider_schema_nodes(value) for value in node]
    return node


class OpenAIResponses:
    """Official OpenAI SDK adapter for the Responses API.

    The SDK is imported lazily so the deterministic mock path remains usable
    without installing the provider dependency. Credentials are read only from
    the process environment and are never written to request artifacts.
    """

    def __init__(self, *, api_key=None, base_url=None, model=None,
                 reasoning_effort=None, actor_authorization=None, timeout=None, client=None):
        self.model = model or os.environ.get("CORE_FORGE_OPENAI_MODEL", "gpt-5.6-sol")
        self.reasoning_effort = reasoning_effort or os.environ.get(
            "CORE_FORGE_OPENAI_REASONING_EFFORT", "high")
        self.base_url = base_url or os.environ.get("CORE_FORGE_OPENAI_BASE_URL")
        self.actor_authorization = actor_authorization or os.environ.get(
            "CORE_FORGE_OPENAI_ACTOR_AUTHORIZATION")
        timeout_value = timeout or os.environ.get("CORE_FORGE_OPENAI_TIMEOUT", "600")
        try:
            self.timeout = float(timeout_value)
        except (TypeError, ValueError) as exc:
            raise ProviderCallError("CORE_FORGE_OPENAI_TIMEOUT must be a positive number") from exc
        if self.timeout <= 0:
            raise ProviderCallError("CORE_FORGE_OPENAI_TIMEOUT must be a positive number")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ProviderCallError(
                    "OpenAI provider requires the official 'openai' package") from exc
            key = api_key or os.environ.get("CORE_FORGE_OPENAI_API_KEY")
            if not key:
                raise ProviderCallError("CORE_FORGE_OPENAI_API_KEY is required")
            options = {"api_key": key, "max_retries": 0}
            if self.base_url:
                options["base_url"] = self.base_url
            if self.actor_authorization:
                options["default_headers"] = {
                    "x-openai-actor-authorization": self.actor_authorization}
            options["timeout"] = self.timeout
            verify_ssl = os.environ.get("CORE_FORGE_OPENAI_VERIFY_SSL", "true").lower()
            if verify_ssl in {"0", "false", "no"}:
                try:
                    import httpx
                except ImportError as exc:
                    raise ProviderCallError(
                        "CORE_FORGE_OPENAI_VERIFY_SSL=false requires httpx") from exc
                options["http_client"] = httpx.Client(
                    verify=False, trust_env=True, timeout=self.timeout)
            client = OpenAI(**options)
        self.client = client

    @staticmethod
    def _response_text(response):
        text = getattr(response, "output_text", None)
        if text:
            return text
        output = getattr(response, "output", None)
        if isinstance(output, list):
            for item in output:
                content = getattr(item, "content", None)
                if isinstance(content, list):
                    for part in content:
                        value = getattr(part, "text", None)
                        if value:
                            return value
        raise ProviderCallError("Responses API returned no output text")

    @staticmethod
    def _transient_error(exc):
        status = getattr(exc, "status_code", None)
        if status is None:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
        if status in {408, 409, 429, 500, 502, 503, 504}:
            return True
        transient_names = {"APIConnectionError", "APITimeoutError"}
        return (isinstance(exc, (ConnectionError, TimeoutError)) or
                any(cls.__name__ in transient_names for cls in type(exc).__mro__))

    @staticmethod
    def _transient_retry_config():
        try:
            retries = int(os.environ.get("CORE_FORGE_OPENAI_TRANSIENT_RETRIES", "5"))
        except (TypeError, ValueError):
            retries = 5
        try:
            base_seconds = float(os.environ.get("CORE_FORGE_OPENAI_RETRY_BASE_SECONDS", "15"))
        except (TypeError, ValueError):
            base_seconds = 15.0
        return max(0, retries), max(0.0, base_seconds)

    def __call__(self, request):
        schema = _responses_schema(request["output_schema"])
        if (request["role"] in ("P1", "P2") and
                ("parameters" in schema["properties"] or "parameter_grid" in schema["properties"])):
            parameter_key = "parameters" if "parameters" in schema["properties"] else "parameter_grid"
            schema["properties"][parameter_key] = {"type": "string"}
        kwargs = {
            "model": self.model,
            "store": False,
            "instructions": request["system"] + (
                "\nProvider adapter note: parameters (or legacy parameter_grid) must be a JSON-encoded string. "
                "parameters maps CF_ macro names to ONE positive integer each (or {}); "
                "legacy parameter_grid maps names to arrays. Do not include symbolic values."
                if request["role"] in ("P1", "P2") else ""),
            "input": dumps(request["input"]),
            "reasoning": {"effort": self.reasoning_effort},
        }
        kwargs["text"] = {"format": {"type": "json_schema", "name":
                                       f"{request['role'].lower()}_output",
                                       "schema": schema, "strict": True}}
        max_retries, retry_base_seconds = self._transient_retry_config()
        retry_number = 0
        while True:
            try:
                response = self.client.responses.create(**kwargs)
                break
            except Exception as exc:
                transient = self._transient_error(exc)
                if transient and retry_number < max_retries:
                    time.sleep(retry_base_seconds * (2 ** retry_number))
                    retry_number += 1
                    continue
                failure = ProviderCallError(
                    f"OpenAI Responses call failed: {type(exc).__name__}: {str(exc)[:500]}")
                status = getattr(exc, "status_code", None)
                failure.retryable = transient or not (isinstance(status, int) and 400 <= status < 500)
                raise failure from exc
        return ProviderResult(
            output=self._response_text(response),
            metadata={"mode": "openai_responses", "provider": "OpenAI",
                      "model": getattr(response, "model", self.model),
                      "response_id": getattr(response, "id", None),
                      "usage": _usage_dict(getattr(response, "usage", None)),
                      "reasoning_effort": self.reasoning_effort})


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _drop_null_fields(value):
    if isinstance(value, dict):
        return {key: _drop_null_fields(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_null_fields(item) for item in value]
    return value


def _coerce_provider_output(value):
    value = _drop_null_fields(value)
    if isinstance(value, dict) and isinstance(value.get("parameters"), str):
        value["parameters"] = json.loads(value["parameters"])
    if isinstance(value, dict) and isinstance(value.get("parameter_grid"), str):
        try:
            value["parameter_grid"] = json.loads(value["parameter_grid"])
        except json.JSONDecodeError:
            pass
    return value


def prompt(role):
    section = PROMPT_SECTIONS[role]
    document = (ROOT / "doc/01_architecture_and_prompts.md").read_text()
    match = re.search(r"^### " + re.escape(section) + r"[^\n]*\n\n```text\n(.*?)\n```", document, re.M | re.S)
    if match is None:
        raise ValueError(f"missing role prompt: {role}")
    return match[1]


def code_view(source, role, entry="gemm_f32", language="c"):
    """Preserve entry-local logic and lexical dependencies, without alias proofs."""
    data = source.encode()
    tree = Parser(Language((tree_sitter_cpp if language == "cpp" else tree_sitter_c).language())).parse(data)
    nodes = list(walk(tree.root_node))
    def text(node):
        return data[node.start_byte:node.end_byte].decode()
    def identifiers(node):
        return set(re.findall(r"\b[A-Za-z_]\w*\b", text(node)))
    functions, definitions = {}, {}
    includes = []
    for node in nodes:
        if node.type == "function_definition":
            decl = node.child_by_field_name("declarator")
            while decl is not None and decl.type != "identifier":
                decl = decl.child_by_field_name("name") if decl.type == "qualified_identifier" else decl.child_by_field_name("declarator")
            if decl is not None:
                functions[text(decl)] = node
        elif node.type in ("preproc_def", "preproc_function_def"):
            name = node.child_by_field_name("name")
            if name is not None:
                definitions[f"{text(name)}@{node.start_byte}"] = node
        elif node.type == "preproc_include":
            includes.append(text(node))
        elif node.type in ("declaration", "type_definition"):
            # Only file-scope declarations (possibly inside preprocessor guards).
            parent = node.parent
            while parent is not None and (parent.type.startswith("preproc_") or parent.type in ("declaration_list", "namespace_definition", "linkage_specification", "template_declaration")):
                parent = parent.parent
            if parent is not None and parent.type == "translation_unit":
                for child in node.children_by_field_name("declarator"):
                    decl = child
                    if decl.type == "init_declarator":
                        decl = decl.child_by_field_name("declarator")
                    while decl is not None and decl.type not in ("identifier", "type_identifier"):
                        decl = decl.child_by_field_name("declarator")
                    if decl is not None:
                        definitions[text(decl)] = node
    if entry not in functions:
        return {"status": "unknown", "reason": "Kernel entry not recovered; no complete local context",
                "missing": [entry], "internal_layout": "unknown"}
    selected = {entry: functions[entry]}
    required = identifiers(functions[entry])
    changed = True
    while changed:
        changed = False
        for name, node in {**definitions, **functions}.items():
            if name.split("@")[0] in required and name not in selected:
                selected[name] = node
                required.update(identifiers(node))
                changed = True
    if language == "cpp":
        for name, node in list(selected.items()):
            parent = node.parent
            while parent is not None and parent.type != "translation_unit":
                if parent.type in ("namespace_definition", "template_declaration", "linkage_specification"):
                    selected[name] = parent
                parent = parent.parent
    unique = sorted({(n.start_byte, n.end_byte): n for n in selected.values()}.values(),
                    key=lambda n: n.start_byte)
    calls = sorted({text(n.child_by_field_name("function"))
                    for node in unique for n in walk(node)
                    if n.type == "call_expression" and n.child_by_field_name("function") is not None})
    loops, accesses = [], []
    for node in unique:
        for n in walk(node):
            if n.type in ("for_statement", "while_statement", "do_statement"):
                body = n.child_by_field_name("body")
                if body is not None:
                    loops.append(data[n.start_byte:body.start_byte].decode().strip())
            if n.type == "subscript_expression":
                accesses.append(text(n))
    conditions = []
    for node in unique:
        parent = node.parent
        while parent is not None:
            if parent.type in ("preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif"):
                conditions.append(text(parent).splitlines()[0])
            parent = parent.parent
    return {"status": "partial" if tree.root_node.has_error else "parsed",
            "reason": "Unexpanded macros/C parse errors; recovered local source retained" if tree.root_node.has_error else "Entry and lexical dependency closure",
            "entry": entry, "conditional_context": list(dict.fromkeys(conditions)), "includes": list(dict.fromkeys(includes)),
            "local_context": [{"line": n.start_point.row + 1, "kind": n.type, "text": text(n)} for n in unique],
            "loop_headers": list(dict.fromkeys(loops)),
            "array_accesses": list(dict.fromkeys(accesses))[:8],
            "access_summary": "First 8 unique expressions only; full accesses including pointers/intrinsics are retained in local_context",
            "calls_without_local_definition": [c for c in calls if c not in {name.split("@")[0] for name in selected}],
            "missing": ["Macro expansion and conditional compilation not evaluated"] if tree.root_node.has_error else [],
            "scope": "Preprocessor conditions/expansion not evaluated. Lexical dependencies only; indirect calls, external definitions, aliasing and runtime internal strides unknown. Read pointer/intrinsic/workspace logic in local_context.",
            "internal_layout": "unknown; infer only from the supplied implementation, not external tensor strides"}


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
    if len(older) > MAX_OLDER_HISTORY:
        omitted = older[:-MAX_OLDER_HISTORY + 1]
        older = [{"summary": "older history groups omitted after bounded compression",
                  "count": sum(row["count"] for row in omitted),
                  "first_round": omitted[0]["rounds"][0],
                  "last_round": omitted[-1]["rounds"][-1]}] + older[-MAX_OLDER_HISTORY + 1:]
    result = {"older": older, "recent": [{"round": e["round"], "route": e["supervisor"]["route_id"],
            "card": deepcopy(e["strategy"]), "outcomes": {k: v["outcome"] for k, v in e["workloads"].items()}}
            for e in recent]}
    for row, event in zip(result["recent"], recent):
        row["failures"] = deepcopy(event.get("failure_summaries", {}))
        row["measurements"] = {label: [{k: v for k, v in m.items() if k != "perf"} for m in ms]
                               for label, ms in event.get("measurements", {}).items()}
    if role == "Coder":
        # Only this round's selected card is supplied in full to Coder.
        for row in result["recent"]:
            row["reason"] = row.pop("card").get("reason")
        for row in result["older"]:
            for key in ("algorithm", "layout", "changes"):
                row.pop(key, None)
    return result


def measurement_summary(result):
    timing = result.get("timing", {})
    values = timing.get("candidate_ns", [])
    median = timing.get("candidate_median_ns")
    return {"median_ns": median,
            "sample_count": len(values),
            "min_ns": min(values) if values else None,
            "max_ns": max(values) if values else None,
            "mad_percent": 100*statistics.median(abs(x-median) for x in values)/median if values and median else None}


def confirmation_feedback(admission):
    """Supervisor-only factual comparison magnitudes; no new admission thresholds."""
    feedback = []
    for event in admission.get("history", [])[-3:]:
        for label, outcome in event.get("outcomes", {}).items():
            pairs = []
            for comparison in outcome.get("comparisons", []):
                best, candidate = comparison.get("best", {}), comparison.get("candidate", {})
                a, b = measurement_summary(best), measurement_summary(candidate)
                if a["median_ns"] and b["median_ns"]:
                    pairs.append({"order": comparison.get("order"), "parent": a, "candidate": b,
                                  "improvement_percent": 100*(1-b["median_ns"]/a["median_ns"])})
            if pairs:
                feedback.append({"workload": label, "source_sha256": event.get("candidate"),
                                 "status": outcome.get("status"), "comparisons": pairs,
                                 "interpretation": "Acceptance is separate from effect size; sample spread is descriptive, not a significance test."})
    return feedback


def diagnostic_feedback(state, admission):
    """Role-safe prior hypotheses and bound counter changes; no timing/adjudication."""
    rows = []
    for event in state.get("history", [])[-3:]:
        diagnostics = {}
        for label, measurements in event.get("measurements", {}).items():
            parent = event.get("parent_versions", {}).get(label)
            if not parent or not measurements:
                continue
            measured = measurements[0]
            old = parent_perf(admission, parent, label)["diagnostics"].get("candidate", {})
            new = measured.get("perf", {}).get("candidate", {})
            if old.get("source_sha256") != parent:
                old = {"status": "unknown", "reason": "parent perf source binding unavailable or mismatched"}
            if new.get("source_sha256") != measured.get("source_sha256"):
                new = {"status": "unknown", "reason": "candidate perf source binding unavailable or mismatched"}
            diagnostics[label] = {"parent_sha256": parent, "candidate_sha256": measured.get("source_sha256"),
                                  "comparison": round_loop.accept.harness.perf_harness.compare(old, new)}
        rows.append({"round": event["round"], "route_id": event["supervisor"]["route_id"],
                     "hypothesis": event.get("supervisor", {}).get("plan_basis"),
                     "diagnostics": diagnostics,
                     "mechanism_verdict": "unknown; counters alone do not establish causal support; assess against the stated prediction"})
    return rows


def validate_basis(basis, payload):
    if basis is None:
        return
    if basis.mode not in ("evidence", "exploration"):
        raise ValueError("basis mode must be evidence or exploration")
    if basis.mode == "evidence" and not basis.evidence_refs:
        raise ValueError("evidence-based decision requires request references")
    for reference in basis.evidence_refs:
        if not reference.startswith("/input/"):
            raise ValueError("basis reference must be an /input JSON pointer")
        node = {"input": payload}
        try:
            for part in reference[1:].split("/"):
                key = part.replace("~1", "/").replace("~0", "~")
                node = node[int(key)] if isinstance(node, list) else node[key]
        except (KeyError, ValueError, TypeError, IndexError):
            raise ValueError("basis reference absent from request") from None
    for name in ("observation", "hypothesis", "expected_observation", "alternative", "selection_reason", "previous_assessment"):
        if not getattr(basis, name).strip():
            raise ValueError("basis statements must be nonempty")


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
        facts[f"{label}.best.perf"] = round_loop.accept.harness.perf_harness.compact(deepcopy(result.get(
            "perf", {"status": "unknown", "reason": "perf diagnostics not collected"})))
    return facts


def task_view(task):
    keys = tuple(getattr(task, "SHAPE_KEYS", ("M", "N", "K")))
    tensor_shapes = getattr(task, "TENSOR_SHAPES", {})
    buffers = {}
    for name, access in task.ARGS:
        if access not in ("in", "out"):
            continue
        dims = tensor_shapes.get(name)
        workloads = {}
        for variant in task.VARIANTS:
            shape = [variant[d] for d in dims] if dims else "unknown"
            strides = "unknown"
            if isinstance(shape, list):
                step = 1
                strides = []
                for size in reversed(shape):
                    strides.insert(0, step)
                    step *= max(size, 1)
            workloads[variant["label"]] = {"shape": shape, "stride": strides}
        buffers[name] = {"access": "read" if access == "in" else "write",
                         "shape": list(dims) if dims else "unknown", "workloads": workloads,
                         "stride_unit": "elements", "dtype": "float32", "itemsize_bytes": 4,
                         "layout": "contiguous row_major",
                         "broadcast": name in getattr(task, "BROADCAST_BUFFERS", ()), "transpose": False,
                         "provenance": "task.TENSOR_SHAPES and workload; external ABI only" if dims else "unknown"}
    return {"name": getattr(task, "TASK_NAME", "GEMM_01"),
            "operator": getattr(task, "OPERATOR", "gemm"),
            "semantics": getattr(task, "SEMANTICS", "C[M,N] = A[M,K] @ B[K,N]; no transpose"),
            "dtype": "float32", "layout": "contiguous row_major", "shape_keys": keys,
            "workloads": task.VARIANTS, "buffers": buffers,
            "algorithm_routes": algorithm_routes.contract(task),
            "tolerance": task.TOLERANCE,
            "seeds": {"correctness_base": round_loop.accept.harness.BASE_SEED,
                      "correctness_groups": round_loop.accept.harness.N_CORRECT,
                      "per_workload_offset": 100, "per_group_offset": 7,
                      "timing": round_loop.accept.harness.TIMING_SEED}}


def optimization_contract(state, role="Supervisor"):
    return {
        "budget": {"total_rounds": state["budget"], "current_round": state["round"] + 1,
                   "remaining_rounds_including_current": state["budget"] - state["round"],
                   "remaining_rounds_after_current": state["budget"] - state["round"] - 1},
        "objective": {"implementation_policy": round_loop.accept.harness.candidate_policy.POLICY, "metric": "PyTorch CPU median latency / candidate median latency",
            "target": "Strictly exceed 1.0; maximize the confirmed speedup within this finite budget, not merely match PyTorch CPU.",
            "comparison": "This exact task/workload/tolerance on the same CPU resources and thread count; include internal packing/conversion/allocation costs.",
            "constraints": "One plan and one candidate per round. Harness owns correctness, double confirmation, incremental admission, best protection and the fixed budget; no extra rounds or altered timing/tests.",
            "role_scope": {"Supervisor": "Allocate the remaining rounds using measured evidence.", "P3": "Select an allowed route; do not produce code or a micro-optimization plan.", "P1": "Optimize computation in the fixed route.", "P2": "Optimize memory/layout in the fixed route.", "Coder": "Implement only the fixed plan; do not independently change route or strategy."}[role]}}


def build_request(role, state, admission, directory, environment, *, decision=None, card=None,
                  budget=None, errors=None, single_candidate=True, stage="before_route"):
    if role not in BUDGETS:
        raise ValueError("role unavailable in single-thread stage")
    task, profile, _, flags, _, context = environment
    language = "cpp" if "-std=c++17" in flags else "c"
    hardware = hw_probe.role_view(profile["profile"], role, threads=1, available_cpus=context["cpus"])
    # Full compiler banners/probe stdout are provenance, not useful request input.
    if "toolchain" in hardware:
        original = hardware["toolchain"]
        hardware["toolchain"] = {"fixed_flags": flags, "language": "c++17" if language == "cpp" else "c11",
            ("c++" if language == "cpp" else "c"): {"path": original.get("c++" if language == "cpp" else "c", {}).get("path"),
                  "compile_run": original.get("c++" if language == "cpp" else "c", {}).get("compile_run", {}).get("ok")}}
    payload = {"task": task_view(task), "hardware": hardware,
               "round": state["round"] + 1, "round_budget": state["budget"],
               "facts": facts_from(state, admission), "workloads": {},
               "history": history_view(state, role, decision)}
    if role == "P3":
        if decision is None or decision.get("route_selection_required") is not True:
            raise ValueError("P3 requires a separate route selection request")
        payload = {"task": task_view(task), "hardware": hardware, "history": {"older": [], "recent": [
                       {"round": event["round"], "route_id": event["supervisor"]["route_id"],
                        "reason": event.get("route_decision", {}).get("selected", {}).get("reason", "unknown")}
                       for event in state["history"][-3:]]},
                   "parent": decision["parent"],
                   "parent_versions": parent_versions(admission, directory, decision["parent"]),
                   "perf": {label: parent_perf(admission, row[decision["parent"]], label)
                            for label, row in admission["workloads"].items()},
                   "previous_routes": {label: row.get("algorithm_route") for label, row in state["workloads"].items()},
                   "excluded_routes": sorted({row["route_id"] for row in state["workloads"].values()
                                              if decision["action"] == "switch" and row["route_id"]})}
        payload["diagnostic_feedback"] = diagnostic_feedback(state, admission)
        payload["optimization_contract"] = optimization_contract(state, role)
        contract = algorithm_routes.Selection.model_json_schema()
        contract["properties"]["task"]["enum"] = [getattr(task, "TASK_NAME", "GEMM_01")]
        if not getattr(task, "OPEN_ALGORITHM_ROUTES", False):
            contract["properties"]["route_id"]["enum"] = [
                row["route_id"] for row in payload["task"]["algorithm_routes"]["candidates"]
                if row["available"] and row["route_id"] not in payload["excluded_routes"]]
        request = {"role": role, "system": prompt(role), "input": payload,
                   "output_schema": contract}
        mode = state.get("execution_config", {}).get("topo_mode", "off")
        ablation.topo_projection(request, mode, anchor=state.get("topology_anchor"), xray=state.get("topo_xray"))
        if mode == "full":
            ablation.add_execution_policy_schema(request["output_schema"], topo_xray.allowed_thread_tiers(
                state.get("execution_config", {}).get("cores", [])))
        return fit_budget(request, BUDGETS[role] if budget is None else budget)
    if decision and decision.get("algorithm_route"):
        payload["fixed_algorithm_route"] = deepcopy(decision["algorithm_route"])
    knowledge = acle_knowledge.role_view(role)
    if knowledge:
        payload["acle_intrinsics"] = knowledge
    if role == "Supervisor" and admission.get("start_construction"):
        payload["start_construction"] = deepcopy(admission["start_construction"])
    if role == "Supervisor":
        payload["evidence_contract"] = {
            "fact": "copy one exact key from input.facts; do not rename or paraphrase it",
            "value": "copy the corresponding input.facts value exactly",
        }
    for label, row in state["workloads"].items():
        payload["workloads"][label] = {k: deepcopy(row[k]) for k in
            ("versions", "route_id", "no_improvement_streak", "must_switch_route")}
        payload["workloads"][label]["version_metadata"] = {
            cid: version_metadata(admission, cid, label) for cid in set(row["versions"].values())}
    if role == "Supervisor":
        if stage not in ("before_route", "after_route"):
            raise ValueError("unknown Supervisor stage")
        payload["confirmation_feedback"] = confirmation_feedback(admission)
        payload["diagnostic_feedback"] = diagnostic_feedback(state, admission)
        payload["stage"] = stage
        payload["route_selection_required"] = any(not row.get("algorithm_route") for row in state["workloads"].values())
        if stage == "before_route":
            payload["bound_routes"] = {label: row.get("algorithm_route") for label, row in state["workloads"].items()}
        else:
            if not decision or not decision.get("algorithm_route"):
                raise ValueError("after_route requires a Harness-bound route")
            payload["parent"] = decision["parent"]
            payload["parent_versions"] = parent_versions(admission, directory, decision["parent"])
            payload["selection"] = deepcopy(decision["algorithm_route"])
            payload["before_route_decision"] = deepcopy(decision["before_route_decision"])
            payload["route_selection_required"] = False
        contract = (Dispatch if stage == "after_route" else Decision).model_json_schema()
        evidence_schema = contract["$defs"]["Evidence"]["properties"]
        evidence_schema["fact"] = {"type": "string", "enum": [
            key for key, value in payload["facts"].items()
            if type(value) in (int, float, bool)]}
        evidence_schema["value"] = {"anyOf": [{"type": "number"}, {"type": "boolean"}]}
        contract["$defs"].pop("JsonValue", None)
    else:
        if decision is None or (role != "Coder" and role != decision["planner"]):
            raise ValueError("only the selected Planner may receive this round")
        payload["focus"] = decision["focus"]
        payload["parent"] = decision["parent"]
        payload["parent_versions"] = parent_versions(admission, directory, decision["parent"])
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
            payload["plan_basis"] = decision.get("plan_basis")
            if single_candidate:
                payload["strategy"].pop("parameter_grid")
                payload["strategy"]["parameters"] = {k: v[0] for k, v in card.parameter_grid.items()}
            if errors and errors.get("failed_source"):
                payload["sources"] = {sweep.sha256(errors["failed_source"]): errors["failed_source"]}
                errors = {k: v for k, v in errors.items() if k != "failed_source"}
            else:
                payload["sources"] = sources
            payload["interface"] = {"prototype": task.PROTOTYPE, "entry": task.KERNEL_ENTRY,
                "operator": getattr(task, "OPERATOR", "gemm"), "language": "c++17" if language == "cpp" else "c11",
                "timing": "native shared driver; internal packing/conversion included; no harness changes"}
            payload["errors"] = errors or {
                "status": "unknown", "reason": "No compiler/perf diagnostics collected for this parent"}
            contract = CODER.json_schema()
            contract["$defs"]["Code"]["properties"]["language"]["enum"] = [language]
        else:
            payload["code"] = {cid: code_view(text, role, task.KERNEL_ENTRY, language) for cid, text in sources.items()}
            if single_candidate:
                payload.pop("facts")
                payload.pop("workloads")
                payload.pop("round_budget")
                payload["parent_metadata"] = {label: version_metadata(admission, cid, label)
                                              for label, cid in payload["parent_versions"].items()}
                payload["perf"] = {label: parent_perf(admission, cid, label)
                                   for label, cid in payload["parent_versions"].items()}
                payload["diagnostic_feedback"] = diagnostic_feedback(state, admission)
                relevant = history_view(state, role, decision)
                payload["history"] = {"older": [
                    {key: row[key] for key in ("algorithm", "changes", "count") if key in row}
                    for row in relevant["older"]], "recent": [
                    {"round": row["round"], "tried": row["card"].get("changes", ["No candidate proposed"]),
                     "parameters": row["card"].get("parameter_grid", {})}
                    for row in relevant["recent"]]}
                contract = PLANNER.json_schema()
                # Strict provider output always supplies a rationale string;
                # legacy local single-change plans may still omit it.
                contract["$defs"]["Plan"]["properties"]["coupling_reason"] = {"type": "string"}
                for schema in contract.get("$defs", {}).values():
                    properties = schema.get("properties", {})
                    if "task" in properties:
                        properties["task"]["enum"] = [getattr(task, "TASK_NAME", "GEMM_01")]
                    fixed = decision.get("algorithm_route")
                    if fixed and "route_id" in properties:
                        properties["route_id"]["enum"] = [fixed["route_id"]]
                        properties["algorithm_family"]["enum"] = [fixed["family"]]
            else:
                contract = sweep.CARD.json_schema()
    payload["optimization_contract"] = optimization_contract(state, role)
    if role == "Coder":
        payload["candidate_constraints"] = round_loop.accept.harness.candidate_policy.model_contract()
    system = prompt(role)
    if language == "cpp":
        system += '\nThis run uses C++17 candidates (language="cpp"). Export the exact task entry with extern "C". Preserve the fixed ABI, plan and timing scope; Full source only for Coder.'
    topo_mode = state.get("execution_config", {}).get("topo_mode", "off")
    if state.get("execution_config", {}).get("threads", 1) > 1 or topo_mode != "off":
        system += "\nOpenMP is permitted for this multicore probe, including #include <omp.h> and OpenMP pragmas. External optimized libraries remain forbidden."
    request = {"role": role, "system": system, "output_schema": contract, "input": payload}
    mode = state.get("execution_config", {}).get("topo_mode", "off")
    ablation.topo_projection(request, mode, anchor=state.get("topology_anchor"), xray=state.get("topo_xray"))
    if mode == "full" and role in {"Supervisor", "P1", "P2", "Coder"}:
        ablation.add_execution_policy_schema(request["output_schema"], topo_xray.allowed_thread_tiers(
            state.get("execution_config", {}).get("cores", [])))
    return fit_budget(request, BUDGETS[role] if budget is None else budget)


def evidence_catalog(payload):
    """Bounded real request pointers; section references remain available."""
    groups, details = [], []
    preferred = {"text", "per_call", "improvement_percent", "change_percent", "vector_length_bytes", "size"}
    def visit(value, path="/input", depth=0):
        if depth == 1:
            groups.append(path)
        if path.rsplit("/", 1)[-1] in preferred:
            details.append(path)
        if depth < 9:
            items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else []
            for key, child in items:
                escaped = str(key).replace("~", "~0").replace("/", "~1")
                visit(child, path+"/"+escaped, depth+1)
    visit(payload)
    return list(dict.fromkeys(groups+details))[:96]


def fit_budget(request, budget):
    """Reference budgets are soft; never truncate required source or task state."""
    if type(budget) is not int or budget < 1:
        raise ValueError("input token budget must be a positive integer")
    basis_schema = request.get("output_schema", {}).get("$defs", {}).get("DecisionBasis")
    if basis_schema is not None:
        basis_schema["properties"]["evidence_refs"]["items"]["enum"] = evidence_catalog(request["input"])
    encoding = token_encoding()
    count = lambda: len(encoding.encode(dumps(request), disallowed_special=()))
    before = count()
    actions = []
    if before > budget:
        for row in request["input"].get("history", {}).get("recent", []):
            if "card" not in row:
                continue
            card = row["card"]
            row["card"] = {k: card[k] for k in
                ("planner", "status", "algorithm", "layout", "changes", "reason") if k in card}
        actions.append("recent cards compressed; directions/outcomes/reasons retained")
    after = count()
    request["budget"] = {"reference": budget, "before": before, "input_tokens_estimate": after,
        "method": "cl100k_base when cached, otherwise UTF-8/4 fallback; serialized request excluding budget metadata",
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
        key = "Supervisor.after_route" if request["role"] == "Supervisor" and request["input"].get("stage") == "after_route" else request["role"]
        if key not in self.responses:
            raise ValueError(f"mock response missing: {request['role']}")
        return deepcopy(self.responses[key])


def load_mock(path):
    responses = json.loads(path.read_text())
    if not isinstance(responses, dict) or set(responses) - (set(BUDGETS) | {"Supervisor.after_route"}):
        raise ValueError("mock fixture must map supported roles to output JSON")
    code = responses.get("Coder", {})
    if isinstance(code, dict) and "source_file" in code:
        if "source" in code:
            raise ValueError("mock Coder must choose source or source_file")
        code["source"] = (path.parent / code.pop("source_file")).resolve().read_text()
    return LocalMock(responses)


class RoleRound:
    """One callable boundary; transcripts are artifacts, never execution authority."""
    def __init__(self, call, *, enable_preflight=False, single_candidate=True, retry_context=None):
        self.call = call
        self.enable_preflight = enable_preflight
        self.single_candidate = single_candidate
        self.retry_context = retry_context
        self._retry_prefix = []

    def prepare(self, state, admission, directory, environment, output, *, preflight=None):
        # Stable attempt numbers allow inspecting/retrying rejected model responses.
        base = output / f"requests_round_{state['round'] + 1:02d}"
        base.mkdir(exist_ok=True)
        attempt = 1
        while (base / f"attempt_{attempt:02d}").exists():
            attempt += 1
        target = base / f"attempt_{attempt:02d}"
        target.mkdir()
        records = []
        provider_usage = {}
        self.final_failure = None
        self.coder_blocked = False
        self.preflight_repair_count = 0
        self.runtime_repair_count = 0
        self.attempt_count = attempt
        self.target = target

        def write_calls():
            (target / "calls.jsonl").write_text("".join(dumps(r) + "\n" for r in records))

        # Only live, validated decision prefixes are reusable. Disk transcripts
        # remain evidence, never execution authority; Coder/repairs are not cached.
        scope = dumps({"state": state, "admission": admission,
                       "context": environment[5], "provider": self.retry_context})
        cursor = 0
        pending = None

        def invoke(role, validator, *, artifact_role=None, **kwargs):
            nonlocal cursor, pending
            # Reaching the next stage means the caller accepted the previous
            # stage's semantic checks (facts, route, parent, plan bindings).
            if pending is not None:
                self._retry_prefix.append(pending)
                pending = None
            if role == "Coder":
                prior_calls = sum(
                    json.loads(line).get("role") == "Coder"
                    for ledger in base.glob("attempt_*/calls.jsonl")
                    for line in ledger.read_text().splitlines())
                if prior_calls >= 3:
                    raise ValueError("Coder call budget exhausted across attempts (3, including provider failures)")
            request = build_request(role, state, admission, directory, environment, single_candidate=self.single_candidate, **kwargs)
            artifact_role = artifact_role or role
            (target / f"{artifact_role}.request.json").write_text(
                json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            start = time.monotonic()
            start_epoch = time.time()
            start_ns = time.monotonic_ns()
            elapsed = time.monotonic() - start
            try:
                key = dumps({"scope": scope, "role": artifact_role,
                             "request": {k: v for k, v in request.items() if k != "budget"}})
                cached = self._retry_prefix[cursor] if cursor < len(self._retry_prefix) else None
                if role != "Coder" and cached is not None and cached["key"] == key:
                    result = ProviderResult(deepcopy(cached["response"]), {
                        "mode": cached["mode"], "reused": True,
                        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                        "reused_from": cached["origin"]})
                else:
                    del self._retry_prefix[cursor:]
                    result = self.call(deepcopy(request))
                cursor += 1
            except Exception as exc:
                elapsed = time.monotonic() - start
                records.append({"role": role, "artifact_role": artifact_role, "status": "error", "elapsed_seconds": elapsed,
                    "started_at_epoch_seconds": start_epoch, "ended_at_epoch_seconds": time.time(),
                    "started_monotonic_ns": start_ns, "ended_monotonic_ns": time.monotonic_ns(),
                    "provider_retry_count": 0, "validation_status": "not_available",
                    "input": request["budget"], "provider": type(self.call).__name__,
                    "error_type": type(exc).__name__, "error": str(exc)[:500]})
                write_calls()
                failure = ProviderCallError(f"{role} provider call failed: {str(exc)[:500]}")
                failure.retryable = getattr(exc, "retryable", True)
                records[-1]["retryable"] = failure.retryable
                write_calls()
                raise failure from exc
            elapsed = time.monotonic() - start
            if isinstance(result, ProviderResult):
                response, metadata = result.output, result.metadata
            else:
                response, metadata = result, {"mode": "local_call", "usage": None}
            usage = metadata.get("usage") if isinstance(metadata, dict) else None
            if usage:
                request["budget"]["provider_input_tokens"] = usage.get("input_tokens")
                provider_usage[artifact_role] = usage
            (target / f"{artifact_role}.request.json").write_text(
                json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            (target / f"{artifact_role}.response.json").write_text(dumps(response) + "\n")
            records.append({"role": role, "artifact_role": artifact_role,
                "status": "ok", "elapsed_seconds": elapsed,
                "started_at_epoch_seconds": start_epoch, "ended_at_epoch_seconds": time.time(),
                "started_monotonic_ns": start_ns, "ended_monotonic_ns": time.monotonic_ns(),
                "provider_elapsed_seconds": metadata.get("provider_elapsed_seconds", elapsed),
                "reused": metadata.get("reused", False),
                "reused_from": metadata.get("reused_from"),
                "input": request["budget"],
                "output_tokens_estimate": len(token_encoding().encode(
                    response if isinstance(response, str) else dumps(response), disallowed_special=())),
                "provider_output_tokens": usage.get("output_tokens") if usage else None,
                "provider_total_tokens": usage.get("total_tokens") if usage else None,
                "provider": metadata.get("provider", "local") if isinstance(metadata, dict) else "local",
                "model": metadata.get("model") if isinstance(metadata, dict) else None,
                "response_id": metadata.get("response_id") if isinstance(metadata, dict) else None,
                "mode": metadata.get("mode", "local_call") if isinstance(metadata, dict) else "local_call"})
            write_calls()
            validation_value = response
            if isinstance(response, str):
                try:
                    validation_value = _coerce_provider_output(json.loads(response))
                except json.JSONDecodeError:
                    return validator.validate_json(response)
            else:
                validation_value = _coerce_provider_output(response)
            if role in {"P1", "P2", "P3"}:
                validation_value = bind_task_identity(
                    validation_value, getattr(environment[0], "TASK_NAME", "GEMM_01"))
            try:
                validated = validator.validate_python(validation_value)
                basis = getattr(validated, "basis", None)
                validate_basis(basis, request["input"])
                if metadata.get("mode") == "openai_responses" and role in ("Supervisor", "P3", "P1", "P2") and getattr(validated, "status", None) != "decline" and basis is None:
                    raise ValueError("real decision/plan requires structured basis")
                records[-1]["validation_status"] = "ok"
                if role != "Coder" and not metadata.get("reused"):
                    pending = {"key": key, "response": deepcopy(response),
                               "mode": metadata.get("mode", "local_call"),
                               "origin": str((target / f"{artifact_role}.response.json").relative_to(output))}
                return validated
            except ValueError:
                records[-1]["validation_status"] = "rejected"
                raise
            finally:
                records[-1]["provider_retry_count"] = 0
                write_calls()
        try:
            decision = invoke("Supervisor", TypeAdapter(Decision))
            facts = facts_from(state, admission)
            validate_evidence(decision, facts)
            routing = decision.model_dump(include=set(round_loop.Supervisor.model_fields))
            if any(row.get("must_switch_route") for row in state["workloads"].values()) and routing["action"] != "switch":
                raise ValueError("Supervisor must request a route switch")
            if routing["action"] == "switch" and routing["parent"] not in ("start", "best"):
                raise ValueError("switch must restart from start or best")
            needs_route = routing["action"] == "switch" or any(
                not row.get("algorithm_route") for row in state["workloads"].values())
            parents = parent_versions(admission, directory, routing["parent"])
            before = decision.model_dump()
            dispatch = None
            if needs_route:
                if any(routing[key] is not None for key in ("planner", "focus", "route_id")):
                    raise ValueError("before route selection, Planner/focus/route_id must be null")
                selection = invoke("P3", TypeAdapter(algorithm_routes.Selection),
                                   decision={**routing, "route_selection_required": True})
                selected = algorithm_routes.validate(environment[0], selection)
                if routing["action"] == "switch" and any(row["route_id"] == selected["route_id"] for row in state["workloads"].values()):
                    raise ValueError("switch requires a different route_id")
                routing.update(route_id=selected["route_id"], algorithm_route=selected,
                               before_route_decision=before)
                dispatch = invoke("Supervisor", TypeAdapter(Dispatch), artifact_role="Supervisor.after_route",
                                  stage="after_route", decision=routing)
                validate_evidence(dispatch, facts)
                routing.update(planner=dispatch.planner, focus=dispatch.focus)
            else:
                selected = next(iter(state["workloads"].values()))["algorithm_route"]
                if routing["route_id"] != selected["route_id"]:
                    raise ValueError("P1/P2 cannot change the fixed algorithm route")
                round_loop.Supervisor.model_validate(routing)
            # Verify live immutable snapshots even when a decision prefix was reused.
            if parent_versions(admission, directory, routing["parent"]) != parents:
                raise ValueError("parent binding changed during decision")
            routing["algorithm_route"] = selected
            routing["route_selection_required"] = needs_route
            routing["route_decision"] = {
                **algorithm_routes.contract(environment[0]), "selected": selected,
                "parent_versions": parents, "before_route": before,
                "p3_called": needs_route, "after_route": dispatch.model_dump() if dispatch else None,
                "after_route_called": needs_route}
            round_loop.validate_decision(state, routing)
            card = invoke(routing["planner"], PLANNER if self.single_candidate else sweep.CARD, decision=routing)
            if isinstance(card, Plan):
                routing["plan_basis"] = card.basis.model_dump() if card.basis else None
                if card.route_id != selected["route_id"] or card.algorithm_family != selected["family"]:
                    raise ValueError("P1/P2 plan differs from fixed algorithm route")
                card = card.strategy()
            task_name = getattr(environment[0], "TASK_NAME", "GEMM_01")
            if card.task != task_name:
                raise ValueError(f"strategy task {card.task} differs from selected task {task_name}")
            if card.parent != routing["parent"] or card.planner != routing["planner"]:
                raise ValueError("Supervisor and strategy must use the same parent and Planner")
            template = ""
            if isinstance(card, sweep.Strategy):
                code = invoke("Coder", CODER, decision=routing, card=card)
                if isinstance(code, Blocked):
                    self.coder_blocked = True
                    card = sweep.Decline(schema_version=1, task=getattr(environment[0], "TASK_NAME", "GEMM_01"), planner=card.planner,
                                         parent=card.parent, status="decline", reason="Coder blocked: " + code.reason)
                else:
                    if code.language != ("cpp" if "-std=c++17" in environment[3] else "c"):
                        raise ValueError("Coder language differs from run")
                    template = code.source
                    sweep.validate_template(card, template, round_loop.accept.harness.source_suffix(environment[3]))
                    if preflight is not None:
                        diagnostic = preflight(card, template)
                        if diagnostic is not None:
                            self.preflight_repair_count = 1
                            diagnostic = {**diagnostic,
                                          "source_sha256": sweep.sha256(template),
                                          "repair_attempt": 1, "failed_source": template,
                                          "instruction": "Repair this failed source once; preserve the chosen plan and ABI."}
                            repaired = invoke("Coder", CODER, artifact_role="Coder.repair_01",
                                              decision=routing, card=card, errors=diagnostic)
                            if isinstance(repaired, Blocked):
                                card = sweep.Decline(schema_version=1, task=getattr(environment[0], "TASK_NAME", "GEMM_01"),
                                    planner=card.planner, parent=card.parent, status="decline",
                                    reason="Coder repair blocked: " + repaired.reason)
                                self.final_failure = diagnostic
                                template = ""
                            else:
                                if repaired.language != code.language:
                                    raise ValueError("repair language differs from run")
                                template = repaired.source
                                sweep.validate_template(card, template, round_loop.accept.harness.source_suffix(environment[3]))
                                final_diagnostic = preflight(card, template)
                                if final_diagnostic is not None:
                                    self.final_failure = final_diagnostic
                                    card = sweep.Decline(schema_version=1, task=getattr(environment[0], "TASK_NAME", "GEMM_01"),
                                        planner=card.planner, parent=card.parent, status="decline",
                                        reason="Coder repair compile failed: " +
                                        final_diagnostic.get("reason", "unknown compiler error"))
                                    template = ""
            def update_status():
                total = sum(r["input"]["input_tokens_estimate"] + r.get("output_tokens_estimate", 0) for r in records)
                (target / "status.json").write_text(dumps({"status": "prepared", "total_tokens_estimate": total,
                    "over_round_reference": total > 10000, "provider_usage": provider_usage or None,
                    "preflight_repair_count": self.preflight_repair_count,
                    "runtime_repair_count": self.runtime_repair_count,
                    "final_failure": self.final_failure}) + "\n")
            def runtime_repair(failed_source, diagnostic):
                self.runtime_repair_count = 1
                feedback = {**diagnostic, "failed_source": failed_source,
                            "source_sha256": sweep.sha256(failed_source),
                            "instruction": "Repair this runtime failure once, preserving the fixed plan and ABI."}
                code = invoke("Coder", CODER, artifact_role="Coder.runtime_repair_01",
                              decision=routing, card=card, errors=feedback)
                if isinstance(code, Blocked):
                    self.final_failure = diagnostic
                    update_status()
                    return None
                if code.language != ("cpp" if "-std=c++17" in environment[3] else "c"):
                    raise ValueError("runtime repair language differs from run")
                failure = preflight(card, code.source) if preflight else None
                self.final_failure = failure
                update_status()
                return code.source if failure is None else None
            self.runtime_repair = runtime_repair
            self.update_status = update_status
            update_status()
            return routing, card, template, str(target.relative_to(output))
        except ProviderCallError as exc:
            (target / "status.json").write_text(dumps({"status": "provider_failed",
                "reason": str(exc), "provider_usage": provider_usage or None}) + "\n")
            raise
        except (ValueError, OSError, KeyError, TypeError) as exc:
            (target / "status.json").write_text(dumps({"status": "rejected", "reason": str(exc)}) + "\n")
            raise
