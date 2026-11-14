#!/usr/bin/env python3
"""Validate one strategy card, scan a small GEMM grid, and admit per-shape winners.

Requires an initialized acceptance state. A scan is not an iteration counter.
Only candidate-local positive integer macros are configurable; compiler flags,
workloads, correctness and timing remain owned by the existing harness.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

import accept

harness = accept.harness
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Parameter = Annotated[int, Field(strict=True, gt=0, le=2147483647)]
MAX_CONFIGURATIONS = 16


def preflight_compile(card, template, environment, timeout=5.0):
    """Compile one materialized configuration before spending the sweep budget."""
    task, profile, compiler, flags, _, _ = environment
    parameters = expand_grid(card)[0] if isinstance(card, Strategy) else {}
    source_text = materialize(template, parameters)
    with tempfile.TemporaryDirectory(prefix="coreforge-preflight-") as directory:
        source = Path(directory) / "candidate.c"
        output = Path(directory) / "candidate.so"
        source.write_text(source_text)
        command = [compiler, *harness.candidate_flags(flags), str(source), "-o", str(output), "-lm"]
        try:
            result = harness.run_process(command, timeout=timeout, stage="compile")
        except harness.StageError as exc:
            return {"status": "failed", "stage": exc.stage, "command": command,
                    "reason": exc.reason[-2000:]}
        if result.returncode:
            return {"status": "failed", "stage": "compile", "command": command,
                    "reason": (result.stderr or result.stdout or "compiler failed")[-2000:]}
    return None


class CardBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    task: Literal["GEMM_01"]
    planner: Literal["P1", "P2", "P3"]
    parent: Literal["start", "best", "exploration"]


class Strategy(CardBase):
    status: Literal["propose"]
    algorithm: Text
    layout: Text
    changes: Annotated[list[Text], Field(min_length=1)]
    coupling_reason: Optional[Text] = None
    parameter_grid: Annotated[dict[str, list[Parameter]], Field(max_length=8)]
    expected_impact: Text
    risks: Annotated[list[Text], Field(min_length=1)]
    validation: Text

    @model_validator(mode="after")
    def check_grid(self):
        if len(self.changes) > 1 and not self.coupling_reason:
            raise ValueError("combined changes require coupling_reason")
        for name, values in self.parameter_grid.items():
            if not re.fullmatch(r"CF_[A-Z][A-Z0-9_]*", name):
                raise ValueError("parameter names must be candidate-local CF_ macros")
            if not values or len(values) != len(set(values)):
                raise ValueError("parameter values must be nonempty and unique")
        if math.prod(map(len, self.parameter_grid.values())) > MAX_CONFIGURATIONS:
            raise ValueError(f"grid exceeds {MAX_CONFIGURATIONS} configurations")
        return self


class Decline(CardBase):
    status: Literal["decline"]
    reason: Text


CARD = TypeAdapter(Annotated[Union[Strategy, Decline], Field(discriminator="status")])


def expand_grid(card):
    names = sorted(card.parameter_grid)
    return [dict(zip(names, values)) for values in
            product(*(card.parameter_grid[name] for name in names))]


def materialize(template, parameters):
    """Validated integer macros configure the candidate without changing flags."""
    return "".join(f"#define {name} {value}\n" for name, value in sorted(parameters.items())) + template


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def scan(card, template, task, flags, evaluate, record):
    """Measure every grid point/shape; failed points never suppress later points."""
    winners = {}
    configurations = []
    for n, parameters in enumerate(expand_grid(card), 1):
        source = materialize(template, parameters)
        entry = {"record_type": "configuration", "id": f"config_{n:02d}",
                 "parameters": parameters, "source_sha256": sha256(source), "results": {}}
        for index, variant in enumerate(task.VARIANTS):
            label = variant["label"]
            row = evaluate(source, variant, index)
            entry["results"][label] = row
            if accept.valid_result(row, variant, index, flags):
                old = winners.get(label)
                if old is None or row["timing"]["candidate_median_ns"] < old["result"]["timing"]["candidate_median_ns"]:
                    winners[label] = {"configuration": entry["id"], "parameters": parameters,
                                      "source_sha256": entry["source_sha256"], "result": row}
        configurations.append(entry)
        record(entry)
    return configurations, winners


def admit_winners(state, winners, template, run, directory, task, evaluate, temporary):
    """Only grid winners enter admission; confirmations are still mandatory."""
    updated = deepcopy(state)
    for config in sorted({item["configuration"] for item in winners.values()}):
        selected = {label: item for label, item in winners.items() if item["configuration"] == config}
        sample = next(iter(selected.values()))
        source = temporary / "selected.c"
        source.write_text(materialize(template, sample["parameters"]))
        if accept.digest(source) != sample["source_sha256"]:
            raise accept.AdmissionError("selected configuration source differs")
        rows = {variant["label"]: selected[variant["label"]]["result"]
                if variant["label"] in selected else {"status": "not_evaluated",
                    "reason": "another configuration won this workload, or no valid configuration"}
                for variant in task.VARIANTS}
        candidate_run = {**run, "configuration": config, "parameters": sample["parameters"],
                         "source": {"path": str(directory / "candidates" / f"{sample['source_sha256']}.c"),
                                    "sha256": sample["source_sha256"]}}
        updated = accept.admit(updated, candidate_run, rows, source, directory, task, evaluate)
    return updated


def write_report(directory, run, configurations, winners, outcomes):
    lines = ["# GEMM_01 strategy sweep", "",
             f"状态：{run['strategy']['status']}；环境：{run['target']}；画像：{run['profile_id']}",
             f"线程：1；CPU：{run['cores']}；容差：{run['tolerance']}",
             f"分支/提交：{run['git_branch']} / {run['git_commit']}",
             "策略卡：[strategy.json](strategy.json)；模板：[candidates/template.c](candidates/template.c)",
             f"接纳报告：[{run['state_directory']}/report.md]({run['state_directory']}/report.md)", ""]
    if run["strategy"]["status"] == "decline":
        lines += [f"退卡原因：{run['strategy']['reason']}"]
    lines += ["| 配置 | 参数 | workload | candidate ms | 结果 |",
              "|---|---|---|---:|---|"]
    for config in configurations:
        for label, row in config["results"].items():
            failure = row.get("failure")
            ns = row.get("timing", {}).get("candidate_median_ns")
            result = f"{failure['stage']}: {failure['reason'].splitlines()[0][:200]}" if failure else "valid"
            lines.append(f"| {config['id']} | {config['parameters']} | {label} | "
                         f"{ns / 1e6 if ns else 'n/a'} | {result.replace('|', '/')} |")
    lines += ["", "| workload | 父版本 | 扫描选中配置 | 接纳结论 |", "|---|---|---|---|"]
    for label, parent in run["parent_versions"].items():
        selected = winners.get(label)
        lines.append(f"| {label} | {parent[:12]} | {selected['configuration'] if selected else 'none'} | "
                     f"{outcomes.get(label, 'no_valid_configuration; versions preserved')} |")
    lines += ["", "扫描最快只用于选择候选；接纳仍须与旧最优重新比较并确认提升。",
              "不同形状分别择优；退卡或全部配置失败保留原版本；本入口不维护搜索轮数。"]
    accept.atomic_write(directory / "report.md", "\n".join(lines) + "\n")


def validate_template(card, template, suffix):
    if isinstance(card, Strategy):
        if suffix != ".c":
            raise ValueError("this sweep accepts C templates only")
        for name in card.parameter_grid:
            if not re.search(r"\b" + re.escape(name) + r"\b", template):
                raise ValueError(f"template does not reference {name}")


def execute(args, *, environment=None, inputs=None, already_locked=False):
    """Run standalone, or under the orchestration caller's admission lock.

    inputs is an already validated card/template snapshot, preventing input files
    changing between round validation and execution. The caller owns that lock
    when already_locked=True; candidate evaluation and admission are unchanged.
    """
    if inputs is None:
        card = CARD.validate_json(args.strategy.read_text())
        template = args.template.read_text() if isinstance(card, Strategy) else ""
        validate_template(card, template, args.template.suffix)
    else:
        card, template = inputs
        validate_template(card, template, ".c")
    task, profile, compiler, flags, torch, current = (
        environment if environment is not None else accept.prepare_environment(args.hw_profile, args.cores))
    state_directory = args.state_dir.resolve()
    if not (state_directory / "state.json").is_file():
        raise accept.AdmissionError("initialize all four workloads with accept.py before scanning")
    with (nullcontext() if already_locked else accept.state_lock(state_directory)):
        state = json.loads((state_directory / "state.json").read_text())
        if state["context"] != current or set(state["workloads"]) != {v["label"] for v in task.VARIANTS}:
            raise accept.AdmissionError("state context or initialized workloads differ")
        parents = {label: row[card.parent] for label, row in state["workloads"].items()}
        for cid in parents.values():
            version = state["versions"][cid]
            source = (state_directory / version["source"]).resolve()
            if (not source.is_relative_to(state_directory) or version["sha256"] != cid
                    or accept.digest(source) != cid):
                raise accept.AdmissionError("parent source snapshot is corrupt")
        directory = args.run_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "candidates").mkdir()
        (directory / "candidates/template.c").write_text(template)
        strategy = card.model_dump()
        (directory / "strategy.json").write_text(json.dumps(strategy, ensure_ascii=False, indent=2) + "\n")
        run = {"record_type": "sweep", "schema_version": 1, "task": "GEMM_01",
               "strategy": strategy, "strategy_sha256": sha256(json.dumps(strategy, sort_keys=True)),
               "template_sha256": sha256(template), "parent_versions": parents,
               "target": current["target"], "profile_id": current["profile_id"],
               "hardware_profile": profile["profile"], "evaluation_context": current,
               "tolerance": task.TOLERANCE, "cores": args.cores, "threads": 1,
               "git_branch": harness.git_value("branch", "--show-current"),
               "git_commit": harness.git_value("rev-parse", "HEAD"),
               "sweep_sha256": accept.digest(__file__), "admission_sha256": accept.digest(accept.__file__),
               "state_directory": str(state_directory), "sweep_directory": str(directory)}
        with (directory / "results.jsonl").open("w") as stream:
            def record(row):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            record(run)
            configs, winners = [], {}
            updated = state
            if isinstance(card, Strategy):
                with tempfile.TemporaryDirectory(prefix="coreforge-sweep-") as temporary:
                    temporary = Path(temporary)
                    binary = harness.build_native_driver(temporary, profile, torch)
                    candidate = temporary / "candidate.c"
                    def measure(source, variant, index):
                        candidate.write_text(source)
                        try:
                            return accept.measure(task, variant, index, candidate, profile, compiler, flags,
                                                  args.cores, args.timeout, torch, binary,
                                                  collect_perf=False)
                        except TypeError as exc:
                            # Keep old deterministic test doubles source-compatible while the
                            # production boundary gains the optional diagnostic keyword.
                            if "collect_perf" not in str(exc):
                                raise
                            return accept.measure(task, variant, index, candidate, profile, compiler, flags,
                                                  args.cores, args.timeout, torch, binary)
                    configs, winners = scan(card, template, task, current["flags"], measure, record)
                    def evaluate(cid, variant, index):
                        return accept.measure(task, variant, index,
                                              state_directory / "candidates" / f"{cid}.c",
                                              profile, compiler, flags, args.cores, args.timeout, torch, binary)
                    updated = admit_winners(state, winners, template, run, state_directory, task, evaluate, temporary)
                if winners:
                    accept.save(state_directory, updated)
            outcomes = {}
            for event in updated["history"][len(state["history"]):]:
                outcomes.update({label: row["status"] for label, row in event["outcomes"].items()
                                 if row["status"] != "not_evaluated"})
            summary = {"record_type": "summary", "status": "declined" if isinstance(card, Decline) else
                    ("evaluated" if winners else "no_valid_configuration"),
                    "selected": {label: {k: v for k, v in item.items() if k != "result"}
                                 for label, item in winners.items()}, "admission": outcomes}
            record(summary)
        write_report(directory, run, configs, winners, outcomes)
        print(json.dumps({"run_dir": str(directory), "selected": list(winners), "admission": outcomes}))
        return {"run": run, "configurations": configs, "summary": summary}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strategy", type=Path, required=True)
    p.add_argument("--template", type=Path, default=harness.ROOT / "candidates/gemm_blocked.c")
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--hw-profile", type=Path, required=True)
    p.add_argument("--cores", required=True)
    p.add_argument("--timeout", type=float, default=harness.DEFAULT_TIMEOUT)
    args = p.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        execute(args)
        return 0
    except (ValueError, OSError, KeyError, TypeError, accept.AdmissionError, harness.StageError) as exc:
        print(f"sweep failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
