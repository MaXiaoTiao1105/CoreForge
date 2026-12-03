"""Continuous Architector/Supervisor workflow tests with evaluator and provider mocked."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.kernelbench import kernelbench_workflow as workflow
from bench.kernelbench import kernelbench_tasks as tasks


class ContinuousWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "run_01"
        (self.base / "start/candidate").mkdir(parents=True)
        (self.base / "start/candidate/candidate.cpp").write_text("start")
        (self.base / "start/construction.json").write_text(json.dumps({
            "algorithm": {"family": "arch_family", "route_id": "arch_route", "reason": "fixture", "applicability": "fixture"}}))
        self.env = (tasks.contract(82), {"profile": {}}, "g++", [], None,
                    {"target": "fixture", "profile_id": "fixture", "cpus": [0], "flags": []})
        self.calls = []

    def provider(self, request):
        self.calls.append(request["role"])
        if request["role"] == "Supervisor":
            return {"parent": "best", "action": "continue", "planner": "P2", "focus": "fixture focus",
                    "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                    "diagnosis": "fixture"}
        if request["role"] == "P2":
            return {"status": "decline", "task": "KERNELBENCH_L1_082", "planner": "P2",
                    "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                    "focus": "fixture", "changes": [], "reason": "fixture decline"}
        raise AssertionError("Coder should not be called after planner decline")

    def test_pmu_feedback_is_compact_and_source_bound(self):
        result = {
            "candidate": {"source_sha256": "candidate"},
            "perf": {
                "candidate": {"status": "ok", "batches": [{"cycles": 1}], "per_call": {"cycles": 1}},
                "reference": {"status": "ok", "batches": [{"cycles": 2}], "per_call": {"cycles": 2}},
            },
            "timing": {"candidate_median_ns": 90, "reference_median_ns": 100, "speedup": 100 / 90},
            "perf_comparison": {"status": "comparable", "events": {"cycles": {"change_percent": 1.0}}},
        }
        row = workflow._diagnostic_record(result, parent_source_sha256="parent")
        self.assertEqual(row["parent_source_sha256"], "parent")
        self.assertEqual(row["candidate_source_sha256"], "candidate")
        self.assertNotIn("batches", row["perf"]["candidate"])
        self.assertEqual(row["comparison"]["status"], "comparable")
        self.assertAlmostEqual(row["timing_comparison"]["candidate_over_reference"], 0.9)
        self.assertAlmostEqual(row["timing_comparison"]["speedup"], 100 / 90)
        self.assertIn("only evidence", row["timing_comparison"]["interpretation"])

    def test_prompts_separate_timing_from_pmu(self):
        state = {"start_construction": {}, "diagnostics": {"start": {}, "recent": []}, "route": {}}
        request = workflow.supervisor_request(workflow.tasks.contract(82), {"cpu": {}}, state)
        self.assertIn("PMU cycles are not wall-clock time", request["system"])
        self.assertIn("timing_comparison", request["input"]["diagnostic_feedback"]["usage"])

    def test_p3_remains_independent_from_opening_book(self):
        state = {"start_construction": {}, "diagnostics": {"start": {}, "recent": []},
                 "route": {"route_id": "old"}, "history": []}
        decision = workflow.SupervisorDecision(parent="best", action="switch", diagnosis="stalled")
        request = workflow.p3_request(workflow.tasks.contract(82), {"cpu": {}}, state, decision)
        self.assertNotIn("advisory_route_prior", request["input"])
        self.assertEqual(request["input"]["task"]["route_policy"], "open")

    def test_all_downstream_roles_exclude_nested_book_and_stale_start_source(self):
        route={"family":"gemm","route_id":"frozen","reason":"bound route","applicability":"fixture"}
        construction={"task":"KERNELBENCH_L1_082","algorithm":route,"source_sha256":"frozen-sha",
            "request":{"system":"OLD_ARCHITECTOR_PROMPT", "input":{
                "advisory_route_prior":{"routes":["BOOK_SENTINEL"]},
                "start_repair":{"failed_source":"STALE_START_SOURCE"}}},
            "start_attempts":[{"failure":{"reason":"STALE_START_SOURCE"}}],
            "response_metadata":{"raw":"OLD_ARCHITECTOR_PROMPT"},
            "opening_book":{"catalog_id":"BOOK_SENTINEL"}}
        state={"start_construction":construction,"diagnostics":{"start":{},"recent":[]},
            "route":route,"history":[],"best_source_text":"VALID_PARENT_SOURCE"}
        decision=workflow.SupervisorDecision(parent="best",action="continue",planner="P1",
            focus="fixture",diagnosis="fixture",route=route)
        plan=SimpleNamespace(model_dump=lambda:{"changes":["fixture"]})
        contract=tasks.contract(82)
        requests=[workflow.supervisor_request(contract,{},state),
            workflow.p3_request(contract,{},state,decision),
            workflow.dispatch_request(contract,{},state,decision,decision.route),
            workflow.planner_request(contract,{},state,decision),
            workflow.planner_request(contract,{},state,decision.model_copy(update={"planner":"P2"})),
            workflow.coder_request(contract,{},state,decision,plan),
            workflow.coder_repair_request(contract,{},state,decision,plan,
                "CURRENT_ROUND_FAILURE",{"stage":"compile"})]
        for request in requests:
            encoded=json.dumps(request)
            for sentinel in ('BOOK_SENTINEL','STALE_START_SOURCE','OLD_ARCHITECTOR_PROMPT'):
                self.assertNotIn(sentinel,encoded)
            self.assertEqual(request['input']['workflow_state']['start_construction']['source_sha256'],'frozen-sha')
        self.assertIn('VALID_PARENT_SOURCE',json.dumps(requests[-2]))
        self.assertIn('CURRENT_ROUND_FAILURE',json.dumps(requests[-1]))
        self.assertIn('BOOK_SENTINEL',json.dumps(state), 'audit state must remain unchanged')

    def test_coder_generation_and_repair_receive_actual_gate_contract(self):
        state = {"start_construction": {}, "diagnostics": {"start": {}, "recent": []},
                 "route": {}, "history": [], "best_source_text": "parent"}
        decision = workflow.SupervisorDecision(parent="best", action="switch", diagnosis="fixture")
        plan = SimpleNamespace(model_dump=lambda: {"changes": ["fixture"]})
        requests = [workflow.coder_request(tasks.contract(50), {}, state, decision, plan),
                    workflow.coder_repair_request(tasks.contract(50), {}, state, decision,
                                                 plan, "failed", {"stage": "compile"})]
        for request in requests:
            self.assertEqual(request["input"]["candidate_constraints"],
                             workflow.harness.candidate_policy.model_contract())
            self.assertNotIn("advisory_route_prior", request["input"])
        self.assertEqual(requests[1]["input"]["failed_source"], "failed")

    def test_planning_roles_receive_policy_without_source_gate_lists(self):
        route = {"family": "gemm", "route_id": "handwritten_new_route",
                 "reason": "fixture", "applicability": "fixture"}
        state = {"start_construction": {}, "route": route, "history": [],
                 "best_source_text": "parent"}
        decision = workflow.SupervisorDecision(parent="best", action="continue", planner="P1",
            focus="fixture", diagnosis="fixture", route=route)
        contract = tasks.contract(16)
        requests = [workflow.supervisor_request(contract, {}, state),
            workflow.p3_request(contract, {}, state, decision),
            workflow.dispatch_request(contract, {}, state, decision, decision.route),
            workflow.planner_request(contract, {}, state, decision),
            workflow.planner_request(contract, {}, state, decision.model_copy(update={"planner": "P2"}))]
        for request in requests:
            with self.subTest(role=request["role"]):
                policy = request["input"]["implementation_constraints"]
                self.assertEqual(policy, workflow.harness.candidate_policy.POLICY)
                self.assertIn("No BLAS/CBLAS", policy["forbidden"])
                self.assertIn("implementation_constraints", request["system"])
                self.assertNotIn("allowed_system_headers", request["input"])
                self.assertNotIn("advisory_route_prior", request["input"])
                self.assertEqual(request["input"]["task"]["route_policy"], "open")
        requests[0]["input"]["implementation_constraints"]["forbidden"] = "changed"
        self.assertIn("No BLAS/CBLAS", workflow.harness.candidate_policy.POLICY["forbidden"])

    def test_timing_score_direction_matches_kernelbench_speedup(self):
        candidate, reference, speedup = workflow._timing_values({
            "candidate_median_ns": 120, "reference_median_ns": 100})
        self.assertEqual((candidate, reference), (120, 100))
        self.assertAlmostEqual(speedup, 100 / 120)
        self.assertLess(speedup, 1.0)

    def test_provider_retry_persists_calls_and_reuses_validated_prefix(self):
        calls = []
        failed = [False]
        def provider(request):
            calls.append(request["role"])
            if request["role"] == "Planner" and not failed[0]:
                failed[0] = True
                raise RuntimeError("temporary provider failure")
            return {"status": "propose", "task": "KERNELBENCH_L1_082", "language": "cpp",
                    "source": "fixture", "reason": "fixture"}
        session = workflow.KernelBenchProviderSession(provider, self.root / "loop", 1)
        session.call("Supervisor", {"role": "Supervisor", "input": {}}, workflow.CoderOutput)
        session.call("Planner", {"role": "Planner", "input": {}}, workflow.CoderOutput)
        self.assertEqual(calls, ["Supervisor", "Planner", "Planner"])
        retry_dir = self.root / "loop/requests_round_01/attempt_02"
        self.assertTrue((retry_dir / "prefix_reuse.json").is_file())
        self.assertIn('"reused": true', (retry_dir / "calls.jsonl").read_text())
        self.assertEqual(session.summary()["prefix_reused"], 1)

    def test_role_requests_carry_structured_diagnostics(self):
        state = {"start_construction": {}, "diagnostics": {"start": {"perf": {"status": "ok"}}, "recent": []}, "route": {}}
        request = workflow.supervisor_request(workflow.tasks.contract(82), {"cpu": {}}, state)
        self.assertIn("diagnostic_feedback", request["input"])
        self.assertIn("optimization_history", request["input"])
        self.assertIn("cache", request["system"])

    def reserve(self, root, name):
        path = Path(root) / name / "run_01"; path.mkdir(parents=True); return path

    def test_architector_start_and_supervisor_round_share_one_run(self):
        args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=2048, cores="0", round_budget=1,
                               hw_profile=Path("profile.json"), timeout=2, driver=Path("driver"),
                               samples=3, target_seconds=.01, slowdown_allowance=50.,
                               execution_floor_seconds=.25, process_overhead_seconds=2., candidate=None,
                               runs_root=self.root / "runs")
        with patch.object(workflow.architector, "environment", return_value=self.env), \
             patch.object(workflow.architector, "_hardware", return_value={"role": "Architector"}), \
             patch.object(workflow.architector, "construct", return_value=self.base):
            result = workflow.run(82, args, self.provider, self.reserve)
        state = json.loads((result / "loop/state.json").read_text())
        self.assertEqual(state["round"], 1)
        self.assertEqual(state["history"][0]["outcome"], "declined")
        self.assertEqual(self.calls, ["Supervisor", "P2"])
        self.assertEqual(state["start_construction"]["algorithm"]["route_id"], "arch_route")

    def test_continue_inherits_bound_route_and_invalid_decisions_retry_in_same_round(self):
        import shutil
        good={"parent":"best","action":"continue","planner":"P2","focus":"fixture",
              "route":None,"diagnosis":"fixture"}
        cases=[None, {**good,"planner":None}, {**good,"focus":None},
               {**good,"action":"switch"},
               {**good,"route":{"family":"arch_family","route_id":"different",
                    "reason":"fixture","applicability":"fixture"}}]
        for index,bad in enumerate(cases):
            with self.subTest(index=index):
                base=self.root/f'supervisor_{index}';shutil.copytree(self.base,base)
                calls=[]
                def provider(request):
                    calls.append(request['role'])
                    if request['role']=='Supervisor':
                        return bad if bad is not None and len(calls)==1 else good
                    self.assertEqual(request['input']['decision']['route']['route_id'],'arch_route')
                    return {"status":"decline","task":"KERNELBENCH_L1_082","planner":"P2",
                        "route":{"family":"arch_family","route_id":"arch_route",
                            "reason":"fixture","applicability":"fixture"},
                        "focus":"fixture","changes":[],"reason":"fixture"}
                args=SimpleNamespace(evaluation_seconds=30,memory_limit_mib=2048,cores='0',
                    round_budget=1,hw_profile=Path('profile.json'),timeout=2,runs_root=base/'runs')
                with patch.object(workflow.architector,'environment',return_value=self.env), \
                     patch.object(workflow.architector,'_hardware',return_value={}), \
                     patch.object(workflow.architector,'construct',return_value=base):
                    result=workflow.run(82,args,provider,self.reserve)
                state=json.loads((result/'loop/state.json').read_text())
                self.assertEqual(state['round'],1)
                self.assertEqual(state['route']['route_id'],'arch_route')
                self.assertEqual(calls,['Supervisor']*(2 if bad is not None else 1)+['P2'])
                if bad is not None:
                    journal=base/'loop/requests_round_01/attempt_01'
                    self.assertTrue((journal/'Supervisor.response.json').exists())
                    self.assertIn('rejected',(journal/'calls.jsonl').read_text())

    def test_resume_preserves_completed_rounds_budget_and_failed_call_journal(self):
        (self.base / 'start/results.json').write_text(json.dumps({
            'status':'passed','profile_id':'fixture','cpus':[0],
            'timing':{'candidate_median_ns':120,'reference_median_ns':100}}))
        args=SimpleNamespace(evaluation_seconds=30,memory_limit_mib=2048,cores='0',
            round_budget=2,hw_profile=Path('profile.json'),timeout=2,runs_root=self.root/'runs')
        def interrupted(request):
            if request['input']['workflow_state']['round']==1:
                raise ConnectionError('provider unavailable before next evaluation')
            return self.provider(request)
        with patch.object(workflow.architector,'environment',return_value=self.env), \
             patch.object(workflow.architector,'_hardware',return_value={}), \
             patch.object(workflow.architector,'construct',return_value=self.base) as construct:
            with self.assertRaises(workflow.role_context.ProviderCallError):
                workflow.run(82,args,interrupted,self.reserve)
            checkpoint=self.base/'loop/state.json'
            before=json.loads(checkpoint.read_text())
            self.assertEqual(before['round'],1)
            failed={p:p.read_bytes() for p in (self.base/'loop/requests_round_02').rglob('*') if p.is_file()}
            self.assertEqual(len(list((self.base/'loop/requests_round_02').glob('attempt_*'))),3)
            self.calls.clear()
            workflow.resume(82,args,self.provider,self.reserve,self.base)
            after=json.loads(checkpoint.read_text())
            self.assertEqual(after['round'],2)
            self.assertEqual(after['budget'],2)
            self.assertEqual(after['history'][0],before['history'][0])
            self.assertEqual(after['performance_history'][0],before['performance_history'][0])
            self.assertEqual(self.calls,['Supervisor','P2'])
            self.assertTrue(after['must_switch_route'])
            self.assertEqual(construct.call_count,1)
            self.assertTrue((self.base/'loop/resume_01/requests_round_02/attempt_01/Supervisor.response.json').exists())
            self.assertEqual({p:p.read_bytes() for p in failed},failed)
            self.calls.clear()
            workflow.resume(82,args,self.provider,self.reserve,self.base)
            self.assertEqual(self.calls,[],'completed run must not spend another round')

    def test_resume_rejects_changed_context_sources_and_unreconciled_evaluation(self):
        (self.base/'start/results.json').write_text(json.dumps({
            'status':'passed','profile_id':'fixture','cpus':[0]}))
        args=SimpleNamespace(evaluation_seconds=30,memory_limit_mib=2048,cores='0',
            round_budget=1,hw_profile=Path('profile.json'),timeout=2,runs_root=self.root/'runs')
        with patch.object(workflow.architector,'environment',return_value=self.env), \
             patch.object(workflow.architector,'_hardware',return_value={}), \
             patch.object(workflow.architector,'construct',return_value=self.base):
            workflow.run(82,args,self.provider,self.reserve)
            checkpoint=self.base/'loop/state.json';original=checkpoint.read_text()
            state=json.loads(original);state['budget']=2
            checkpoint.write_text(json.dumps(state));args.round_budget=2
            cases=[('budget',lambda: setattr(args,'round_budget',3)),
                   ('hardware',lambda: (self.base/'start/results.json').write_text(json.dumps({
                       'status':'passed','profile_id':'other','cpus':[80]}))),
                   ('source',lambda: (self.base/'start/candidate/candidate.cpp').write_text('changed')),
                   ('best',lambda: checkpoint.write_text(json.dumps({**state,'best_source_text':'changed'}))),
                   ('task',lambda: checkpoint.write_text(json.dumps({**state,'problem':1}))),
                   ('timing',lambda: (self.base/'start/results.json').write_text(json.dumps({
                       'status':'passed','profile_id':'fixture','cpus':[0],'budget':{'samples':9}}))),
                   ('evaluation',lambda: ((self.base/'loop/round_02').mkdir(),
                       (self.base/'loop/round_02/remote_evaluation.json').write_text('{}')))]
            for name,change in cases:
                with self.subTest(name=name):
                    args.round_budget=2
                    checkpoint.write_text(json.dumps(state))
                    (self.base/'start/results.json').write_text(json.dumps({
                        'status':'passed','profile_id':'fixture','cpus':[0]}))
                    (self.base/'start/candidate/candidate.cpp').write_text('start')
                    change();self.calls.clear()
                    with self.assertRaises(ValueError):
                        workflow.resume(82,args,self.provider,self.reserve,self.base)
                    self.assertEqual(self.calls,[])
            self.assertFalse((self.base/'loop/resume_01').exists())

    def test_coder_candidate_returns_to_same_workflow_state(self):
        args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=2048, cores="0", round_budget=1,
                               hw_profile=Path("profile.json"), timeout=2, driver=Path("driver"),
                               samples=3, target_seconds=.01, slowdown_allowance=50.,
                               execution_floor_seconds=.25, process_overhead_seconds=2., candidate=None,
                               runs_root=self.root / "runs")
        responses = []
        def provider(request):
            responses.append(request["role"])
            if request["role"] == "Supervisor":
                return {"parent": "best", "action": "continue", "planner": "P2", "focus": "fixture",
                        "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                        "diagnosis": "fixture"}
            if request["role"] == "P2":
                return {"status": "propose", "task": "KERNELBENCH_L1_082", "planner": "P2",
                        "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                        "focus": "fixture", "changes": ["fixture"], "reason": "fixture"}
            return {"status": "propose", "task": "KERNELBENCH_L1_082", "language": "cpp", "source": "candidate",
                    "reason": "fixture"}
        child = self.root / "runs/KERNELBENCH_L1_082/run_01"; (child / "results.json").parent.mkdir(parents=True)
        (child / "results.json").write_text(json.dumps({"status": "passed", "candidate": {"source_sha256": "x"},
                                                          "timing": {"candidate_median_ns": 10}}))
        with patch.object(workflow.architector, "environment", return_value=self.env), \
             patch.object(workflow.architector, "_hardware", return_value={"role": "Architector"}), \
             patch.object(workflow.architector, "construct", return_value=self.base), \
             patch.object(workflow.kernelbench_cpu, "execute", return_value=child) as evaluate:
            result = workflow.run(82, args, provider, self.reserve)
        state = json.loads((result / "loop/state.json").read_text())
        self.assertEqual(responses, ["Supervisor", "P2", "Coder"])
        self.assertEqual(state["history"][0]["outcome"], "confirmed_candidate")
        self.assertEqual(state["best_candidate_ns"], 10)
        self.assertIsInstance(evaluate.call_args.args[1], dict)

    def test_switch_uses_independent_p3_then_post_route_supervisor(self):
        args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=2048, cores="0", round_budget=1,
                               hw_profile=Path("profile.json"), timeout=2, driver=Path("driver"),
                               samples=3, target_seconds=.01, slowdown_allowance=50.,
                               execution_floor_seconds=.25, process_overhead_seconds=2., candidate=None,
                               runs_root=self.root / "runs")
        calls=[]
        def provider(request):
            calls.append(request["role"])
            if request["role"] == "Supervisor" and "bound_route" not in request["input"]:
                return {"parent":"best","action":"switch","planner":None,"focus":None,"route":None,"diagnosis":"switch"}
            if request["role"] == "P3":
                return {"family":"new_family","route_id":"new_route","reason":"new route","applicability":"fixture"}
            if request["role"] == "Supervisor":
                return {"planner":"P1","focus":"compute","diagnosis":"dispatch"}
            return {"status":"decline","task":"KERNELBENCH_L1_082","planner":"P1",
                    "route":{"family":"new_family","route_id":"new_route","reason":"new route","applicability":"fixture"},
                    "focus":"compute","changes":[],"reason":"decline"}
        with patch.object(workflow.architector, "environment", return_value=self.env), \
             patch.object(workflow.architector, "_hardware", return_value={"role":"Architector"}), \
             patch.object(workflow.architector, "construct", return_value=self.base):
            result=workflow.run(82,args,provider,self.reserve)
        state=json.loads((result/"loop/state.json").read_text())
        self.assertEqual(calls,["Supervisor","P3","Supervisor","P1"])
        self.assertEqual(state["history"][0]["supervisor"]["route"]["route_id"],"new_route")

    def test_failed_candidate_gets_one_bounded_repair(self):
        args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=2048, cores="0",
                               round_budget=1, hw_profile=Path("profile.json"), timeout=2,
                               driver=Path("driver"), samples=3, target_seconds=.01,
                               slowdown_allowance=50., execution_floor_seconds=.25,
                               process_overhead_seconds=2., candidate=None,
                               runs_root=self.root / "runs")
        requests = []
        class Evaluator:
            def __init__(self): self.attempts = []
            def evaluate(self, problem, args, base, source, language, round_number, attempt=0):
                self.attempts.append(attempt)
                if attempt == 0:
                    return {"status": "failed", "failure": {"stage": "process_failed", "reason": "wrong output"}}
                return {"status": "passed", "candidate": {"source_sha256": "fixed"},
                        "timing": {"candidate_median_ns": 10}, "perf_comparison": {"status": "unknown"}}
        evaluator = Evaluator(); args.remote_evaluator = evaluator
        def provider(request):
            requests.append(request)
            role = request["role"]
            if role == "Supervisor":
                return {"parent": "best", "action": "continue", "planner": "P2", "focus": "fixture",
                        "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                        "diagnosis": "fixture"}
            if role == "P2":
                return {"status": "propose", "task": "KERNELBENCH_L1_082", "planner": "P2",
                        "route": {"family": "arch_family", "route_id": "arch_route", "reason": "continue", "applicability": "fixture"},
                        "focus": "fixture", "changes": ["fixture"], "reason": "fixture"}
            if role == "Coder":
                if "failed_source" in request["input"]:
                    self.assertEqual(request["input"]["failure"]["stage"], "process_failed")
                    return {"status": "propose", "task": "KERNELBENCH_L1_082", "language": "cpp",
                            "source": "fixed", "reason": "repair"}
                return {"status": "propose", "task": "KERNELBENCH_L1_082", "language": "cpp",
                        "source": "bad", "reason": "initial"}
            raise AssertionError(role)
        with patch.object(workflow.architector, "environment", return_value=self.env), \
             patch.object(workflow.architector, "_hardware", return_value={"role": "Architector"}), \
             patch.object(workflow.architector, "construct", return_value=self.base):
            result = workflow.run(82, args, provider, self.reserve)
        state = json.loads((result / "loop/state.json").read_text())
        self.assertEqual(evaluator.attempts, [0, 1])
        self.assertEqual([r["role"] for r in requests], ["Supervisor", "P2", "Coder", "Coder"])
        self.assertEqual(state["history"][0]["outcome"], "confirmed_candidate")
        self.assertIsNotNone(state["history"][0]["calls"]["CoderRepair"])

    def test_repair_scope_covers_candidate_failures_but_not_harness_failures(self):
        for stage in ("compile", "abi", "correctness", "process_failed", "timeout"):
            self.assertTrue(workflow._repairable_failure({"stage": stage, "reason": "fixture"}))
        for stage in ("remote_harness", "reference_failure", "driver_failure", "evaluation_budget", "resource_blocked"):
            self.assertFalse(workflow._repairable_failure({"stage": stage, "reason": "fixture"}))

    def test_two_rounds_without_improvement_force_route_switch(self):
        args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=2048, cores="0",
                               round_budget=3, hw_profile=Path("profile.json"), timeout=2,
                               driver=Path("driver"), samples=3, target_seconds=.01,
                               slowdown_allowance=50., execution_floor_seconds=.25,
                               process_overhead_seconds=2., candidate=None,
                               runs_root=self.root / "runs")
        (self.base / "start/results.json").write_text(json.dumps({"status": "passed",
            "timing": {"candidate_median_ns": 10}}))
        class Evaluator:
            def __init__(self): self.n = 0
            def evaluate(self, *args, **kwargs):
                self.n += 1
                return {"status": "passed", "candidate": {"source_sha256": f"s{self.n}"},
                        "timing": {"candidate_median_ns": 20 + self.n},
                        "perf_comparison": {"status": "unknown"}}
        evaluator = Evaluator(); args.remote_evaluator = evaluator; calls = []
        def provider(request):
            calls.append(request)
            role = request["role"]
            if role == "Supervisor" and "bound_route" not in request["input"]:
                if request["input"]["route_control"]["must_switch_route"]:
                    return {"parent": "best", "action": "switch", "planner": None, "focus": None,
                            "route": None, "diagnosis": "forced switch"}
                return {"parent": "best", "action": "continue", "planner": "P2", "focus": "fixture",
                        "route": {"family": "arch_family", "route_id": request["input"]["route_control"]["route_id"],
                                  "reason": "continue", "applicability": "fixture"}, "diagnosis": "fixture"}
            if role == "P3":
                return {"family": "new_family", "route_id": "new_route", "reason": "switch", "applicability": "fixture"}
            if role == "Supervisor":
                return {"planner": "P2", "focus": "fixture", "diagnosis": "dispatch"}
            if role == "P2":
                route = request["input"]["decision"]["route"]
                return {"status": "propose", "task": "KERNELBENCH_L1_082", "planner": "P2",
                        "route": route, "focus": "fixture", "changes": ["fixture"], "reason": "fixture"}
            return {"status": "propose", "task": "KERNELBENCH_L1_082", "language": "cpp",
                    "source": "candidate", "reason": "fixture"}
        with patch.object(workflow.architector, "environment", return_value=self.env), \
             patch.object(workflow.architector, "_hardware", return_value={"role": "Architector"}), \
             patch.object(workflow.architector, "construct", return_value=self.base):
            result = workflow.run(82, args, provider, self.reserve)
        state = json.loads((result / "loop/state.json").read_text())
        self.assertEqual(state["round"], 3)
        self.assertEqual(state["history"][1]["route_control"]["no_improvement_streak"], 2)
        self.assertTrue(state["history"][1]["route_control"]["must_switch_route"])
        self.assertEqual(state["history"][2]["supervisor"]["route"]["route_id"], "new_route")
        self.assertEqual(sum(r["role"] == "P3" for r in calls), 1)


if __name__ == "__main__": unittest.main()
