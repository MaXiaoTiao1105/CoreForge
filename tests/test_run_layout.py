import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
import organize_runs
from bench import run_task

class RunLayoutTests(unittest.TestCase):
    def test_new_runs_increment_without_touching_existing_runs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=run_task.reserve_run(root,'SOFTMAX_01');(old/'report.md').write_text('keep')
            new=run_task.reserve_run(root,'SOFTMAX_01')
            self.assertEqual(new.name,'run_02');self.assertEqual((old/'report.md').read_text(),'keep')

    def test_softmax_relocation_keeps_sources_transcripts_and_matching_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'runs';task=root/'SOFTMAX_01';admission=task/'admission';admission.mkdir(parents=True)
            code=b'void softmax_f32(){}';sha=hashlib.sha256(code).hexdigest()
            (admission/'candidates').mkdir();(admission/'candidates'/f'{sha}.c').write_bytes(code)
            data={'workloads':{'test':{'start':sha}},'history':[{'path':str(task/'start_02')}]}
            state=admission/'state.json';state.write_text(json.dumps(data));original=organize_runs.digest(state)
            for name,source in [('start_01','bad'),('start_02',sha)]:
                start=task/name;start.mkdir();(start/'results.jsonl').write_text(json.dumps({'source':{'sha256':source}})+'\n')
            loop=task/'real_model_01';loop.mkdir()
            saved={'round':3,'budget':3,'pending':None,'admission_directory':str(admission),'admission_sha256':original}
            (loop/'state.json').write_text(json.dumps(saved))
            transcript=json.dumps({'path':str(task/'start_02')});(loop/'Coder.response.json').write_text(transcript)
            mock=task/'mock_contract_01';mock.mkdir();(mock/'state.json').write_text(json.dumps({**saved,'round':1,'admission_sha256':'stale'}))
            result=organize_runs.organize(root,Path(d)/'audit')
            self.assertEqual(result['sources_verified'],1)
            run=task/'run_01';self.assertTrue((run/'start/results.jsonl').exists())
            self.assertEqual((run/'admission/candidates'/f'{sha}.c').read_bytes(),code)
            current=json.loads((run/'loop/state.json').read_text())
            self.assertEqual(current['admission_directory'],str(run/'admission'))
            self.assertEqual(current['admission_sha256'],organize_runs.digest(run/'admission/state.json'))
            stale=json.loads((run/'history/mock_contract_01/state.json').read_text())
            self.assertEqual(stale['admission_sha256'],'stale')
            self.assertEqual((run/'loop/Coder.response.json').read_text(),transcript)
            self.assertEqual(organize_runs.organize(root,Path(d)/'unused')['moves'],[])

    def test_gemm_initial_renamed_and_ambiguous_layout_rejected_before_moves(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'runs';old=root/'GEMM_02/validity_repair_01'
            (old/'admission').mkdir(parents=True);(old/'admission/state.json').write_text('{}')
            (old/'initial').mkdir();(old/'initial/source.c').write_text('source')
            organize_runs.organize(root,Path(d)/'audit')
            self.assertTrue((root/'GEMM_02/run_01/start/source.c').exists())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'runs';(root/'SOFTMAX_01/admission').mkdir(parents=True)
            (root/'SOFTMAX_01/admission/state.json').write_text('{"workloads":{}}')
            with self.assertRaises(ValueError):organize_runs.organize(root,Path(d)/'audit')
            self.assertTrue((root/'SOFTMAX_01/admission/state.json').exists())
            self.assertFalse((root/'SOFTMAX_01/run_01').exists())

    def test_full_entry_passes_one_task_and_explicit_budget_and_resumes_without_new_run(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'start.c';source.write_text('source')
            calls=[]
            def execute(args,provider):
                calls.append(args)
                args.run_dir.mkdir(exist_ok=True)
                state={'task':'GEMM_02','round':len(calls),'budget':2,'history':[{'workloads':{'square_256':{'outcome':'not_faster'}}}]}
                (args.run_dir/'state.json').write_text(json.dumps(state))
                return state
            argv=['--task',str(ROOT/'tasks/GEMM_02.py'),'--start-source',str(source),'--runs-root',str(root/'runs'),
                  '--round-budget','2','--hw-profile',str(root/'profile.json'),'--cores','0']
            provider=SimpleNamespace(model='fixture',reasoning_effort='high')
            with patch.object(run_task.role_context,'OpenAIResponses',return_value=provider), \
                 patch.object(run_task.accept.harness,'main',return_value=0) as start, \
                 patch.object(run_task.accept,'main',return_value=0) as admit, \
                 patch.object(run_task.round_loop,'execute',side_effect=execute), \
                 patch.object(run_task,'summarize'):
                base=run_task.main(argv)
                self.assertEqual(len(calls),2)
                self.assertTrue(all(a.round_budget==2 and a.task.name=='GEMM_02.py' for a in calls))
                self.assertTrue(all(a.state_dir==base/'admission' and a.run_dir==base/'loop' for a in calls))
                self.assertIn(str(base/'start'),start.call_args[0][0])
                run_task.main([*argv,'--resume',str(base)])
                self.assertEqual(len(calls),2)
                self.assertEqual(start.call_count,1);self.assertEqual(admit.call_count,1)
                self.assertEqual(len(list((root/'runs/GEMM_02').iterdir())),1)

    def test_resume_before_first_round_checks_saved_request_budget(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'run_01';(base/'admission').mkdir(parents=True)
            (base/'admission/state.json').write_text(json.dumps({'task':'GEMM_02'}))
            request=base/'loop/requests_round_01/attempt_01/Supervisor.request.json';request.parent.mkdir(parents=True)
            request.write_text(json.dumps({'input':{'round_budget':3}}))
            argv=['--task',str(ROOT/'tasks/GEMM_02.py'),'--start-source',str(Path(d)/'missing.c'),
                  '--round-budget','2','--hw-profile',str(Path(d)/'profile.json'),'--cores','0','--resume',str(base)]
            with patch.object(run_task.role_context,'OpenAIResponses',return_value=SimpleNamespace()):
                with self.assertRaisesRegex(ValueError,'resume task/budget mismatch'):
                    run_task.main(argv)
            self.assertTrue(request.exists())
