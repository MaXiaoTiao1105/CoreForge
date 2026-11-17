#!/usr/bin/env python3
"""Reviewed real ARM role-boundary acceptance (R1/R2/R5-R9).

Only model responses are mocked; compilation, correctness, timing, admission and
route accounting use the real existing CLI and isolated acceptance directories.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cores', default='0')
    parser.add_argument('--hw-profile', default='profiles/armv8_sve_codex/hw_profile.json')
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    admission = directory / 'admission'
    loop = directory / 'loop'
    common = ['--hw-profile', args.hw_profile, '--cores', args.cores]
    def command(script, extra, expected=0):
        result = subprocess.run([sys.executable, str(ROOT / script), *common, *map(str, extra)],
            cwd=ROOT, capture_output=True, text=True, timeout=900)
        with (directory / 'commands.log').open('a') as log:
            log.write(f'{script} {extra}\n{result.stdout}\n{result.stderr}\n')
        assert result.returncode == expected, f'{script}: {result.returncode}: {result.stderr}'
    def read():
        return json.loads((loop / 'state.json').read_text())
    def invoke(name, responses, expected=0, target=loop, budget=8):
        path = directory / f'{name}.json'
        path.write_text(json.dumps(responses, ensure_ascii=False, indent=2) + '\n')
        command('bench/round_loop.py', ['--mock-responses', path, '--round-budget', budget,
            '--state-dir', admission, '--run-dir', target], expected)
    fixture = json.loads((ROOT / 'tasks/GEMM_01_mock.json').read_text())
    fixture['Coder'].pop('source_file')
    fixture['Coder']['source'] = (ROOT / 'candidates/gemm_blocked.c').read_text()
    fixture['P2']['parameter_grid'] = {'CF_BLOCK_N': [32, 128]}
    def response(remaining, route='blocked_ikj', action='continue', parent='best', decline=False, source=None):
        data = deepcopy(fixture)
        data['Supervisor'].update(data['Supervisor.after_route'])
        data['Supervisor'].update(route_id=route, action=action, parent=parent)
        data['Supervisor']['evidence'] = [{'fact': 'remaining_rounds', 'value': remaining}]
        data['P2']['parent'] = parent
        data['P3']['route_id'] = route
        data['P3']['family'] = 'packed_gemm' if route == 'packed_gemm' else 'classical_gemm'
        if decline:
            data['P2'] = {k: data['P2'][k] for k in ('schema_version', 'task', 'planner', 'parent')}
            data['P2'].update(status='decline', reason='固定退卡样例，验证角色短路和状态保护')
            data.pop('Coder')
        elif source is not None:
            data['P2']['parameter_grid'] = {}
            data['Coder']['source'] = source
        data['Supervisor.after_route'] = {k: data['Supervisor'][k] for k in ('planner', 'focus', 'diagnosis', 'evidence')}
        if action == 'switch' or remaining in (8, 1):
            data['Supervisor'].update(route_id=None, planner=None, focus=None)
        return data
    command('bench/run_gemm.py', ['--candidate', ROOT / 'candidates/gemm_naive.c', '--run-dir', directory / 'start'])
    command('bench/accept.py', ['--results', directory / 'start/results.jsonl', '--state-dir', admission])
    invoke('normal', response(8, parent='start'))
    state = read()
    assert state['round'] == 1 and state['pending'] is None
    event = state['history'][0]
    trace = loop / event['role_requests']
    assert sorted(p.name for p in trace.glob('*.request.json')) == [
        'Coder.request.json', 'P2.request.json', 'P3.request.json', 'Supervisor.after_route.request.json', 'Supervisor.request.json']
    requests = {role: json.loads((trace / f'{role}.request.json').read_text())
                for role in ('Supervisor', 'P3', 'P2', 'Coder')}
    for role, request in requests.items():
        assert ('sources' in request['input']) == (role == 'Coder')
        assert request['input']['hardware']['profile_id'] == state['context']['profile_id']
        assert request['budget']['provider_input_tokens'] is None
        assert 'fallback' in request['budget']['method']
    for label, cid in requests['Coder']['input']['parent_versions'].items():
        assert cid == state['workloads'][label]['versions']['start']
        assert cid == event['parent_versions'][label]
    saved_admission = json.loads((admission / 'state.json').read_text())
    for e in saved_admission['history'][1:]:
        for outcome in e['outcomes'].values():
            if outcome['status'] == 'confirmed_improvement':
                assert len(outcome['comparisons']) == 2
    print('PASS real scan/admission with isolated Supervisor/P2/Coder requests and per-workload parents', flush=True)
    invoke('decline', response(7, decline=True))
    state = read()
    trace = loop / state['history'][-1]['role_requests']
    assert not (trace / 'Coder.request.json').exists()
    next_request = json.loads((trace / 'Supervisor.request.json').read_text())
    for label, row in next_request['input']['workloads'].items():
        assert row['versions']['best'] == saved_admission['workloads'][label]['best']
    protected_best = {k: w['versions']['best'] for k, w in state['workloads'].items()}
    # Switch before fault fixtures regardless of noisy performance in round 1.
    invoke('compile_failure', response(6, 'direct', 'switch', source='#error acceptance failure\n'))
    wrong = 'void gemm_f32(const float*A,const float*B,float*C,int M,int N,int K){for(int i=0;i<M*N;i++)C[i]=0;}\n'
    invoke('numeric_failure', response(5, 'direct', source=wrong))
    state = read()
    assert state['round'] == 4 and all(w['must_switch_route'] for w in state['workloads'].values())
    assert all(w['outcome'] == 'invalid_candidate' for e in state['history'][2:] for w in e['workloads'].values())
    assert all(state['workloads'][k]['versions']['best'] == cid for k, cid in protected_best.items())
    snapshot = (loop / 'state.json').read_bytes(), (admission / 'state.json').read_bytes()
    invoke('illegal_continue', response(4, 'direct', decline=True), expected=1)
    illegal_trace = loop / 'requests_round_05/attempt_01'
    assert (illegal_trace / 'Supervisor.response.json').exists()
    assert not (illegal_trace / 'P2.request.json').exists()
    assert snapshot == ((loop / 'state.json').read_bytes(), (admission / 'state.json').read_bytes())
    invalid = response(4, 'packed_gemm', 'switch', decline=True)
    invalid['Supervisor']['evidence'] = [{'fact': 'fabricated_speedup', 'value': 100}]
    invoke('invalid_evidence', invalid, expected=1)
    assert snapshot == ((loop / 'state.json').read_bytes(), (admission / 'state.json').read_bytes())
    invoke('legal_switch', response(4, 'packed_gemm', 'switch', decline=True))
    blocked = response(3, 'packed_gemm')
    blocked['Coder'] = {'status': 'blocked', 'reason': '固定受阻样例，目标能力未知'}
    invoke('coder_blocked', blocked)
    assert read()['round'] == 6
    assert (admission / 'state.json').read_bytes() == snapshot[1]
    print('PASS decline/blocked, real compile/numeric failures, protected best and forced-switch/output rejection', flush=True)
    single = directory / 'budget_1'
    invoke('one_budget', response(1, decline=True), target=single, budget=1)
    before = list(single.glob('requests_round_*'))
    invoke('exhausted', response(1, decline=True), target=single, budget=1, expected=1)
    assert list(single.glob('requests_round_*')) == before
    assert not list(directory.rglob('*.so')) and not list(directory.rglob('gemm_driver'))
    print(f'PASS explicit budget stop before calls and cleanup; report: {loop / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
