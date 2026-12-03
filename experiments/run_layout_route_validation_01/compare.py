"""Fresh two-pass comparison of completed old/new runs using the existing Harness."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from bench.harness import run_gemm as h

p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);a=p.parse_args()
output=a.new/'comparison';output.mkdir(exist_ok=False)
source={}
for side,run in [('old',a.old),('new',a.new)]:
 state=json.loads((run/'admission/state.json').read_text());row=next(iter(state['workloads'].values()))
 source[side]=(run/'admission'/state['versions'][row['best']]['source']).resolve()
result={'task':a.task,'old_run':str(a.old),'new_run':str(a.new),'source_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in source.items()},'comparisons':[]}
for index,order in enumerate((('old','new'),('new','old')),1):
 pair={}
 for side in order:
  directory=output/f'{side}_{index:02d}'
  code=h.main(['--task',str(ROOT/'tasks'/f'{a.task}.py'),'--candidate',str(source[side]),
   '--hw-profile',str(ROOT/'profiles/armv8_sve_codex/hw_profile.json'),'--cores','0','--timeout','8','--run-dir',str(directory)])
  if code:raise RuntimeError('comparison evaluation failed; artifacts preserved')
  records=[json.loads(line) for line in (directory/'results.jsonl').read_text().splitlines()]
  measured=next(row for row in records if row.get('record_type')=='variant')
  pair[side]={'candidate_ns':measured['timing']['candidate_median_ns'],'pytorch_ns':measured['timing']['pytorch_median_ns'],
              'max_abs_err':measured['max_abs_err'],'correct':measured['correct']}
 pair['order']=order;pair['old_over_new']=pair['old']['candidate_ns']/pair['new']['candidate_ns'];result['comparisons'].append(pair)
result['confirmed_faster']=all(pair['new']['candidate_ns']<pair['old']['candidate_ns'] for pair in result['comparisons'])
(output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
