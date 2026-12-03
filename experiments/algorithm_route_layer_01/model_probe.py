"""One bounded real P3 request; credentials arrive via stdin and are never saved."""
import json
import os
from pathlib import Path
import sys
import time
import httpx
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from bench.workflow import role_context as roles
from bench.workflow import algorithm_routes
from bench.harness import run_gemm as h

config=json.loads(sys.stdin.readline())
work=Path(__file__).resolve().parent/'artifacts'
headers={'Authorization':'Bearer '+config['api_key'],
         'x-openai-actor-authorization':config['actor']}
client=httpx.Client(verify=False,trust_env=False,timeout=7,proxy=config.get("proxy"))
if sys.argv[1]=='catalog':
    result=client.get(config['base_url']+'/models',headers=headers)
    result.raise_for_status()
    print(json.dumps([item['id'] for item in result.json()['data']]))
else:
    task_name=sys.argv[1]
    request=json.loads((work/task_name/'P3.request.json').read_text())
    from openai import OpenAI
    sdk=OpenAI(api_key=config['api_key'],base_url=config['base_url'],default_headers={
        'x-openai-actor-authorization':config['actor']},http_client=client,timeout=7,max_retries=0)
    provider=roles.OpenAIResponses(client=sdk,model=config['model'],reasoning_effort='low',timeout=7)
    start=time.monotonic()
    try:
        result=provider(request)
        response=json.loads(result.output) if isinstance(result.output,str) else result.output
        selected=algorithm_routes.validate(h.load_task(ROOT/'tasks'/f'{task_name}.py'),response)
        record={'status':'selected','selected':selected,'provider':result.metadata,'elapsed_seconds':time.monotonic()-start}
    except Exception as exc:
        # Never persist arbitrary upstream error strings or request headers.
        record={'status':'blocked','error_type':type(exc).__name__,'elapsed_seconds':time.monotonic()-start}
    (work/task_name/'real_selection.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(record,ensure_ascii=False))
