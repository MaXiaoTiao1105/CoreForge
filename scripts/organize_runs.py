#!/usr/bin/env python3
"""Group historical artifacts into task/run_NN; preserve sources and measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(root):
    moves=[]
    for task in sorted(root.iterdir()):
        if not task.is_dir():continue
        children=[p for p in task.iterdir() if p.is_dir() and not re.fullmatch(r'run_[0-9]+',p.name)]
        if not children:continue
        if any(task.glob('run_*')):raise ValueError(f'mixed old/new layout: {task}')
        if (task/'admission/state.json').exists():
            admission=json.loads((task/'admission/state.json').read_text())
            starts={row['start'] for row in admission['workloads'].values()}
            initial=[]
            for p in children:
                if p.name.startswith('start_') and (p/'results.jsonl').exists():
                    source=json.loads((p/'results.jsonl').read_text().splitlines()[0]).get('source',{})
                    if source.get('sha256') in starts:initial.append(p)
            loops=[]
            for p in children:
                if p.name.startswith('real_model_') and (p/'state.json').exists():
                    state=json.loads((p/'state.json').read_text())
                    if state.get('round')==state.get('budget') and state.get('pending') is None:loops.append(p)
            if len(initial)!=1 or len(loops)!=1:raise ValueError(f'ambiguous start/loop: {task}')
            for p in children:
                name='admission' if p.name=='admission' else 'start' if p==initial[0] else 'loop' if p==loops[0] else 'history/'+p.name
                moves.append((p,task/'run_01'/name))
        else:
            for i,p in enumerate(sorted(children),1):
                if not (p/'admission/state.json').exists():raise ValueError(f'unknown run folder: {p}')
                moves.append((p,task/f'run_{i:02d}'))
    # GEMM initial/ is renamed after the parent directory is moved.
    return moves


def organize(root,audit):
    moves=plan(root)
    if not moves:return {'moves':[],'sources_verified':0}
    for old,new in moves:
        if new.exists():raise ValueError(f'destination exists: {new}')
    source_hashes={str(p.relative_to(root)):digest(p) for p in root.rglob('*.c')}
    original_hashes={str(p.resolve()):digest(p) for p in root.rglob('state.json')}
    audit.mkdir(parents=True,exist_ok=False)
    mapping=[(str(old.resolve()),str(new.resolve())) for old,new in moves]
    for old,new in moves:
        new.parent.mkdir(parents=True,exist_ok=True);old.rename(new)
    for run in root.glob('*/run_*'):
        if (run/'initial').is_dir():
            if (run/'start').exists():raise ValueError('both initial and start exist')
            # Original prefix comes before its parent replacement.
            old_parent=next(old for old,new in mapping if new==str(run.resolve()))
            mapping.insert(0,(old_parent+'/initial',str((run/'start').resolve())))
            (run/'initial').rename(run/'start')
    mapping.sort(key=lambda pair:len(pair[0]),reverse=True)
    def rewrite(text):
        # Include relative paths; absolute substitutions are done first.
        for old,new in mapping:text=text.replace(old,new)
        for old,new in mapping:
            old_rel=old.split('/runs/',1)[-1];new_rel=new.split('/runs/',1)[-1]
            text=text.replace('runs/'+old_rel,'runs/'+new_rel)
        return text
    changed=[]
    for path in root.rglob('*'):
        if not path.is_file() or path.suffix not in ('.json','.jsonl','.md'):continue
        if path.name.endswith(('.request.json','.response.json')) or path.name=='calls.jsonl':continue
        text=path.read_text();updated=rewrite(text)
        if updated!=text:
            backup=audit/'original_metadata'/path.relative_to(root)
            backup.parent.mkdir(parents=True,exist_ok=True);backup.write_text(text)
            path.write_text(updated);changed.append(str(path.relative_to(root)))
    # Refresh only matching admission hashes. Stale historical mock states stay stale.
    for path in root.rglob('state.json'):
        state=json.loads(path.read_text())
        if 'admission_directory' not in state:continue
        admission=Path(state['admission_directory'])/'state.json'
        old=str(admission)
        for before,after in mapping:
            if old.startswith(after):old=before+old[len(after):];break
        if admission.exists() and state.get('admission_sha256')==original_hashes.get(old):
            state['admission_sha256']=digest(admission)
            if path.relative_to(root).as_posix() not in changed:
                backup=audit/'original_metadata'/path.relative_to(root);backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,backup)
            path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    # No candidate source is changed by relocation.
    for old,sha in source_hashes.items():
        target=Path(rewrite(str((root/old).resolve())))
        if not target.exists() or digest(target)!=sha:raise ValueError(f'changed source: {old}')
    result={'moves':mapping,'sources_verified':len(source_hashes),'metadata_updated':changed}
    (audit/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--audit-dir',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args()
    if a.apply:print(json.dumps(organize(a.root.resolve(),a.audit_dir.resolve())))
    else:print(json.dumps([(str(x),str(y)) for x,y in plan(a.root.resolve())],indent=2))
if __name__=='__main__':main()
