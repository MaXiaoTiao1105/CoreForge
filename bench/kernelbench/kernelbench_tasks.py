"""Frozen L1 registry and case preparation. Official files are never edited.

The uniform ABI describes actual tensors, model state and fixed module settings.
Only float32, int64 and bool occur in this frozen L1 release; keep their types.
"""
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import resource
import shutil
import time

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / "doc/kernelbench_l1_inventory.json"
SOURCE_ROOT = ROOT / "tasks/kernelbench"
ABI_PATH = "bench/harness/native/kernelbench_abi.h"
ABI = ROOT / ABI_PATH
DTYPES = {"float32": 0, "int64": 1, "bool": 2}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entry(problem):
    if type(problem) is not int or not 1 <= problem <= 100:
        raise ValueError("KernelBench L1 problem must be an integer in 1..100")
    row = json.loads(INVENTORY.read_text())["tasks"][problem - 1]
    source = SOURCE_ROOT / Path(row["source"]["path"]).name
    if digest(source) != row["source"]["sha256"]:
        raise ValueError(f"L1/{problem}: official source SHA mismatch")
    return row


def module(problem):
    row = entry(problem)
    path = SOURCE_ROOT / Path(row["source"]["path"]).name
    spec = importlib.util.spec_from_file_location(f"coreforge_kb_l1_{problem:03d}", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def contract(problem):
    row = entry(problem)
    return dict(task=f"KERNELBENCH_L1_{problem:03d}", problem=problem,
        upstream_commit=json.loads(INVENTORY.read_text())["upstream"]["commit"], source=row["source"],
        inventory_sha256=digest(INVENTORY), abi_sha256=digest(ABI), abi=ABI.read_text(),
        semantics=row["source_contract"], init_inputs=row["get_init_inputs_values"],
        model_constructor_bound_arguments=row["model_constructor_bound_arguments"],
        modules=row["nn_modules"], inputs=row["inputs"], scalar_inputs=row["scalar_inputs"],
        state=row["model_state"], output=row["output"], resources=row["resources"],
        tolerance=dict(rtol=1e-4,atol=1e-4), integer_comparison="exact", route_policy="open",
        input_policy="Official CPU get_inputs and Model initialization; training mode preserved; no dtype coercion",
        implementation_policy="Handwritten candidate only; ABI is preincluded by compiler; reference may use PyTorch CPU",
        native_reference="Unfused scripted official Model, validated against eager output AND post-forward state")


def scalar(name, value):
    if isinstance(value, bool):code=2
    elif isinstance(value, int):code=0
    elif isinstance(value, float):code=1
    elif isinstance(value, str):code=3
    else:raise ValueError(f"unsupported scalar {name}: {type(value).__name__}")
    if isinstance(value,float) and not math.isfinite(value):raise ValueError("nonfinite fixed scalar")
    if isinstance(value,str) and (not value or any(x.isspace() for x in value)):
        raise ValueError("unsupported whitespace in scalar text")
    return dict(name=name,type=code,i64=int(value) if code in (0,2) else 0,
                f64=float(value) if code==1 else 0.,text=value if code==3 else "-")


def flatten_config(name, value):
    if isinstance(value,(list,tuple)):
        return [item for i,v in enumerate(value) for item in flatten_config(f"{name}.{i}",v)]
    if value is None:return []
    return [scalar(name,value)]


def tensor_spec(name,tensor,flags,file):
    import torch
    dtype=str(tensor.dtype).removeprefix("torch.") if hasattr(str,"removeprefix") else str(tensor.dtype).split(".")[-1]
    if tensor.device.type!="cpu" or dtype not in DTYPES or not tensor.is_contiguous() or tensor.ndim>8:
        raise ValueError(f"unsupported original tensor contract: {name}")
    return dict(name=name,dtype=dtype,code=DTYPES[dtype],shape=list(tensor.shape),
                strides=list(tensor.stride()),nbytes=tensor.numel()*tensor.element_size(),flags=flags,file=file)


def dump_tensor(path,tensor):
    tensor.detach().numpy().tofile(path)


def native_text(case):
    lines=["CFKB1",f"{len(case['inputs'])} {len(case['state'])} {len(case['scalars'])} {len(case['arguments'])}"]
    for t in case['inputs']+case['state']+[case['output']]:
        lines.append(f"{t['name']} {t['code']} {len(t['shape'])} {t['flags']} {t['file']} "+" ".join(map(str,t['shape'])))
    for s in case['scalars']:
        lines.append(f"{s['name']} {s['type']} {s['i64']} {s['f64']:.17g} {s['text']}")
    for a in case['arguments']:lines.append(f"{a['kind']} {a['index']} {a['value']:.17g}")
    return "\n".join(lines)+"\n"


def write_native(path,case):
    Path(path).write_text(native_text(case))


def robustness_inputs(problem,model,values):
    """Extra correctness only; preserve shapes/dtypes, never use for performance."""
    import torch
    with torch.no_grad():
        for value in values:
            if not isinstance(value,torch.Tensor):continue
            flat=value.view(-1)
            if value.dtype==torch.float32:
                flat[::2].fill_(-1.);flat[1::2].fill_(.5)
            elif value.dtype==torch.bool:
                flat[::2].fill_(False);flat[1::2].fill_(True)
        if problem==13:
            for value in values:value.fill_(-.5) # Symmetry is a task precondition.
        elif problem in (14,15):
            for value in values:
                value.fill_(-.5)
                value.triu_() if problem==14 else value.tril_()
        elif problem in (23,24):
            values[0].zero_();values[0].select(getattr(model,'dim',1),0).fill_(20.)
        elif problem in (28,32):
            flat=values[0].view(-1);flat[::2].fill_(-4.);flat[1::2].fill_(4.)
        elif problem==37:
            values[0].zero_();values[0].view(-1)[0]=1.
        elif problem in (38,39):
            values[0].zero_();values[0].select(1,0).fill_(1.)
        elif 41<=problem<=46:
            values[0].fill_(-1.) # Distinguish max padding -inf and average-padding rules.
        elif problem in (94,96):
            values[0].zero_();values[1].fill_(2.)
        elif problem==95:
            values[0].zero_();values[0].select(1,0).fill_(10.);values[1].zero_()
        elif problem==97:
            q,k,v=values;q.zero_();k.zero_();v.zero_()
            q[...,0].fill_(4.);k[...,0,0].fill_(64.);v[...,0,:].fill_(1.)
        elif problem==98:
            values[0].fill_(1./values[0].shape[-1]);values[1].zero_();values[1][...,0].fill_(1.)
        elif problem==99:
            values[0].zero_();values[1].fill_(2.);values[2].zero_()
        elif problem==100:
            values[0].fill_(1.);values[1].fill_(1.)
        if problem in (33,35,40):
            for name,value in model.named_parameters():
                if name.endswith('weight'):value.fill_(1.25)
                elif name.endswith('bias'):value.fill_(-.25)


def prepare(problem,directory,seed,*,semantic_constants=None,variant="original"):
    import torch
    if variant not in ('original','robustness'):raise ValueError('unknown correctness variant')
    row=entry(problem); official=module(problem)
    if torch.get_default_dtype()!=torch.float32:raise ValueError("default float32 required")
    if semantic_constants is not None:
        # Tests only. These cases are marked and cannot enter formal evaluation.
        for key,value in semantic_constants.items():setattr(official,key,value)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    resource_floor=row['resources']['single_case_tensor_payload_bytes']
    if semantic_constants is None and shutil.disk_usage(directory).free < resource_floor*2:
        raise ValueError("insufficient temporary disk")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    with torch.random.fork_rng(devices=[]),torch.device('cpu'):
        torch.random.default_generator.manual_seed(seed)
        model=official.Model(*official.get_init_inputs())
        values=official.get_inputs()
    if variant=='robustness':robustness_inputs(problem,model,values)
    if not model.training:raise ValueError("unexpected altered original training mode")
    case=contract(problem)
    case.update(kind=variant if semantic_constants is None else 'semantic_smoke',validation_variant=variant,seed=seed,
        torch_version=torch.__version__,inputs=[],state=[],scalars=[],arguments=[],training=model.training,
        semantic_constants=semantic_constants)
    if len(values)!=len(inspect.signature(model.forward).parameters):raise ValueError('forward arity mismatch')
    params=list(inspect.signature(model.forward).parameters)
    for index,value in enumerate(values):
        if isinstance(value,torch.Tensor):
            tensor_index=len(case['inputs'])
            item=tensor_spec(params[index],value,0,f'input_{tensor_index}.bin')
            case['inputs'].append(item);dump_tensor(directory/item['file'],value)
            case['arguments'].append(dict(kind='t',index=tensor_index,value=0.))
        else:
            case['scalars'].append(scalar('arg.'+params[index],value))
            if not isinstance(value,float):raise ValueError('unsupported forward scalar type')
            case['arguments'].append(dict(kind='f',index=0,value=value))
    buffers=dict(model.named_buffers())
    for index,(name,value) in enumerate(model.state_dict().items()):
        item=tensor_spec(name,value,2 if name in buffers else 1,f'state_{index}.bin')
        case['state'].append(item);dump_tensor(directory/item['file'],value)
    for submodule in row['nn_modules']:
        owner=model.get_submodule(submodule['attribute'])
        for key in submodule['configuration']:
            if not hasattr(owner,key) and submodule['configuration'][key] is None:
                continue # Deprecated loss constructor aliases; reduction is recorded separately.
            actual=getattr(owner,key)
            if key=='bias':actual=actual is not None
            case['scalars'].extend(flatten_config('config.'+submodule['attribute']+'.'+key,actual))
    for key in row['model_constructor_bound_arguments']:
        if hasattr(model,key):case['scalars'].extend(flatten_config('config.model.'+key,getattr(model,key)))
    # Attributes such as dim/eps/alpha are needed by stateless, non-nn.Module forwards.
    for key,value in vars(model).items():
        if not key.startswith('_') and key!='training' and isinstance(value,(bool,int,float,str,tuple,list)):
            prefix='config.model.'+key
            if not any(s['name']==prefix or s['name'].startswith(prefix+'.') for s in case['scalars']):
                case['scalars'].extend(flatten_config(prefix,value))
    if semantic_constants is None:
        for actual,expected in zip(case['inputs'],row['inputs']):
            if actual['shape']!=expected['shape'] or actual['dtype']!=expected['dtype']:
                raise ValueError('official input shape/dtype differs from inventory')
        if len(case['inputs'])!=len(row['inputs']) or len(case['state'])!=len(row['model_state']):raise ValueError('official tensor counts differ')
        for actual,expected in zip(case['state'],row['model_state']):
            if (actual['name'],actual['shape'],actual['dtype'])!=(expected['name'],expected['shape'],expected['dtype']):
                raise ValueError('official model state differs from inventory')
    # Scripting preserves forward control/data flow; do not trace, freeze or eval.
    scripted=torch.jit.script(model)
    scripted.save(str(directory/'model.pt'))
    start=time.monotonic()
    with torch.no_grad():output=model(*values)
    case['eager_forward_seconds']=time.monotonic()-start
    if not isinstance(output,torch.Tensor):raise ValueError('this frozen L1 contract requires one Tensor output')
    case['output']=tensor_spec('output',output,3,'expected_output.bin')
    if semantic_constants is None and (case['output']['shape'],case['output']['dtype'])!=(row['output']['shape'],row['output']['dtype']):
        raise ValueError('official output shape/dtype differs from inventory')
    dump_tensor(directory/'expected_output.bin',output)
    post=model.state_dict()
    for index,t in enumerate(case['state']):dump_tensor(directory/f'expected_state_{index}.bin',post[t['name']])
    write_native(directory/'native.txt',case)
    case['model_sha256']=digest(directory/'model.pt');case['native_manifest_sha256']=digest(directory/'native.txt')
    case['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    case['complete']=True
    (directory/'case.json').write_text(json.dumps(case,indent=2)+'\n')
    return case


def load_case(directory,*,formal=False):
    directory=Path(directory);case=json.loads((directory/'case.json').read_text())
    current=contract(case['problem'])
    if not case.get('complete') or case['source']!=current['source'] or case['inventory_sha256']!=current['inventory_sha256'] or case['abi_sha256']!=current['abi_sha256']:
        raise ValueError('case source/ABI/inventory identity mismatch')
    if formal and case['kind']!='original':raise ValueError(f"only original cases can produce formal scores (got {case['kind']})")
    if case['kind'] in ('original','robustness'):
        for key in ('inputs','state'):
            if len(case[key])!=len(current[key]):raise ValueError('original tensor counts changed')
            for actual,expected in zip(case[key],current[key]):
                if (actual['shape'],actual['dtype'])!=(expected['shape'],expected['dtype']):
                    raise ValueError('original tensor shape/dtype changed')
        if (case['output']['shape'],case['output']['dtype'])!=(current['output']['shape'],current['output']['dtype']):
            raise ValueError('original output shape/dtype changed')
    if (directory/'native.txt').read_text()!=native_text(case):
        raise ValueError('JSON/native tensor and scalar contracts differ')
    if digest(directory/'model.pt')!=case['model_sha256'] or digest(directory/'native.txt')!=case['native_manifest_sha256']:
        raise ValueError('prepared model/native manifest changed')
    return case
