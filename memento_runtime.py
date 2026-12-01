"""Local setup and input validation shared by the five standalone backends."""
from __future__ import annotations
import json
import os
import re
import subprocess
from pathlib import Path

def read_manifest(path, *, video=False):
    path=Path(path).resolve()
    if path.suffix.lower()=='.jsonl':
        data=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,list) or not data:raise ValueError("Expected a nonempty JSON array or JSONL")
    keys=set();rows=[]
    field='image' if video else 'prompt'
    for i,item in enumerate(data):
        row=dict(item) if isinstance(item,dict) else {field:item}
        row.setdefault('sample_id',f'{"video" if video else "text"}-{i:06d}')
        row.setdefault('seed',233+i)
        sid=row['sample_id']
        if not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',sid) or sid in keys:
            raise ValueError(f'Invalid or duplicate sample_id: {sid!r}')
        keys.add(sid)
        if type(row['seed']) is not int or not 0<=row['seed']<2**63:raise ValueError('Invalid noise seed')
        if not isinstance(row.get(field),str) or not row[field].strip():raise ValueError(f'Missing {field}: {sid}')
        if video:
            image=Path(row[field]).expanduser()
            row[field]=str((path.parent/image).resolve() if not image.is_absolute() else image.resolve())
            if not Path(row[field]).is_file():raise FileNotFoundError(row[field])
        rows.append({k:row[k] for k in ('sample_id','seed',field)})
    return rows

def choose_rows(path,count,offset=0,*,video=False):
    if count<1 or offset<0:raise ValueError("count must be positive and offset nonnegative")
    rows=read_manifest(path,video=video)[offset:offset+count]
    if len(rows)!=count:raise ValueError(f'Requested {count} samples; only {len(rows)} available at offset {offset}')
    return rows

def otil_full_refresh(step,steps,prefix,interval,final=False):
    return step < prefix or (interval > 0 and step % interval == 0) or (final and step == steps-1)

def save_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def _smi(*args):
    p=subprocess.run(['nvidia-smi',*args],capture_output=True,text=True,timeout=10,check=True)
    if 'N/A' in p.stdout or 'Not Supported' in p.stdout:raise RuntimeError('Unknown GPU telemetry; refusing to run')
    return p.stdout.strip()

def bind_rank_gpu():
    """Select exactly one pre-assigned device before importing torch.

    Works with torchrun ranks, both one GPU/host and multi-GPU hosts. Prefer UUIDs
    in CUDA_VISIBLE_DEVICES, or use the physical indices returned by nvidia-smi.
    """
    local=int(os.environ.get('LOCAL_RANK','0'))
    inventory=_smi('--query-gpu=index,uuid','--format=csv,noheader')
    mapping={a.strip():b.strip() for a,b in (line.split(',') for line in inventory.splitlines())}
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    devices=list(mapping) if visible is None else visible.split(',')
    if local>=len(devices) or not devices[local].strip():raise RuntimeError('Insufficient assigned GPUs for LOCAL_RANK')
    selected=devices[local].strip();uuid=mapping.get(selected,selected)
    if uuid not in mapping.values():raise RuntimeError('Only full NVIDIA GPU index/UUID assignments supported')
    os.environ['MEMENTO_GPU_UUID']=uuid
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    os.environ['LOCAL_RANK']='0'
    os.environ.setdefault('TORCH_NCCL_ASYNC_ERROR_HANDLING','1')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    # Match Ethernet/PCIe experiments by default; users can override before launch.
    os.environ.setdefault('NCCL_IB_DISABLE','1')
    return uuid

def probe_gpu(allow_own=False):
    uuid=os.environ.get('MEMENTO_GPU_UUID')
    if not uuid:raise RuntimeError('Use run.py to bind a GPU assignment')
    g=_smi('--id='+uuid,'--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits')
    name,mem,util=[v.strip() for v in g.split(',')]
    apps=_smi('--id='+uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits')
    pids={int(x.strip()) for x in apps.splitlines() if x.strip()}
    allowed={os.getpid()} if allow_own else set()
    if pids-allowed:raise RuntimeError(f'GPU {uuid} has foreign processes; refusing to run: {sorted(pids-allowed)}')
    if not allow_own and (int(mem)>64 or int(util)!=0):raise RuntimeError(f'GPU {uuid} not idle: {g}')
    return {'name':name,'memory_mib':int(mem),'utilization':int(util),'pids':sorted(pids)}

def cpu_affinity():
    return {'selected_cpus':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [],'binding_changed':False}
