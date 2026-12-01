"""CPU-safe immutable per-generation all-rank commits; no Torch/CUDA imports."""
from pathlib import Path
import hashlib,json,re,shutil

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def file_info(path):
    return dict(size=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def key_for(row,repeat,repeats):
    if not re.fullmatch(r'image-\d{6}',row['sample_id']) or repeat not in range(repeats) or repeats not in (1,3):raise ValueError('Invalid generation key')
    return row['sample_id'] if repeats==1 else row['sample_id']+f'_repeat{repeat}'

def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('Committed result cannot be replaced')
        return
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n');temp.replace(path)

def local_receipt(run,source,row,repeat,repeats,rank,record,check=None):
    key=key_for(row,repeat,repeats)
    files={}
    if rank==0:
        files={key+suffix:file_info(run/(key+suffix)) for suffix in tuple(['.png','.pt']+[f'_frame{i:02d}.png' for i in range(14)])}
        if check is None or check['sample_id']!=row['sample_id'] or check['seed']!=row['seed']:raise ValueError('Missing exact latent check')
    if (record['sample_id'],record['seed'],record['repeat'])!=(row['sample_id'],row['seed'],repeat):raise ValueError('Input/timing mismatch')
    return dict(rank=rank,key=key,source_sha256=digest(source),input=dict(row),repeat=repeat,repeats=repeats,record=record,files=files,check=check if rank==0 else None)

def combine(receipts,world):
    if world not in (1,4,8) or len(receipts)!=world or [q['rank'] for q in receipts]!=list(range(world)):raise ValueError('Missing or duplicated active rank')
    first=receipts[0]
    for q in receipts:
        for name in ('key','source_sha256','input','repeat','repeats','record'):
            if q[name]!=first[name]:raise ValueError('Ranks disagree: '+name)
        if q['rank'] and (q['files'] or q['check'] is not None):raise ValueError('Unexpected non-rank0 image ownership')
    expected={first['key']+suffix for suffix in ['.png','.pt']+[f'_frame{i:02d}.png' for i in range(14)]}
    if set(first['files'])!=expected or first['check'] is None:raise ValueError('Incomplete exact output')
    if len(first['record']['ranks'])!=world or [q['rank'] for q in first['record']['ranks']]!=list(range(world)):raise ValueError('Incomplete rank timing')
    return dict(schema='svd-quality50-common-generation-v1',world=world,key=first['key'],source_sha256=first['source_sha256'],input=first['input'],repeat=first['repeat'],repeats=first['repeats'],record=first['record'],files=first['files'],check=first['check'])

def inspect(run,source,rows,repeats,world,rank):
    """Return only source-bound valid commits, never infer acceptance from PNG alone."""
    result={};expected={key_for(row,rep,repeats):(row,rep) for rep in range(repeats) for row in rows}
    for key,(row,rep) in expected.items():
        p=run/'commits'/(key+'.json')
        if not p.exists():continue
        c=json.loads(p.read_text())
        if (c.get('schema'),c.get('world'),c.get('source_sha256'),c.get('key'),c.get('repeat'),c.get('repeats'),c.get('input'))!=('svd-quality50-common-generation-v1',world,digest(source),key,rep,repeats,row):raise ValueError('Commit provenance/input mismatch')
        if set(c['files'])!={key+suffix for suffix in ['.png','.pt']+[f'_frame{i:02d}.png' for i in range(14)]}:raise ValueError('Invalid committed artifact names')
        if rank==0:
            for name,m in c['files'].items():
                if file_info(run/name)!=m:raise ValueError('Committed output differs: '+name)
        result[key]=digest(c)
    return result

def common_prefix(available,rows,repeats):
    if len(available) not in (1,4,8):raise ValueError('Invalid active-rank set')
    keys=[]
    for rep in range(repeats):
        for row in rows:
            key=key_for(row,rep,repeats);hashes=[q.get(key) for q in available]
            if not hashes[0] or len(set(hashes))!=1:return keys
            keys.append(key)
    return keys

def restore(previous,current,keys,source,rows,repeats,world,rank):
    verified=inspect(previous,source,rows,repeats,world,rank);records=[];checks=[]
    for key in keys:
        if key not in verified:raise ValueError('Cannot restore absent rank commit')
        c=json.loads((previous/'commits'/(key+'.json')).read_text())
        if rank==0:
            for name,info in c['files'].items():
                dest=current/name
                if dest.exists():
                    if file_info(dest)!=info:raise ValueError('Existing restore output differs')
                else:shutil.copy2(previous/name,dest)
                if file_info(dest)!=info:raise ValueError('Copy verification failed')
        atomic_json(current/'commits'/(key+'.json'),c)
        records.append(c['record']);checks.append(c['check'])
    return records,checks
