#!/usr/bin/env python3
"""Unified rank entrypoint. Use torchrun for 4/8 GPUs; use python for Native."""
from __future__ import annotations
import argparse,json,math,os,sys
from pathlib import Path
from memento_runtime import choose_rows,bind_rank_gpu,probe_gpu

ROOT=Path(__file__).resolve().parent
MODELS=['sdxl','svd','pixart','sana','sd3']
DIT={'pixart','sana','sd3'}

def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['train','infer'])
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True,help='JSON/JSONL manifest; SVD conditions use image paths')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=200)
    p.add_argument('--world',type=int,choices=[1,4,8],default=4)
    p.add_argument('--method',choices=['native','sync','distrifusion','memento','pipefusion','pipe_memento','otil'],default=None)
    p.add_argument('--beta',type=Path,help='UNet only: rank0 completed beta_pair.json or containing directory')
    p.add_argument('--policy',type=Path,help='DiT only: JSON produced by policy.py')
    p.add_argument('--steps',type=int,help='Defaults to 25 for SVD, 20 otherwise; SD3 also supports 28')
    p.add_argument('--dtype',choices=['float16','bfloat16'],help='SD3 only: default BF16; other models fixed to validated dtype')
    p.add_argument('--lambda-beta',type=float,default=1e-4)
    p.add_argument('--training-layout',choices=['spatial','pipeline'],default='spatial',
                   help='Choose a separate spatial or native PipeFusion beta training run')
    p.add_argument('--pipeline-prefix',type=int,default=3)
    p.add_argument('--pipeline-refresh',type=int,default=4)
    p.add_argument('--pipeline-tail',type=int,default=1)
    p.add_argument('--pipeline-lr',type=float,default=.01)
    p.add_argument('--pipeline-radius',type=float,default=.2,help='SPSA logit perturbation radius')
    p.add_argument('--pipeline-initial-beta',type=float,default=.9)
    p.add_argument('--pipeline-control-tolerance',type=float,default=1e-6)
    p.add_argument('--control',action='store_true',help='Teacher/student all-fresh numerical control, no beta learning')
    p.add_argument('--threshold',type=float,default=.6,help='SDXL/SVD raw fresh beta threshold')
    p.add_argument('--refresh',type=int,default=10,help='SDXL/SVD periodic refresh interval')
    p.add_argument('--sync-warmup',type=int,default=4,help='SDXL/SVD warmup counter (p5 when 4)')
    p.add_argument('--target-reuse',type=float,help='SVD byte-weighted threshold calibration using actual layer sizes')
    p.add_argument('--kv-backend',choices=['matched_p2p','spatial_allgather','legacy_peer_p2p'],default='matched_p2p')
    p.add_argument('--fraction',type=float,default=.85,help='OTIL fraction of eligible tokens/tiles refreshed (not reuse fraction)')
    p.add_argument('--otil-prefix',type=int,help='OTIL initial full-refresh step count; includes step 0')
    p.add_argument('--otil-refresh',type=int,help='OTIL periodic full refresh interval; 0 disables periodic refresh')
    p.add_argument('--otil-tile-size',type=int,help='OTIL spatial tile side in feature-grid units (UNet) or image tokens (SD3)')
    p.add_argument('--dry-run',action='store_true',help='Validate configuration, manifest, checkpoint or policy and print command; no GPU')
    return p

def configure_otil(a,p,steps):
    if a.method!='otil':
        if any(x is not None for x in (a.otil_prefix,a.otil_refresh,a.otil_tile_size)):
            p.error('OTIL options require --method otil')
        return
    if a.beta is not None or a.policy is not None:
        p.error('OTIL does not use a learned beta or policy')
    if a.otil_prefix is None:
        a.otil_prefix=a.sync_warmup+1 if a.model not in DIT else {'sd3':5,'pixart':3,'sana':2}[a.model]
    if a.otil_refresh is None:a.otil_refresh=4 if a.model in ('pixart','sana') else 0
    if not 1<=a.otil_prefix<=steps or a.otil_refresh<0:
        p.error('OTIL requires at least one initial fresh step and a nonnegative refresh interval')
    if a.model in ('pixart','sana'):
        if a.otil_tile_size is not None:p.error('PixArt/SANA use rotating token subsets, not spatial tiles')
    else:
        if a.otil_tile_size is None:a.otil_tile_size=4 if a.model=='sd3' else 8
        if a.otil_tile_size<1:p.error('OTIL tile size must be positive')
        if a.model=='sd3' and (64//(a.world//2))%a.otil_tile_size:
            p.error('SD3 tile size must divide the local 64x(64/spatial) image-token grid')
    if a.model not in DIT:a.sync_warmup=a.otil_prefix-1

def validate_policy(a,steps):
    if a.method in ('memento','pipe_memento') and a.model in DIT:
        if not a.policy:raise ValueError('Use policy.py to derive a policy from learned beta')
        q=json.loads(a.policy.read_text());kind='spatial' if a.method=='memento' else 'pipeline'
        if (q.get('model'),q.get('world'),q.get('steps'),q.get('kind'))!=(a.model,a.world,steps,kind) or q.get('training_samples',0)<1:raise ValueError('Policy/model/world/steps mismatch')
        if a.model=='sd3' and q.get('dtype') is not None and q['dtype']!=a.dtype:raise ValueError('SD3 training and inference dtype differ')
        if kind=='pipeline' and q.get('source_kind')=='pipeline_beta':
            from pipeline_beta import validate_pipeline_policy
            validate_pipeline_policy(q,a.model,a.world,steps)
            if q.get('dtype')!=a.dtype:raise ValueError('Pipeline beta dtype mismatch')
            return
        slots=q.get('reuse');prefix=q['prefix'];refresh=q['refresh'];tail=q['tail']
        if not isinstance(slots,list) or not slots or len(set(map(tuple,slots)))!=len(slots):raise ValueError('Invalid or empty reuse plan')
        if kind=='spatial':
            layers=q['layer_count']
            if not isinstance(layers,int) or layers<1:raise ValueError('Missing policy layer count')
            for t,l in slots:
                if not prefix<=t<steps-tail or t%refresh==0 or l<0 or (layers is not None and l>=layers) or [t-1,l] in slots:raise ValueError('Invalid spatial mask')
        else:
            p=a.world//2;stages=range(p-1) if a.model=='sd3' else range(p);waves=q['reuse_steps']
            expected={(c,b,t,patch) for c in range(2) for b in stages for t in waves for patch in range(p)}
            if set(map(tuple,slots))!=expected or any(t<prefix or t>=steps-tail or t%refresh==0 or t-1 in waves for t in waves):raise ValueError('Invalid pipeline wave mask')
    elif a.method=='memento':
        if not a.beta:raise ValueError('Provide completed --beta')
        from unet_policy import PairPolicy
        PairPolicy(a.beta,a.world//2,threshold=a.threshold,interval=a.refresh,warmup_steps=a.sync_warmup,model=a.model)

def command(a,rank,steps):
    b=ROOT/'models'/a.model
    model=str(a.model_dir);data=str(a.data);out=str(a.output);world=str(a.world);count=str(a.samples)
    native_pipeline=(a.task=='train' and a.training_layout=='pipeline') or (
        a.task=='infer' and a.method=='pipe_memento' and a.policy is not None
        and json.loads(a.policy.read_text()).get('source_kind')=='pipeline_beta')
    if native_pipeline:
        options=[a.task,'--model',a.model,'--model-dir',model,'--data',data,'--output',out,
                 '--world',world,'--steps',str(steps),'--samples',count,'--dtype',a.dtype]
        if a.task=='train':
            options+=['--prefix',str(a.pipeline_prefix),'--refresh',str(a.pipeline_refresh),
                      '--tail',str(a.pipeline_tail),'--lambda-beta',str(a.lambda_beta),
                      '--lr',str(a.pipeline_lr),'--radius',str(a.pipeline_radius),
                      '--initial-beta',str(a.pipeline_initial_beta),
                      '--control-tolerance',str(a.pipeline_control_tolerance)]
            if a.control: options+=['--control']
        else:options+=['--policy',str(a.policy)]
        return [sys.executable,'-u',str(ROOT/'pipeline_runner.py'),*options]
    if a.task=='train':
        if a.model not in DIT:
            backend=b/('train' if a.model=='svd' else f'train_w{world}')/'train_pair.py'
            options=[a.model,'--model-dir',model,'--data',data,'--output',str(a.output/f'rank{rank}'),'--samples',count,'--steps',str(steps),'--lambda-beta',str(a.lambda_beta),'--warmup-steps','1']
            if a.model=='svd':options+=['--svd-attention','spatial']
            else:options+=['--scheduler','euler']
            if a.control:options+=['--control-only']
        elif a.model=='sd3':
            backend=b/'train_beta.py';options=['--model',model,'--data',data,'--output',out,'--samples',count,'--steps',str(steps),'--world',world,'--dtype',a.dtype,'--lambda-beta',str(a.lambda_beta)]
            if a.control:options+=['--control']
        else:
            backend=b/'train_beta.py';options=['--world',world,'--count',count,'--mode','control' if a.control else 'train','--tag','run','--lambda-beta',str(a.lambda_beta)]
    elif a.model not in DIT:
        backend=b/'infer/run_inference.py'
        options=['--model',a.model,'--method','single' if a.method=='native' else a.method,'--model-dir',model,'--inputs',data,'--samples',count,'--world',world,'--rank',str(rank),'--master',os.environ.get('MASTER_ADDR','127.0.0.1'),'--port',os.environ.get('MASTER_PORT','29500'),'--run-root',str(a.output/f'rank{rank}'),'--steps',str(steps),'--sync-warmup',str(a.sync_warmup),'--beta-threshold',str(a.threshold),'--refresh-interval',str(a.refresh),'--kv-backend',a.kv_backend,'--fraction',str(a.fraction)]
        if a.world>1:options+=['--split-cfg']
        if a.method=='otil':options+=['--otil-refresh',str(a.otil_refresh),'--otil-tile-size',str(a.otil_tile_size)]
        if a.beta:options+=['--pair-artifact-dir',str(a.beta)]
        if a.target_reuse is not None:options+=['--target-reuse',str(a.target_reuse)]
    elif a.model=='sd3':
        backend=b/'worker.py';options=['--model',model,'--data',data,'--output',out,'--method',a.method,'--world',world,'--samples',count,'--steps',str(steps),'--dtype',a.dtype]
        if a.policy:options+=['--policy',str(a.policy)]
        if a.method=='otil':options+=['--fraction',str(a.fraction),'--otil-prefix',str(a.otil_prefix),'--otil-refresh',str(a.otil_refresh),'--otil-tile-size',str(a.otil_tile_size)]
    else:
        backend=b/'worker.py';options=['--method','fresh' if a.method=='sync' else a.method,'--world',world,'--tag','run','--count',count,'--fraction',str(a.fraction)]
        if a.policy:options+=['--policy',str(a.policy)]
        if a.method=='otil':options+=['--otil-prefix',str(a.otil_prefix),'--otil-refresh',str(a.otil_refresh)]
    return [sys.executable,'-u',str(backend),*options]

def main():
    p=args_parser();a=p.parse_args()
    if a.steps is None:a.steps=25 if a.model=='svd' else 20
    steps=a.steps
    if not (steps in (20,28) if a.model=='sd3' else steps==(25 if a.model=='svd' else 20)):p.error('Unsupported model/step schedule')
    if a.dtype is not None and a.model!='sd3':p.error('dtype override is supported only for SD3')
    if a.dtype is None:a.dtype='bfloat16' if a.model=='sd3' else ('bfloat16' if a.model=='sana' else 'float16')
    if a.samples<1 or a.lambda_beta<0 or not 0<a.fraction<=1:p.error('Invalid count/lambda/fraction')
    if a.task=='train':
        if a.world not in (4,8) or a.method or a.policy or a.beta:p.error('Train on 4/8 GPUs without inference options')
        if a.training_layout=='pipeline':
            if a.model not in DIT:p.error('Native pipeline training is only available for DiT models')
            from pipeline_beta import eligible_steps
            try:
                if not eligible_steps(steps,a.pipeline_prefix,a.pipeline_refresh,a.pipeline_tail):raise ValueError('No eligible pipeline steps')
                if not (math.isfinite(a.lambda_beta) and 0<a.pipeline_initial_beta<1 and 0<a.pipeline_lr<1 and 0<a.pipeline_radius<=1 and math.isfinite(a.pipeline_control_tolerance) and a.pipeline_control_tolerance>=0):raise ValueError('Invalid pipeline training hyperparameters')
            except ValueError as e:p.error(str(e))
    else:
        if a.training_layout!='spatial':p.error('--training-layout is for training only')
        a.method=a.method or 'memento'
        if (a.method=='native')!=(a.world==1):p.error('Native uses world=1; other methods require world=4/8')
        if a.model not in DIT and a.method in ('pipefusion','pipe_memento'):p.error('PipeFusion supported for PixArt/SANA/SD3 only')
        if a.model in DIT and a.method=='distrifusion':p.error('Use sync for validated current-step spatial DiT baseline')
        if a.control:p.error('--control is for training only')
        if a.target_reuse is not None and (a.model!='svd' or a.method!='memento' or not 0<a.target_reuse<1):p.error('--target-reuse is SVD Memento only')
    configure_otil(a,p,steps)
    for name in ('model_dir','data','output','beta','policy'):
        val=getattr(a,name)
        if val is not None:setattr(a,name,val.expanduser().resolve())
    try:
        if not (a.model_dir/'model_index.json').is_file():raise FileNotFoundError('Local Diffusers model directory must contain model_index.json')
        rows=choose_rows(a.data,a.samples,video=a.model=='svd')
        if a.task=='infer':validate_policy(a,steps)
        rank=int(os.environ.get('RANK','0'))
        cmd=command(a,rank,steps)
        if a.dry_run:
            print(json.dumps(dict(validated_samples=len(rows),first_sample=rows[0]['sample_id'],last_sample=rows[-1]['sample_id'],world=a.world,steps=steps,command=cmd),indent=2));return
        if int(os.environ.get('WORLD_SIZE','1'))!=a.world or not 0<=rank<a.world:
            raise ValueError('WORLD_SIZE/RANK do not match --world; use torchrun')
        if a.output.exists():
            # For shared output, concurrent ranks may create the common output
            # parent; each actual per-rank directory has an exclusive check.
            marker=a.output/f'rank{rank}'
            if marker.exists():raise FileExistsError(marker)
        bind_rank_gpu();probe_gpu()
        os.environ['MEMENTO_RUN_ROOT']=str(a.output)
        os.environ['MEMENTO_MODEL_DIR']=str(a.model_dir)
        os.environ['MEMENTO_DATA']=str(a.data)
        os.environ['MEMENTO_TRAIN_COUNT']=str(a.samples)
        os.environ['MEMENTO_TRAIN_MODE']='control' if a.control else 'train'
        os.environ['MEMENTO_MODEL_NAME']=a.model
        os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'third_party/xdit'),os.environ.get('PYTHONPATH','')])
        os.execvpe(cmd[0],cmd,os.environ)
    except (ValueError,KeyError,OSError,RuntimeError) as e:p.error(str(e))
if __name__=='__main__':main()
