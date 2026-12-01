"""Portable directional beta reader for newly trained SDXL and SVD checkpoints."""
from __future__ import annotations
import hashlib,json,math
from bisect import bisect_left,bisect_right
from pathlib import Path

AXES=['step','layer','cfg_branch','destination_spatial_rank','source_spatial_rank']

class PairPolicy:
    def __init__(self,artifact_dir,spatial,threshold=.6,interval=10,warmup_steps=4,score='raw',model='sdxl'):
        if model not in ('sdxl','svd') or spatial not in (2,4) or not -1<=threshold<=1 or interval<1 or warmup_steps not in (-1,0,1,2,3,4) or score not in ('raw','eligible_percentile'):
            raise ValueError('Invalid beta/model/topology policy')
        path=Path(artifact_dir)
        if path.is_dir():path=path/'beta_pair.json'
        if path.suffix!='.json':raise ValueError('Use completed beta_pair.json or its containing directory')
        export=json.loads(path.read_text());m=export['metadata'];training=m['training']
        if export['axes']!=AXES or m['layout']!=f'cfg2_spatial{spatial}_attention_only' or m.get('cfg_branches')!=['unconditional','conditional']:
            raise ValueError('Mismatch between trained and requested CFG/spatial topology')
        if m.get('scheduler')!='EulerDiscreteScheduler' or m.get('score_definition')!='fresh KV coefficient; reuse_score=1-beta; local diagonal fixed fresh':
            raise ValueError('Expected Euler training and raw fresh-KV beta')
        if m.get('control_only') or training['model']!=model:raise ValueError('Not a trained beta for this model')
        num_steps,num_layers,height,width=(20,70,1024,1024) if model=='sdxl' else (25,16,576,1024)
        if (training['steps'],training['height'],training['width'])!=(num_steps,height,width):raise ValueError('Training geometry does not match this inference implementation')
        if model=='svd' and (training['frames'],training['svd_min_guidance'],training['svd_max_guidance'],training['fps'],training['motion_bucket_id'],training['noise_aug_strength'])!=(14,1.,3.,7,127,.02):
            raise ValueError('SVD conditioning settings differ')
        self.layers,self.timesteps,self.beta=m['layers'],m['timesteps'],export['beta']
        if len(self.layers)!=num_layers or len(set(self.layers))!=num_layers or len(self.timesteps)!=num_steps or any(not math.isfinite(float(t)) for t in self.timesteps) or any(a<=b for a,b in zip(self.timesteps,self.timesteps[1:])):
            raise ValueError('Wrong ordered layers/timesteps')
        def check(v,dims,coord=()):
            if dims:
                if not isinstance(v,list) or len(v)!=dims[0]:raise ValueError(f'Invalid beta shape at {coord}')
                for i,x in enumerate(v):check(x,dims[1:],coord+(i,))
            elif isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not 0<=v<=1 or ((coord[0]==0 or coord[-1]==coord[-2]) and v!=1):
                raise ValueError(f'Invalid beta coefficient at {coord}')
        shape=[num_steps,num_layers,2,spatial,spatial];check(self.beta,shape)
        summary_path=path.parent/'summary.json'
        if not summary_path.is_file():raise ValueError('Missing training completion summary.json; use the completed rank0 artifact')
        summary=json.loads(summary_path.read_text())
        if (summary.get('completed_samples')!=training['samples']*training.get('epochs',1) or summary.get('control_only') or not summary.get('base_weights_frozen') or summary.get('beta_shape')!=shape):
            raise ValueError('Incomplete or incompatible learned beta training')
        self.spatial,self.threshold,self.interval,self.warmup_steps,self.score_mode=spatial,threshold,interval,warmup_steps,score
        self.metadata=m
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        self.provenance={'beta_sha256':digest,'shape':shape,'spatial':spatial,'training_resolution':[height,width],'completed_samples':summary['completed_samples']}
        positions=[(t,l,c,d,s) for t in range(warmup_steps+2,num_steps-1) if t%interval for l in range(num_layers) for c in range(2) for d in range(spatial) for s in range(spatial) if d!=s]
        values=sorted(self.value(*p) for p in positions)
        self.scores={}
        if score=='eligible_percentile':
            for p in positions:
                b=self.value(*p);self.scores[p]=(bisect_left(values,b)+bisect_right(values,b))/(2*len(values))
        self.audit=dict(model=model,spatial=spatial,raw_beta_sha256=digest,training_samples=summary['completed_samples'],threshold=threshold,interval=interval,warmup_steps=warmup_steps,score_mode=score,rule='fresh when beta > threshold; protected and local always fresh')
    def value(self,t,l,c,d,s):return self.beta[t][l][c][d][s]
    def refresh(self,target,layer,branch,dst,src):
        if not (0<=target<len(self.timesteps) and 0<=layer<len(self.layers) and branch in (0,1) and 0<=dst<self.spatial and 0<=src<self.spatial):
            raise ValueError('Invalid directional coordinates')
        if dst==src or target<=self.warmup_steps or target==len(self.timesteps)-1 or self.threshold<0 or target%self.interval==0:return True
        p=(target,layer,branch,dst,src)
        return self.scores.get(p,self.value(*p))>self.threshold
    def enqueue_plan(self,producer_step,layer,physical_rank):
        if self.spatial!=2 or physical_rank not in range(4) or producer_step not in range(len(self.timesteps)):raise ValueError('Require two-endpoint plan')
        branch,dst=divmod(physical_rank,2);src=1-dst;t=producer_step+1
        active=producer_step>self.warmup_steps and t<len(self.timesteps)-1
        return dict(source=src,peer_global_rank=branch*2+src,send=active and self.refresh(t,layer,branch,src,dst),receive=active and self.refresh(t,layer,branch,dst,src))
    def calibrate(self,layer_bytes,target_reuse):
        if self.score_mode!='raw' or len(layer_bytes)!=len(self.layers) or any(type(x)!=int or x<1 for x in layer_bytes) or not 0<target_reuse<1:raise ValueError('Invalid byte-calibration target')
        weighted={};eligible=0
        for t in range(self.warmup_steps+2,len(self.timesteps)-1):
            for l,n in enumerate(layer_bytes):
                for c in range(2):
                    for d in range(self.spatial):
                        for s in range(self.spatial):
                            if s==d:continue
                            eligible+=n
                            if t%self.interval==0:continue
                            b=self.value(t,l,c,d,s);weighted[b]=weighted.get(b,0)+n
        if not weighted:raise ValueError('No eligible remote bytes')
        choices=[(-1.,0)];count=0
        for b,n in sorted(weighted.items()):count+=n;choices.append((b,count))
        self.threshold,skipped=min(choices,key=lambda x:(abs(x[1]/eligible-target_reuse),x[1]))
        self.audit.update(threshold=self.threshold,target_eligible_byte_reuse=target_reuse,actual_eligible_byte_reuse=skipped/eligible,eligible_transport_bytes=eligible,skipped_bytes=skipped)
        return dict(self.audit)
