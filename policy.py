"""Convert a completed learned DiT beta export into shared spatial or PP masks."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
from memento_runtime import save_json
from pipeline_beta import derive_pipeline
sys.path.insert(0,str(Path(__file__).resolve().parent/'models/sd3'))
from age_bounded_planner import plan

def priorities(export,model):
    if export.get("model",model)!=model or not export.get("training_complete") or export.get("training_mode")!="train" or not export.get("not_proxy") or not export.get("base_weights_frozen") or export.get("completed_samples")!=export.get("requested_samples") or export["completed_samples"]<1:
        raise ValueError("Only a completed, genuine learned beta export is accepted (not control/proxy)")
    t,l,c,p,s=export["shape"]
    if l<1 or (model in ("sd3","pixart") and l!={"sd3":24,"pixart":28}[model]):raise ValueError("Unexpected transformer layers")
    if c!=2 or p!=s or p not in (2,4) or export["world"]!=2*p or t not in (20,28) or (model!="sd3" and t!=20):raise ValueError("Incompatible beta shape/topology")
    beta=export["beta"]
    if len(beta)!=t:raise ValueError("Invalid step dimension")
    out=[]
    for i,step in enumerate(beta):
        if len(step)!=l:raise ValueError("Invalid layer dimension")
        row=[]
        for layer in step:
            if len(layer)!=2 or any(len(branch)!=p or any(len(dest)!=p for dest in branch) for branch in layer):raise ValueError("Invalid CFG/peer dimensions")
            vals=[]
            for branch in layer:
                for d,peers in enumerate(branch):
                    for src,b in enumerate(peers):
                        if isinstance(b,bool) or not isinstance(b,(int,float)) or not math.isfinite(b) or not 0<=b<=1 or ((i==0 or src==d) and b!=1):raise ValueError("Invalid fresh-KV coefficient")
                        if src!=d:vals.append(b)
            row.append(max(vals))
        out.append(row)
    return out

def derive(export,model,kind,*,fraction=.15,pipe_steps=2,prefix=3,refresh=4,tail=1):
    scores=priorities(export,model);steps,layers=len(scores),len(scores[0]);world=export["world"];p=world//2
    if prefix<1 or refresh<1 or tail<1 or prefix+tail>=steps:raise ValueError("Invalid protected schedule")
    info=dict(model=model,kind=kind,world=world,steps=steps,training_samples=export["completed_samples"],source="learned teacher-student MSE beta; max remote gate; no image-quality selection",layer_count=layers,dtype=export.get("dtype"),prefix=prefix,refresh=refresh,tail=tail,maximum_age=1)
    if kind=="spatial":
        if not 0<fraction<1:raise ValueError("Reuse fraction must be in (0,1)")
        target=round(fraction*steps*layers)
        eligible=sum(t%refresh!=0 for t in range(prefix,steps-tail))*layers
        if not 1<=target<=eligible:raise ValueError("Requested layer-step budget exceeds feasible positions")
        selected=plan(scores,budget=(target+.01)/eligible,refresh=refresh,max_age=1,prefix=prefix,suffix=tail)
        if len(selected)!=target:raise RuntimeError("Policy budget mismatch")
        return dict(info,reuse=sorted(map(list,selected)),slots=target,realized_fraction_all_layer_steps=target/(steps*layers),requested_fraction_all_layer_steps=fraction)
    if kind!="pipeline" or pipe_steps<1:raise ValueError("Invalid pipeline policy")
    # Complete denoising waves, same across CFG/stage/patch; conservative projection.
    candidates=[(max(scores[t]),t) for t in range(prefix,steps-tail) if t%refresh]
    selected=[]
    for _,t in sorted(candidates):
        if any(abs(t-u)==1 for u in selected):continue
        selected.append(t)
        if len(selected)==pipe_steps:break
    if len(selected)!=pipe_steps:raise ValueError("Requested pipeline waves infeasible")
    stages=range(p-1) if model=="sd3" else range(p)
    return dict(info,reuse_steps=sorted(selected),reuse=[[c,b,t,q] for c in range(2) for b in stages for t in sorted(selected) for q in range(p)],not_native_pp_boundary_beta=True,cache_type="latent boundary receive-cache" if model=="sd3" else "stage output compute-cache")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["sd3","pixart","sana"],required=True)
    p.add_argument("--beta",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--kind",choices=["spatial","pipeline"],default="spatial")
    p.add_argument("--reuse",type=float,default=.15)
    p.add_argument("--pipe-steps",type=int,default=2)
    p.add_argument("--prefix",type=int);p.add_argument("--refresh",type=int);p.add_argument("--tail",type=int)
    a=p.parse_args()
    export=json.loads(a.beta.read_text())
    if export.get("kind")=="pipeline_beta":
        if a.kind!="pipeline":p.error("Native pipeline beta requires --kind pipeline")
        result=derive_pipeline(export,a.model,pipe_steps=a.pipe_steps,prefix=a.prefix,refresh=a.refresh,tail=a.tail)
    else:
        result=derive(export,a.model,a.kind,fraction=a.reuse,pipe_steps=a.pipe_steps,
                      prefix=3 if a.prefix is None else a.prefix,
                      refresh=4 if a.refresh is None else a.refresh,
                      tail=1 if a.tail is None else a.tail)
    if a.output.exists():p.error("Use a new output policy")
    save_json(a.output,result);print("POLICY_WRITTEN",a.output)
if __name__=="__main__":main()
