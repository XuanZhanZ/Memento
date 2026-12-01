"""Learned SD3 directional beta: native teacher / spatial student prediction MSE.

The native teacher is redundantly evaluated on each GPU to preserve the exact
scheduler trajectory. The student has one CFG branch and one image-token
stripe. Every remote K/V contribution mixes fresh student values and detached
previous native teacher values via a local trainable gate. Gradients cross the
spatial collectives; diffusion model weights remain frozen.
"""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from beta_core import BetaTable,Layout,StudentJointProcessor,student_forward
from memento_runtime import choose_rows,probe_gpu,save_json

class Trainer:
    def __init__(self,transformer,layout,steps,*,warmup=1,initial=.95,lr=.01,penalty=1e-4,control=False,gradient_checkpointing=True,loss_scale=1.):
        self.transformer,self.layout=transformer,layout
        self.steps,self.penalty,self.control=steps,penalty,control
        self.gradient_checkpointing,self.loss_scale=gradient_checkpointing,loss_scale
        device=next(transformer.parameters()).device
        self.betas=BetaTable(steps,len(transformer.transformer_blocks),layout.spatial_size,layout.spatial_rank,initial,warmup,device=device)
        self.optimizer=torch.optim.Adam(self.betas.parameters(),lr=lr)
        self.mode,self.step_index="idle",0
        self.previous,self.current={},{}
        self.original_processors=[];self.hooks=[]
        transformer.requires_grad_(False)
        for layer,block in enumerate(transformer.transformer_blocks):
            attn=block.attn;self.original_processors.append(attn.processor)
            attn.processor=StudentJointProcessor(layer,self,attn.processor)
            def make_hook(index,which):
                def hook(_module,_args,value):
                    if self.mode!="teacher":return
                    if value.shape[0]!=2 or value.shape[1]%layout.spatial_size:
                        raise RuntimeError("Teacher CFG/token layout mismatch")
                    branch=value[layout.branch:layout.branch+1]
                    tile=branch.chunk(layout.spatial_size,dim=1)[layout.spatial_rank]
                    self.current.setdefault(index,[None,None])[which]=tile.detach().cpu()
                return hook
            self.hooks.extend([attn.to_k.register_forward_hook(make_hook(layer,0)),attn.to_v.register_forward_hook(make_hook(layer,1))])
    def reset(self):
        self.step_index=0;self.current={};self.previous={};self.mode="idle"
    def close(self):
        for block,proc in zip(self.transformer.transformer_blocks,self.original_processors):block.attn.processor=proc
        for hook in self.hooks:hook.remove()
    def call(self,original,*args,**kwargs):
        self.current={};self.mode="teacher"
        with torch.no_grad():teacher=original(*args,**kwargs)
        if len(self.current)!=len(self.transformer.transformer_blocks):raise RuntimeError("Teacher K/V capture incomplete")
        self.current={i:torch.cat(parts,dim=-1) for i,parts in self.current.items()}
        pred=teacher.sample if hasattr(teacher,"sample") else teacher[0]
        if not torch.isfinite(pred).all():raise RuntimeError("Nonfinite teacher prediction")
        step=self.step_index;record=None
        if step>=self.betas.warmup:
            branch=self.layout.branch;tile=self.layout.spatial_rank
            target=pred[branch:branch+1].chunk(self.layout.spatial_size,dim=2)[tile].detach()
            def select(value):
                return value[branch:branch+1] if isinstance(value,torch.Tensor) and value.ndim and value.shape[0]==2 else value
            self.optimizer.zero_grad(set_to_none=True)
            self.mode="student"
            before=self.betas.logits[step].detach().clone()
            # The scheduler is always driven by the unmodified teacher prediction.
            with torch.enable_grad():
                student=student_forward(self.transformer,self,select(kwargs["hidden_states"]),select(kwargs["encoder_hidden_states"]),select(kwargs["pooled_projections"]),select(kwargs["timestep"]))
                if student.shape!=target.shape or not torch.isfinite(student).all():raise RuntimeError("Nonfinite or misaligned student prediction")
                mse=F.mse_loss(student.float(),target.float())
                penalty=self.betas.values()[step,:,self.betas.remote].square().mean()
                # Each rank contributes its local prediction loss; differentiable
                # spatial gathers sum the other ranks' downstream gradients.
                loss=(mse+self.penalty*penalty)/self.layout.active_world
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite MSE/loss")
                if not self.control:(loss*self.loss_scale).backward()
            grad_norm=0.
            if not self.control:
                grad=self.betas.logits.grad
                if grad is None or not torch.isfinite(grad).all():raise RuntimeError("Missing/nonfinite beta gradient")
                grad.div_(self.loss_scale)
                grad_norm=float(grad[step].norm())
                torch.nn.utils.clip_grad_norm_(self.betas.parameters(),1.,error_if_nonfinite=True)
                self.optimizer.step()
            elif float(mse)>2e-3:
                raise RuntimeError(f"All-fresh teacher/student MSE too large: {float(mse)}")
            if any(p.grad is not None or p.requires_grad for p in self.transformer.parameters()):raise RuntimeError("Frozen model weights acquired gradients")
            record=dict(step=step,mse=float(mse.detach()),loss=float(loss.detach()),beta_grad_norm=grad_norm,logit_delta_linf=float((self.betas.logits[step].detach()-before).abs().max()))
        self.previous=self.current;self.current={};self.mode="idle";self.step_index+=1
        return teacher,record

def load_pipeline(model,dtype):
    from diffusers import StableDiffusion3Pipeline
    from transformers import T5TokenizerFast
    tok=T5TokenizerFast(tokenizer_file=str(Path(model)/"tokenizer_3/tokenizer.json"))
    pipe=StableDiffusion3Pipeline.from_pretrained(str(model),torch_dtype=dtype,use_safetensors=True,variant="fp16",local_files_only=True,tokenizer_3=tok).to("cuda")
    pipe.set_progress_bar_config(disable=True);return pipe

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--samples",type=int,default=200)
    p.add_argument("--steps",type=int,choices=[20,28],default=20)
    p.add_argument("--world",type=int,choices=[4,8],required=True)
    p.add_argument("--dtype",choices=["bfloat16","float16"],default="bfloat16")
    p.add_argument("--lambda-beta",type=float,default=1e-4)
    p.add_argument("--control",action="store_true")
    p.add_argument("--no-gradient-checkpointing",action="store_true")
    a=p.parse_args()
    rows=choose_rows(a.data,a.samples)
    probe_gpu();torch.cuda.set_device(0)
    dist.init_process_group("nccl",init_method="env://")
    rank=dist.get_rank();assert dist.get_world_size()==a.world
    spatial=a.world//2
    groups=[dist.new_group(list(range(c*spatial,(c+1)*spatial))) for c in (0,1)]
    layout=Layout(a.world,rank,groups[rank//spatial])
    folder=a.output/f"rank{rank}";folder.mkdir(parents=True,exist_ok=False)
    dtype=getattr(torch,a.dtype);pipe=load_pipeline(a.model,dtype)
    trainer=Trainer(pipe.transformer,layout,a.steps,penalty=a.lambda_beta,control=a.control,gradient_checkpointing=not a.no_gradient_checkpointing,loss_scale=4096. if a.dtype=="float16" else 1.)
    original=pipe.transformer.forward;records=[];index=0
    def forward(*args,**kwargs):
        teacher,record=trainer.call(original,*args,**kwargs)
        if record is not None:
            record["sample_index"]=index;records.append(record)
            print("BETA_UPDATE",json.dumps(record),flush=True)
        return teacher
    pipe.transformer.forward=forward
    begun=time.monotonic()
    try:
        for index,row in enumerate(rows):
            probe_gpu(allow_own=True);trainer.reset();dist.barrier()
            with torch.no_grad():
                pipe(prompt=row["prompt"],negative_prompt="",generator=torch.Generator(device="cuda").manual_seed(row["seed"]),width=1024,height=1024,guidance_scale=5.,num_inference_steps=a.steps,output_type="latent")
            if trainer.step_index!=a.steps:raise RuntimeError("Wrong denoising step count")
            save_json(folder/"progress.json",dict(completed_samples=index+1,requested_samples=a.samples,rank=rank,last=records[-1]))
            torch.save(dict(beta=trainer.betas.values().detach().cpu(),optimizer=trainer.optimizer.state_dict(),completed_samples=index+1),folder/"checkpoint.pt.tmp")
            (folder/"checkpoint.pt.tmp").replace(folder/"checkpoint.pt")
        local=trainer.betas.values().detach().cpu()
        items=[None]*a.world;dist.all_gather_object(items,dict(cfg=layout.branch,destination=layout.spatial_rank,beta=local.tolist()))
        full=torch.ones(a.steps,len(pipe.transformer.transformer_blocks),2,spatial,spatial)
        for item in items:full[:,:,item["cfg"],item["destination"],:]=torch.tensor(item["beta"])
        if not torch.isfinite(full).all():raise RuntimeError("Nonfinite beta export")
        grad_steps=sum(r["beta_grad_norm"]>0 and r["logit_delta_linf"]>0 for r in records)
        if not a.control and not grad_steps:raise RuntimeError("No beta update was observed")
        save_json(folder/"records.json",records)
        save_json(folder/"summary.json",dict(status="PASS",completed_samples=a.samples,training_seconds=time.monotonic()-begun,rank=rank,nonzero_gradient_updates=grad_steps,base_weights_frozen=True,control=a.control))
        dist.barrier()
        if rank==0:
            save_json(a.output/"beta.json",dict(version=1,model="sd3",method="teacher-student prediction MSE + beta L2",teacher="native noise prediction; previous detached teacher image KV",communication_object="joint attention image K/V",shape=list(full.shape),axes=["step","layer","cfg","destination","source"],world=a.world,beta=full.tolist(),not_proxy=True,base_weights_frozen=True,training_complete=True,training_mode="control" if a.control else "train",completed_samples=a.samples,requested_samples=a.samples,dtype=a.dtype))
        dist.barrier()
    finally:
        pipe.transformer.forward=original;trainer.close();dist.destroy_process_group()
if __name__=="__main__":main()
