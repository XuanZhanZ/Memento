"""Prediction-MSE teacher/student beta training; model weights remain frozen.

Each physical rank owns exactly one CFG branch and one spatial shard. Teacher
is the current all-fresh, spatially distributed PixArt forward. Student sees the
same input and detached previous teacher communication statistics. Only directed
beta logits are optimized. Teacher output drives the scheduler trajectory.
"""
from common import *
import argparse,statistics,traceback
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from setup_pixart import load_spatial,inference


def export_beta(c,out,world,completed,optimizer,records):
    rank=dist.get_rank();values=c.scores.values().detach().cpu()
    torch.save({'beta':values,'optimizer':optimizer.state_dict(),'completed_samples':completed},out/f'checkpoint_rank{rank}.pt.tmp')
    (out/f'checkpoint_rank{rank}.pt.tmp').replace(out/f'checkpoint_rank{rank}.pt')
    obj=[None]*world;dist.all_gather_object(obj,{'rank':rank,'cfg':c.cfg,'destination':c.dest,'beta':values.tolist()})
    if rank==0:
        full=torch.ones(20,len(c.layers),2,c.p,c.p)
        for item in obj:
            full[:,:,item['cfg'],item['destination'],:]=torch.tensor(item['beta'])
        for r in range(c.p):full[:,:,:,r,r]=1
        save(out/'beta.json',{'version':1,'model':'pixart','method':'teacher-student prediction MSE + beta L2','axes':['step','layer','cfg','destination','source'],
            'shape':list(full.shape),'world':world,'completed_samples':completed,'beta':full.tolist(),
            'teacher':'same-input all-fresh spatial PixArt; previous detached teacher communication cache; teacher output drives scheduler',
            'communication_object':'full softmax-attention K/V shards; directed remote-source learned refresh gates',
            'base_weights_frozen':True,'not_proxy':True,'training_mode':os.environ.get('MEMENTO_TRAIN_MODE','train'),'requested_samples':int(os.environ.get('MEMENTO_TRAIN_COUNT',str(completed)))})
    save(out/f'progress_rank{rank}.json',{'status':'TRAINING','completed_samples':completed,'updates':len(records),'last':records[-1] if records else None})


def run(args):
    probe();torch.cuda.set_device(0);pipe,c=load_spatial(args.world)
    rank=dist.get_rank();out=ROOT/'training'/args.tag;out.mkdir(parents=True,exist_ok=True)
    assert not (out/f'progress_rank{rank}.json').exists(),'Never restart a training attempt'
    model=pipe.transformer;model.requires_grad_(False)
    optimizer=torch.optim.Adam(c.scores.parameters(),lr=.01)
    records=[];sample_index=0;stock=model.forward
    # Recompute frozen blocks during student backward without using xDiT's
    # unsupported gradient_checkpointing flag. Teacher path remains no-grad.
    for block in c.layers:
        original=block.forward
        def block_forward(*a,_fn=original,**kw):
            if c.mode=='student' and torch.is_grad_enabled():
                return checkpoint(_fn,*a,use_reentrant=False,**kw)
            return _fn(*a,**kw)
        block.forward=block_forward

    def forward(*a,**kw):
        t=c.t;c.mode='teacher';c.current={}
        with torch.no_grad():teacher=stock(*a,**kw)
        assert torch.isfinite(teacher[0]).all(),'Nonfinite fresh teacher prediction'
        assert len(c.current)==len(c.layers)
        if t>0:
            assert len(c.previous)==len(c.layers)
            c.mode='student';c.force_fresh=args.mode=='control'
            optimizer.zero_grad(set_to_none=True)
            before=c.scores.logits[t].detach().clone()
            aa=list(a);kk=dict(kw)
            if aa:aa[0]=aa[0].detach().clone().requires_grad_(True)
            else:kk['hidden_states']=kk['hidden_states'].detach().clone().requires_grad_(True)
            with torch.enable_grad():
                student=stock(*aa,**kk)
                target=teacher[0].detach();mse=F.mse_loss(student[0].float(),target.float())
                penalty=c.scores.row(t).square().mean()
                loss=(mse+args.lambda_beta*penalty)/args.world
                assert torch.isfinite(loss),'Nonfinite training loss'
                if args.mode!='control':
                    # FP16 graph gradients need scaling before the MSE reduction
                    # underflows. Gate parameters and optimizer remain FP32.
                    (loss*4096.).backward()
                    for param in c.scores.parameters():
                        if param.grad is not None:param.grad.div_(4096.)
            grad=c.scores.logits[t].grad
            gn=float(grad.norm()) if grad is not None else 0.
            if args.mode!='control':
                assert grad is not None and torch.isfinite(grad).all(),'Missing/nonfinite beta gradient'
                torch.nn.utils.clip_grad_norm_(c.scores.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            delta=float((c.scores.logits[t].detach()-before).abs().max())
            err=float((student[0].detach().float()-target.float()).abs().max())
            if args.mode=='control':assert err<1e-5,{'all_fresh_error':err}
            if args.mode=='gradient':assert args.lambda_beta==0
            assert all(p.grad is None for p in model.parameters()),'Base weights received gradients'
            rec={'sample_index':sample_index,'step':t,'mse':float(mse.detach()),'loss':float(loss.detach()),'grad_norm':gn,'logit_delta_linf':delta,'force_fresh_error':err if c.force_fresh else None}
            records.append(rec)
            save(out/f'progress_rank{rank}.json',{'status':'TRAINING','completed_samples':sample_index,'last':rec})
            print('BETA_UPDATE',json.dumps(rec),flush=True)
            del student,loss,mse,aa,kk
        c.previous=c.current;c.current={};c.mode='teacher';c.t+=1
        return teacher
    model.forward=forward
    start=time.monotonic()
    selected=samples()[:args.count]
    if len(selected)!=args.count:raise ValueError("Insufficient training samples; no silent truncation")
    for sample_index,sample in enumerate(selected):
        probe(own=True);c.reset();dist.barrier()
        result=inference(pipe,sample,'latent')
        assert c.t==20
        if result is not None:assert torch.isfinite(result.images).all()
        export_beta(c,out,args.world,sample_index+1,optimizer,records)
        save(out/f'records_rank{rank}.json',records)
    if args.mode=='gradient':
        assert any(r['grad_norm']>0 and r['logit_delta_linf']>0 for r in records), 'No data-only beta update over all19 denoising positions'
    save(out/f'summary_rank{rank}.json',{'status':'PASS','world':args.world,'rank':rank,'mode':args.mode,'samples':args.count,
        'updates':len(records),'training_seconds':time.monotonic()-start,'base_weights_frozen':True,
        'beta_shape':[20,len(c.layers),2,c.p,c.p],'lambda_beta':args.lambda_beta,
        'loss_scale':4096.,'nonzero_data_gradient_steps':sum(r['grad_norm']>0 and r['logit_delta_linf']>0 for r in records),'nonzero_data_gradient_verified':args.mode=='gradient','method':'teacher-student noise-prediction MSE; not activation drift calibration'})
    print('LEARNED_BETA_PASS',rank,args.tag,flush=True);dist.barrier()
    if rank==0:
        export=json.loads((out/'beta.json').read_text());export['training_complete']=True;export['requested_samples']=args.count;export['training_mode']=args.mode;save(out/'beta.json',export)
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--world',type=int,choices=[4,8],required=True);ap.add_argument('--count','--samples',type=int,default=200)
    ap.add_argument('--mode',choices=['control','gradient','train'],required=True);ap.add_argument('--tag',required=True);ap.add_argument('--lambda-beta',type=float,default=1e-4);args=ap.parse_args()
    try:run(args)
    except BaseException:
        save(ROOT/'training'/args.tag/f'failure_rank{os.environ.get("RANK","0")}.json',{'traceback':traceback.format_exc(),'pid':os.getpid()});raise
