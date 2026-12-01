from common import *
import argparse,statistics,traceback
import torch
import torch.distributed as dist
from setup_pixart import load_native,load_spatial,inference

def run(args):
    probe();torch.cuda.set_device(0);c=None;ppengine=False
    if args.method=='native':pipe=load_native();rank=0;world=1;output=True
    elif args.method in ('fresh','memento','otil','slab_control'):
        pipe,c=load_spatial(args.world);rank=dist.get_rank();world=args.world;output=rank==0
        policy=json.loads(Path(args.policy).read_text()) if args.policy else {'reuse':[]}
        if args.method=='memento':assert args.policy and policy.get('world')==world and policy.get('kind')=='spatial'
        c.install_inference(args.method,skip=policy['reuse'],fraction=args.fraction,otil_prefix=args.otil_prefix,otil_refresh=args.otil_refresh)
    else:
        from xfuser import xFuserArgs,xFuserPixArtAlphaPipeline
        from xfuser.core.distributed import get_world_group,get_pipeline_parallel_rank,get_classifier_free_guidance_rank
        pp=args.world//2;ppengine=True
        xargs=xFuserArgs(model=str(MODEL),height=1024,width=1024,prompt=samples()[0]['prompt'],negative_prompt='',num_inference_steps=20,seed=233,warmup_steps=1,output_type='latent',use_cfg_parallel=True,ulysses_degree=1,ring_degree=1,pipefusion_parallel_degree=pp,num_pipeline_patch=pp)
        ec,ic=xargs.create_config();ec.runtime_config.dtype=torch.float16
        pipe=xFuserPixArtAlphaPipeline.from_pretrained(str(MODEL),engine_config=ec,torch_dtype=torch.float16,local_files_only=True).to('cuda')
        pipe.module.set_progress_bar_config(disable=True);pipe.prepare_run(ic,steps=3,sync_steps=1)
        rank=get_world_group().rank;world=args.world;output=pipe.is_dp_last_group()
    out=ROOT/'results'/args.tag/f'rank{rank}';out.mkdir(parents=True,exist_ok=False);rows=[]
    ids=json.loads(Path(args.sample_ids).read_text()) if args.sample_ids else [s['sample_id'] for s in samples()[:args.count]];byid={s['sample_id']:s for s in samples()};selected=[byid[k] for k in ids]
    assert len(selected)==args.count
    def generate(sample,timed):
        if c:c.reset()
        transport=None
        if args.method=='pipe_memento':
            from pipeline_memento import MementoPipelineTransport
            from xfuser.core.distributed import get_pp_group
            cfg=get_classifier_free_guidance_rank();stage=get_pipeline_parallel_rank();pp=world//2
            policy=json.loads(Path(args.policy).read_text());assert policy['world']==world
            transport=MementoPipelineTransport(get_pp_group(),mode='infer',pp_rank=stage,pp_world=pp,cfg_rank=cfg,plan={'reuse':policy['reuse']}).install_compute_skip(pipe.module.transformer)
        probe(own=True)
        if world>1:dist.barrier()
        from logical_communication import LogicalCommunication
        comm=LogicalCommunication().start()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        result=inference(pipe,sample,'latent')
        image=None
        if output:
            latent=result.images
            assert latent.shape==(1,4,128,128) and torch.isfinite(latent).all(),getattr(latent,'shape',None)
            decoded=pipe.vae.decode(latent.to(pipe.vae.dtype)/pipe.vae.config.scaling_factor,return_dict=False)[0]
            assert torch.isfinite(decoded).all(),'Nonfinite decoded image'
            image=pipe.image_processor.postprocess(decoded,output_type='pil')[0]
        torch.cuda.synchronize();elapsed=time.perf_counter()-start;communication=comm.stop()
        probe(own=True)
        if transport:tr=transport.finalize();transport.restore()
        if c:assert c.t==20,c.t
        part={'rank':rank,'seconds':elapsed,'is_output':output,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'logical_gpu_communication':communication}
        if c:part.update(cfg=c.cfg,destination=c.dest,spatial=c.p,kv_calls=c.calls,kv_payload_bytes=c.payload,skipped_layer_slots=c.skipped)
        if transport:part['transport']=tr
        parts=[part]
        if world>1:parts=[None]*world;dist.all_gather_object(parts,part)
        if not timed:return
        assert sum(bool(x['is_output']) for x in parts)==1
        if output:image.save(out/f"timed_{sample['sample_id']}.png")
        row={'sample_id':sample['sample_id'],'seed':sample['seed'],'total_s':max(x['seconds'] for x in parts),'ranks':parts,'output_rank':next(x['rank'] for x in parts if x['is_output'])}
        rows.append(row);save(out/'rows.json',rows);print('DONE',json.dumps(row),flush=True)
    # ProcessGroup writes receive buffers from its own thread. Keep ordinary
    # tensors under no_grad, rather than inference tensors with stricter writes.
    with torch.no_grad():
        generate(samples()[0],False)
        for sample in selected:generate(sample,True)
    summary={'status':'PASS','world':world,'method':args.method,'samples':len(rows),'mean_seconds':statistics.mean(r['total_s'] for r in rows),'median_seconds':statistics.median(r['total_s'] for r in rows),'output_rank':rows[0]['output_rank']}
    if args.method=='otil':summary['otil']=dict(update_fraction=args.fraction,prefix=args.otil_prefix,periodic=args.otil_refresh,final_refresh=True)
    save(out/'summary.json',summary);print('CELL_PASS',json.dumps(summary),flush=True)
    if world>1:
        dist.barrier()
        if ppengine:
            from xfuser.core.distributed import get_runtime_state
            get_runtime_state().destroy_distributed_env()
        else:dist.destroy_process_group()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['native','fresh','memento','otil','pipefusion','pipe_memento','slab_control'],required=True);ap.add_argument('--world',type=int,required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--count',type=int,required=True);ap.add_argument('--sample-ids');ap.add_argument('--fraction',type=float,default=.85);ap.add_argument('--otil-prefix',type=int,default=3);ap.add_argument('--otil-refresh',type=int,default=4);ap.add_argument('--policy');args=ap.parse_args()
    try:run(args)
    except BaseException:
        save(ROOT/'results'/args.tag/f'rank{os.environ.get("RANK","0")}'/'failure.json',{'traceback':traceback.format_exc(),'pid':os.getpid()});raise
