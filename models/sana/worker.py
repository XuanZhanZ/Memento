from common import *
import argparse,statistics,traceback
import torch
import torch.distributed as dist
from setup_sana import load_native,load_spatial,inference


def run(args):
    probe();torch.cuda.set_device(0);c=None
    if args.method=='native':pipe=load_native();rank=0;world=1;output=True
    elif args.method in ['fresh','memento','otil']:
        pipe,c=load_spatial(args.world);rank=dist.get_rank();world=args.world
        from xfuser.core.distributed import is_dp_last_group
        output=is_dp_last_group()
        skip = []
        if args.method == 'memento':
            assert args.policy
            policy = json.loads(Path(args.policy).read_text())
            assert policy['world']==world and policy['training_samples']>=1 and policy.get('kind')=='spatial'
            assert 0 < policy['realized_fraction_all_layer_steps'] <= 1
            skip = policy['reuse']
        c.install_inference(args.method,skip=skip,fraction=args.fraction,otil_prefix=args.otil_prefix,otil_refresh=args.otil_refresh)
    else:
        from xfuser import xFuserArgs,xFuserSanaPipeline
        from xfuser.core.distributed import get_world_group,get_pipeline_parallel_rank,get_classifier_free_guidance_rank
        from yunchang.kernels import AttnType
        if not hasattr(AttnType,'TORCH'):setattr(AttnType,'TORCH',AttnType.TORCH_FLASH)
        pp=args.world//2
        xargs=xFuserArgs(model=str(MODEL),height=1024,width=1024,prompt=samples()[0]['prompt'],negative_prompt='',num_inference_steps=20,seed=233,warmup_steps=1,output_type='pil',use_cfg_parallel=True,ulysses_degree=1,ring_degree=1,pipefusion_parallel_degree=pp,num_pipeline_patch=pp)
        ec,ic=xargs.create_config();ec.runtime_config.dtype=torch.bfloat16
        pipe=xFuserSanaPipeline.from_pretrained(str(MODEL),engine_config=ec,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
        pipe.vae.to(torch.bfloat16);pipe.text_encoder.to(torch.bfloat16);pipe.module.set_progress_bar_config(disable=True)
        pipe.prepare_run(ic,steps=3,sync_steps=1);rank=get_world_group().rank;world=args.world;output=pipe.is_dp_last_group()
    out=ROOT/'results'/args.tag/f'rank{rank}';out.mkdir(parents=True,exist_ok=False);rows=[]
    selected=samples()[args.offset:args.offset+args.count]
    if args.sample_ids:
        ids=json.loads(Path(args.sample_ids).read_text());by_id={s['sample_id']:s for s in samples()};selected=[by_id[x] for x in ids];assert len(selected)==args.count
    assert len(selected)==args.count
    for index,sample in enumerate([samples()[0], *selected]):
        timed = index > 0
        if c:c.reset();c.calls=0;c.payload=0;c.skipped=0
        transport=None
        if args.method=='pipe_memento':
            from pipeline_memento import MementoPipelineTransport
            from xfuser.core.distributed import get_pp_group
            # Feasibility-only one-step fixed cache exercise. A post-training
            # selected/validated plan must replace this in the final matrix.
            pp=args.world//2;cfg=get_classifier_free_guidance_rank();stage=get_pipeline_parallel_rank()
            assert args.policy,'Post-training PP reuse requires explicit frozen policy'
            pp_policy=json.loads(Path(args.policy).read_text());assert pp_policy['world']==args.world
            reuse=pp_policy['reuse']
            transport=MementoPipelineTransport(get_pp_group(),mode='infer',pp_rank=stage,pp_world=pp,cfg_rank=cfg,plan={'reuse':reuse}).install_compute_skip(pipe.module.transformer)
        probe(own=True)
        if world>1:dist.barrier()
        from logical_communication import LogicalCommunication
        comm=LogicalCommunication().start()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        result=inference(pipe,sample)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        communication=comm.stop()
        probe(own=True)
        part={'logical_gpu_communication':communication,'rank':rank,'seconds':elapsed,'is_output':output,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        if c:part.update(cfg=c.cfg,destination=c.dest,spatial=c.p,stat_calls=c.calls,stat_payload_bytes=c.payload,skipped_layer_slots=c.skipped)
        if transport:part['transport']=transport.finalize();transport.restore()
        parts=[None]*world
        if world>1:dist.all_gather_object(parts,part)
        else:parts=[part]
        if c:
            assert c.t==20 and c.skipped==len(skip)
            assert c.calls==len(c.layers)*20-len(skip)
        if not timed:
            continue
        if output:
            image=result.images
            assert len(image)==1;image[0].save(out/f"timed_{sample['sample_id']}.png")
        row={'sample_id':sample['sample_id'],'seed':sample['seed'],'total_s':max(x['seconds'] for x in parts),'ranks':parts,'output_rank':next(x['rank'] for x in parts if x['is_output'])}
        rows.append(row);save(out/'rows.json',rows);print('DONE',json.dumps(row),flush=True)
        if c:assert c.t==20,(c.t,'Unexpected scheduler steps')
    summary={'status':'PASS','world':world,'method':args.method,'tag':args.tag,'samples':args.count,'mean_seconds':statistics.mean(r['total_s'] for r in rows),'median_seconds':statistics.median(r['total_s'] for r in rows),'output_rank':rows[0]['output_rank'],'feasibility_only':args.feasibility}
    if c:summary.update(cfg=c.cfg,destination=c.dest,spatial=c.p,stat_calls=c.calls,stat_payload_bytes=c.payload,skipped_layer_slots=c.skipped)
    if args.method=='otil':summary['otil']=dict(update_fraction=args.fraction,prefix=args.otil_prefix,periodic=args.otil_refresh,final_refresh=False)
    save(out/'summary.json',summary);print('CELL_PASS',json.dumps(summary),flush=True)
    if world>1:
        dist.barrier()
        from xfuser.core.distributed import get_runtime_state
        get_runtime_state().destroy_distributed_env()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['native','fresh','memento','otil','pipefusion','pipe_memento'],required=True);ap.add_argument('--world',type=int,required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--count',type=int,default=1);ap.add_argument('--offset',type=int,default=0);ap.add_argument('--fraction',type=float,default=.75);ap.add_argument('--otil-prefix',type=int,default=2);ap.add_argument('--otil-refresh',type=int,default=4);ap.add_argument('--policy');ap.add_argument('--feasibility',action='store_true');ap.add_argument('--sample-ids');args=ap.parse_args()
    try:run(args)
    except BaseException:
        save(ROOT/'results'/args.tag/f'rank{os.environ.get("RANK","0")}'/'failure.json',{'traceback':traceback.format_exc(),'pid':os.getpid()});raise
