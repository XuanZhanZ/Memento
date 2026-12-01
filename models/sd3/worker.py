"""SD3 inference: Native, sync spatial, learned spatial, OTIL and pipeline modes."""
import argparse,datetime,json,os,statistics,time
from pathlib import Path
import torch
import torch.distributed as dist
from memento_runtime import choose_rows,probe_gpu,save_json,otil_full_refresh
from train_beta import load_pipeline

def decode(pipe,latent):
    scaled=latent/pipe.vae.config.scaling_factor
    if getattr(pipe.vae.config,'shift_factor',None) is not None:scaled=scaled+pipe.vae.config.shift_factor
    return pipe.image_processor.postprocess(pipe.vae.decode(scaled.to(pipe.vae.dtype),return_dict=False)[0],output_type='pil')[0]

def check_policy(a,kind):
    if a.policy is None:raise ValueError("Learned beta policy required")
    p=json.loads(a.policy.read_text())
    if (p.get("model"),p.get("world"),p.get("steps"),p.get("kind"))!=("sd3",a.world,a.steps,kind):raise ValueError("Wrong learned policy topology, step count or method")
    return p

def run(a):
    rank=int(os.environ.get("RANK","0"));data=choose_rows(a.data,a.samples)
    folder=a.output/f"rank{rank}";folder.mkdir(parents=True,exist_ok=False)
    probe_gpu();torch.cuda.set_device(0)
    dtype=getattr(torch,a.dtype);c=None;pp_mode=a.method in ("pipefusion","pipe_memento")
    policy=check_policy(a,"spatial" if a.method=="memento" else "pipeline") if a.method in ("memento","pipe_memento") else None
    output=rank==0
    if pp_mode:
        from xfuser import xFuserArgs,xFuserStableDiffusion3Pipeline
        from xfuser.core.distributed import get_world_group,get_runtime_state,get_pp_group,get_pipeline_parallel_rank,get_classifier_free_guidance_rank
        from transformers import T5TokenizerFast,T5EncoderModel
        from pipeline_memento import MementoPipelineTransport
        pp=a.world//2
        engine=xFuserArgs(model=str(a.model),height=1024,width=1024,prompt=data[0]['prompt'],negative_prompt='',num_inference_steps=a.steps,seed=data[0]['seed'],warmup_steps=1,output_type='pil',guidance_scale=5.,use_cfg_parallel=True,ulysses_degree=1,ring_degree=1,pipefusion_parallel_degree=pp,num_pipeline_patch=pp,no_use_resolution_binning=True)
        ec,ic=engine.create_config();ec.runtime_config.dtype=dtype
        assert get_world_group().rank==rank and get_world_group().world_size==a.world
        tok=T5TokenizerFast(tokenizer_file=str(a.model/'tokenizer_3/tokenizer.json'))
        t5=T5EncoderModel.from_pretrained(str(a.model/'text_encoder_3'),torch_dtype=dtype,variant='fp16',local_files_only=True)
        pipe=xFuserStableDiffusion3Pipeline.from_pretrained(str(a.model),engine_config=ec,torch_dtype=dtype,use_safetensors=True,variant='fp16',local_files_only=True,tokenizer_3=tok,text_encoder_3=t5).to('cuda')
        pipe.module.set_progress_bar_config(disable=True);pipe.prepare_run(ic,steps=3,sync_steps=1)
        output=pipe.is_dp_last_group()
        transport=MementoPipelineTransport(get_pp_group(),mode='infer',pp_rank=get_pipeline_parallel_rank(),pp_world=pp,cfg_rank=get_classifier_free_guidance_rank(),plan=policy).install() if policy else None
    else:
        if a.world>1:dist.init_process_group("nccl",timeout=datetime.timedelta(minutes=10))
        pipe=load_pipeline(a.model,dtype);transport=None
        if a.world>1:
            from sync_beta_transport import MementoSpatialCoordinator
            from spatial_sd3 import install_spatial_transformer
            if a.method=='otil':
                from otil_spatial_sd3 import SpatialCoordinator
                c=SpatialCoordinator(a.world,rank,a.steps,fraction=a.fraction,prefix=a.otil_prefix,refresh=a.otil_refresh,tile_size=a.otil_tile_size)
            else:
                c=MementoSpatialCoordinator(a.world,rank,a.steps,policy)
            install_spatial_transformer(pipe.transformer,c)
    rows=[]
    try:
        # no_grad instead of inference tensors for NCCL receive-buffer writes.
        with torch.no_grad():
            for index,sample in enumerate([data[0],*data]):
                if c:c.reset_sample()
                if transport:
                    for items in [transport.send_counts,transport.recv_counts,transport.previous,transport.pending_stats,transport.audit]:items.clear()
                    transport.records=[]
                probe_gpu(allow_own=True)
                if a.world>1:dist.barrier()
                calls,skipped=(c.calls,c.skipped) if c else (0,0)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                result=pipe(prompt=sample['prompt'],negative_prompt='',generator=torch.Generator(device='cuda').manual_seed(sample['seed']),width=1024,height=1024,guidance_scale=5.,num_inference_steps=a.steps,output_type='pil' if pp_mode else 'latent')
                if c:c.finish()
                image=None
                if output:
                    if pp_mode:image=result.images[0]
                    else:
                        latent=result.images
                        if not torch.isfinite(latent).all():raise RuntimeError("Nonfinite latent")
                        image=decode(pipe,latent)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                stats=transport.finalize()['audit'] if transport else {}
                if c:
                    if a.method=='otil':
                        partial=sum(not otil_full_refresh(t,a.steps,a.otil_prefix,a.otil_refresh) for t in range(a.steps))
                        if c.step!=a.steps or c.otil_index_calls!=partial or c.calls-calls!=24*a.steps+partial:
                            raise RuntimeError("Unexpected OTIL collective count")
                    elif c.step!=a.steps or c.skipped-skipped!=len(c.reuse) or c.calls-calls!=24*a.steps-len(c.reuse):
                        raise RuntimeError("Unexpected layer reuse or collective count")
                part=dict(rank=rank,seconds=elapsed,output=bool(output),peak_allocated_bytes=torch.cuda.max_memory_allocated(),pipe_audit=stats)
                if a.method=='otil':
                    part['otil']=dict(kv_calls=c.calls-calls-c.otil_index_calls,index_calls=c.otil_index_calls,
                        kv_payload_bytes=c.otil_kv_bytes,index_payload_bytes=c.otil_index_bytes,
                        selected_blocks=c.otil_selected_blocks,eligible_blocks=c.otil_total_blocks)
                peers=[part]
                if a.world>1:
                    peers=[None]*a.world;dist.all_gather_object(peers,part)
                if sum(x['output'] for x in peers)!=1:raise RuntimeError("Expected exactly one decoded output")
                if transport:
                    n=len(policy['reuse'])
                    if any(sum(x['pipe_audit'].get(event,0) for x in peers)!=n for event in ('virtual_send','virtual_recv')):raise RuntimeError("Pipeline sender/receiver plan counts do not match")
                if not index:continue
                if output:
                    if image.size!=(1024,1024):raise RuntimeError("Invalid image geometry")
                    image.save(folder/f"{sample['sample_id']}.png")
                rows.append(dict(sample_id=sample['sample_id'],seed=sample['seed'],total_s=max(x['seconds'] for x in peers),ranks=peers));save_json(folder/'rows.json',rows)
                print("DONE",sample['sample_id'],rows[-1]['total_s'],flush=True)
        summary=dict(status='PASS',samples=len(rows),method=a.method,world=a.world,steps=a.steps,mean_seconds=statistics.mean(x['total_s'] for x in rows),median_seconds=statistics.median(x['total_s'] for x in rows),policy=policy)
        if a.method=='otil':summary['otil']=dict(update_fraction=a.fraction,prefix=a.otil_prefix,periodic=a.otil_refresh,tile_size=a.otil_tile_size,final_refresh=False)
        save_json(folder/'summary.json',summary)
        if a.world>1:dist.barrier()
    finally:
        if pp_mode:get_runtime_state().destroy_distributed_env()
        elif dist.is_initialized():dist.destroy_process_group()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--method',choices=['native','sync','memento','otil','pipefusion','pipe_memento'],required=True);p.add_argument('--world',type=int,required=True);p.add_argument('--samples',type=int,default=200);p.add_argument('--steps',type=int,choices=[20,28],default=20);p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16');p.add_argument('--policy',type=Path);p.add_argument('--fraction',type=float,default=.85);p.add_argument('--otil-prefix',type=int,default=5);p.add_argument('--otil-refresh',type=int,default=0);p.add_argument('--otil-tile-size',type=int,default=4)
    run(p.parse_args())
if __name__=='__main__':main()
