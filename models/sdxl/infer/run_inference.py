#!/usr/bin/env python3
"""New directed KV beta / matched DistriFusion / native SDXL baselines.

Matched reuse scan: one process per rank and cell, with optional beta KV
communication gating; no network downloads, compilation or CUDA graphs. Output quality is measured separately.
"""
import argparse
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['sdxl'],required=True)
    p.add_argument('--method',choices=['single','sync','distrifusion','otil','memento'],required=True)
    p.add_argument('--profile-only',action='store_true')
    p.add_argument('--sync-warmup',type=int,default=4)
    p.add_argument('--comm-checkpoint',type=int,choices=[8,16,30,60,120,240],default=60)
    p.add_argument('--split-cfg',action='store_true')
    p.add_argument('--cache-interval',type=int,default=3)
    p.add_argument('--cache-branch',type=int,default=0)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--fraction',type=float,default=.25)
    p.add_argument('--otil-refresh',type=int,default=0)
    p.add_argument('--otil-tile-size',type=int,default=8)
    p.add_argument('--beta-threshold',type=float,default=.6)
    p.add_argument('--pair-artifact-dir',type=Path)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--refresh-interval',type=int,default=10)
    p.add_argument('--score-mode',choices=['raw','eligible_percentile'],default='raw')
    p.add_argument('--directed-max-span',type=int,default=0)
    p.add_argument('--directed-large-mib',type=int,default=0)
    p.add_argument('--directed-single-copy',action='store_true')
    p.add_argument('--kv-backend',choices=['legacy_peer_p2p','matched_p2p','spatial_allgather'],default='matched_p2p')
    p.add_argument('--directed-packet-mib',type=int,choices=[0,32,128,512],default=0)
    p.add_argument('--steps',type=int)
    p.add_argument('--height',type=int);p.add_argument('--width',type=int)
    p.add_argument('--samples',type=int,default=4);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,choices=[1,4,8],default=4)
    p.add_argument('--master',default='127.0.0.1');p.add_argument('--port',type=int,default=46725)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--scheduler',choices=['native','ddim'],default='native')
    a=p.parse_args()
    if not 0<a.fraction<=1 or a.samples<1 or a.repeats<1:p.error('Invalid count/fraction')
    if (a.method in ('single','deepcache'))!=(a.world==1) or not 0<=a.rank<a.world:p.error('Invalid method/rank/world')
    if a.split_cfg and a.world==2 and a.method=='memento':p.error('No spatial KV gate exists in two-GPU CFG-only mode')
    if a.refresh_interval < 1:p.error('Invalid refresh interval')
    if a.method=='memento' and a.pair_artifact_dir is None:p.error('Require learned beta checkpoint')
    if a.method=='memento' and (a.model!='sdxl' or a.scheduler!='native' or a.steps not in (None,20)):p.error('SDXL beta requires the native 20-step scheduler')
    if a.model=='svd' and a.scheduler!='native':p.error('SVD extension preserves native Euler scheduler')
    a.steps=a.steps or (25 if a.model=='svd' else 20)
    a.height=a.height or (576 if a.model=='svd' else 1024 if a.model=='sdxl' else 512)
    a.width=a.width or (1024 if a.model in ('svd','sdxl') else 512)
    if a.world>1 and not a.split_cfg:p.error('Multi-GPU inference requires CFG split')
    if a.method=='memento' and a.world not in (4,8):p.error('Directed beta requires CFG plus spatial split')
    if a.height != 1024 or a.width!=a.height or (a.steps,a.scheduler,a.repeats)!=(20,'native',1) or a.cpu_threads < 1:p.error('Require square1024, Euler20, positive counts, one repeat')
    if a.method=='otil':
        if not 0<=a.sync_warmup<a.steps or a.otil_refresh<0 or a.otil_tile_size<1:p.error('Invalid OTIL prefix, interval or tile size')
    elif a.sync_warmup not in (-1,0,1,2,3,4) or a.otil_refresh!=0 or a.otil_tile_size!=8:p.error('Invalid warmup or OTIL-only parameter')
    if a.directed_max_span<0 or a.directed_large_mib<0:p.error('Negative packet limit')
    if bool(a.directed_max_span)!=bool(a.directed_large_mib):p.error('Set both packet limits together')
    if a.directed_max_span and (not a.directed_single_copy or not a.directed_packet_mib):p.error('Early flush requires single-copy packets')
    return a


def main():
    a=arguments();base=Path(__file__).resolve().parent
    from frozen_pair_policy import PairPolicy
    policy=PairPolicy(a.pair_artifact_dir, spatial=4 if a.world==8 else 2, threshold=a.beta_threshold, interval=a.refresh_interval, score=a.score_mode,warmup_steps=a.sync_warmup) if a.method=='memento' else None
    run=a.run_root;run.mkdir(parents=True,exist_ok=False)
    status={'status':'STARTING','arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}}
    def save(): (run/f'rank{a.rank}_status.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        os.environ.update(MASTER_ADDR=a.master,MASTER_PORT=str(a.port),RANK=str(a.rank),WORLD_SIZE=str(a.world),
            LOCAL_RANK='0',NCCL_IB_DISABLE=os.environ.get('NCCL_IB_DISABLE','1'),
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
        import torch
        from torch import distributed as dist
        import diffusers
        from diffusers import StableDiffusionPipeline,StableDiffusionXLPipeline,StableVideoDiffusionPipeline,DDIMScheduler
        from PIL import Image
        torch.set_num_threads(a.cpu_threads)
        from memento_runtime import probe_gpu
        probe_gpu();torch.cuda.set_device(0)
        cfg=manager=audit_group=None
        if a.world>1:
            dist.init_process_group('nccl',timeout=timedelta(minutes=6))
            from runtime import prepare_runtime,typed_manager_class
            provenance=prepare_runtime(base,run/'code');sys.path.insert(0,str(run/'code'))
            from distrifuser.utils import DistriConfig,PatchParallelismCommManager
            init=dist.init_process_group;dist.init_process_group=lambda *args,**kw:None
            try:cfg=DistriConfig(height=a.height,width=a.width,split_batch=a.split_cfg,warmup_steps=a.sync_warmup,
                comm_checkpoint=a.comm_checkpoint,mode='full_sync' if a.method=='sync' else 'corrected_async_gn',use_cuda_graph=False)
            finally:dist.init_process_group=init
            assert cfg.world_size==a.world and cfg.rank==a.rank
            cfg.zero_prefix=a.sync_warmup==-1
            cfg.spatial_axis='width' if a.model=='svd' else 'height'
            cfg.tile_size=a.otil_tile_size;cfg.fraction=a.fraction;cfg.final_sync=True
            cfg.otil_refresh=a.otil_refresh if a.method=='otil' else 0
            cfg.packet_bytes=0;cfg.packet_mode='layer60'
            cfg.kv_backend='p2p' if a.kv_backend=='legacy_peer_p2p' else a.kv_backend
            cfg.directed_packet_bytes=a.directed_packet_mib*1024*1024
            cfg.directed_single_copy=a.directed_single_copy
            cfg.directed_max_span=a.directed_max_span
            cfg.directed_large_bytes=a.directed_large_mib*1024*1024
            if a.method=='otil':
                from otil_transport import manager_class
                Manager=manager_class(PatchParallelismCommManager)
            else:
                from packet_support import packet_manager_class
                Manager=packet_manager_class(PatchParallelismCommManager,torch,dist)
            manager=typed_manager_class(Manager)(cfg)
            audit_group=dist.new_group(backend='gloo',timeout=timedelta(minutes=6))
            cfg.audit_group=audit_group
        models=dict(sd15='stable-diffusion-v1-5',sdxl='stable-diffusion-xl-base-1.0',svd='stable-video-diffusion-img2vid')
        model=a.model_dir
        fingerprint={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(base.glob('*.py'))}
        fingerprint['kv_backend']=a.kv_backend
        fingerprint['comm_checkpoint']=a.comm_checkpoint
        fingerprint['sync_warmup_steps']=a.sync_warmup
        fingerprint['inference_policy']=policy.audit if policy else None
        fingerprint['directed_packet_mib']=a.directed_packet_mib
        fingerprint['directed_single_copy']=a.directed_single_copy
        fingerprint['directed_max_span']=a.directed_max_span
        fingerprint['directed_large_mib']=a.directed_large_mib
        fingerprint['experiment']={'method':a.method,'split_cfg':a.split_cfg,'fraction':a.fraction,'threshold':a.beta_threshold,'refresh':a.refresh_interval,'samples':a.samples,'steps':a.steps,'height':a.height,'width':a.width,'scheduler':a.scheduler}
        if a.method=='otil':fingerprint['otil']=dict(update_fraction=a.fraction,prefix=a.sync_warmup+1,periodic=a.otil_refresh,tile_size=a.otil_tile_size,final_refresh=True)
        fingerprint['inputs'] = hashlib.sha256(a.inputs.read_bytes()).hexdigest()
        # Paths may differ across hosts; compare content and semantics only.
        fingerprint['beta'] = {k:v for k,v in policy.provenance.items() if not k.endswith('_path')} if policy else None
        fingerprint['model_configs']={f:hashlib.sha256((model/f).read_bytes()).hexdigest() for f in
            ('model_index.json','unet/config.json','scheduler/scheduler_config.json')}
        if a.world>1:
            members=[None]*a.world;dist.all_gather_object(members,fingerprint,group=audit_group)
            assert all(q==fingerprint for q in members),'Cross-rank source/model/input mismatch'
        (run/'source_hashes.json').write_text(json.dumps(fingerprint,indent=2))
        options=dict(torch_dtype=torch.float16,local_files_only=True,use_safetensors=True,variant='fp16')
        if a.model=='sd15':options.update(safety_checker=None,requires_safety_checker=False)
        elif a.model=='sdxl':options['add_watermarker']=False
        else:options['variant']='fp16'
        Pipeline={'sd15':StableDiffusionPipeline,'sdxl':StableDiffusionXLPipeline,'svd':StableVideoDiffusionPipeline}[a.model]
        pipe=Pipeline.from_pretrained(str(model),**options).to('cuda')
        pipe.set_progress_bar_config(disable=True)
        helper=None
        if a.method=='deepcache':
            import inspect
            from DeepCache import DeepCacheSDHelper
            helper=DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=a.cache_interval,cache_branch_id=a.cache_branch)
            helper.enable()
            status['deepcache']={'interval':a.cache_interval,'branch':a.cache_branch,
                'helper_sha256':hashlib.sha256(Path(inspect.getfile(DeepCacheSDHelper)).read_bytes()).hexdigest()}
        status['communication_environment']={k:v for k,v in os.environ.items() if k.startswith('NCCL_') or k=='CUDA_VISIBLE_DEVICES'}
        status['nccl_version']=torch.cuda.nccl.version()
        status['cpu_affinity']=sorted(os.sched_getaffinity(0))
        # Decode only: shared tiled VAE prevents high-resolution decode OOM.
        vae_tiled = a.model=='sdxl' and max(a.height,a.width)>1024
        if vae_tiled: pipe.enable_vae_tiling()
        if a.scheduler=='ddim':pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
        if a.world>1:
            from model_adapters import fp32_group_norm,lifecycle,make_svd_wrapper
            from distrifuser.models.distri_sdxl_unet_pp import DistriUNetPP
            from distrifuser.models.base_model import BaseModel
            from distrifuser.modules.base_module import BaseModule
            from distrifuser.modules.pp.attn import DistriSelfAttentionPP,DistriCrossAttentionPP
            from distrifuser.modules.pp.conv2d import DistriConv2dPP
            from distrifuser.modules.pp.groupnorm import DistriGroupNorm
            DistriGroupNorm.forward=fp32_group_norm
            Wrapper=DistriUNetPP if a.model!='svd' else make_svd_wrapper(BaseModel,BaseModule,
                DistriConv2dPP,DistriSelfAttentionPP,DistriCrossAttentionPP,DistriGroupNorm)
            lifecycle(Wrapper)
            if a.method=='memento':
                from directed_transport import install_directed_transport
                gate=install_directed_transport(DistriSelfAttentionPP,pipe.unet,cfg,policy,torch,dist)
            pipe.unet=Wrapper(pipe.unet,cfg);pipe.unet.set_comm_manager(manager)
            if cfg.zero_prefix:
                from zero_prefix import install_zero_prefix
                install_zero_prefix(pipe.unet,cfg,DistriSelfAttentionPP,DistriConv2dPP,torch,dist)
        from input_io import load_inputs
        rows=load_inputs(a.inputs)[:a.samples]
        assert len(rows)==a.samples, 'Input count differs'
        (run/'inputs.json').write_text(json.dumps([{k:v for k,v in row.items() if k!='image'} for row in rows],indent=2))
        if type(pipe.scheduler).__name__ != 'EulerDiscreteScheduler':
            raise ValueError('Model scheduler must match beta: EulerDiscreteScheduler')
        pipe.scheduler.set_timesteps(a.steps,device='cuda')
        timesteps=pipe.scheduler.timesteps.tolist()
        if policy and timesteps!=policy.timesteps:raise ValueError('Training/inference timesteps differ')
        if cfg:cfg.total_calls=len(timesteps)
        status.update(status='MODEL_READY',torch=torch.__version__,diffusers=diffusers.__version__,
            timesteps=timesteps,gpu=torch.cuda.get_device_name(),source=fingerprint,vae_tiled=vae_tiled)
        save()
        def drain():
            if manager:manager.clear();pipe.unet.synchronize()
        def release():
            # Standalone workers finish together, without an external controller file.
            if dist.is_initialized(): dist.barrier()
        def generate(row):
            if helper:
                helper.cached_output.clear();helper.start_timestep=None;helper.cur_timestep=0
            if manager:drain();pipe.unet.set_counter(0)
            generator=torch.Generator(device='cuda').manual_seed(row['seed'])
            kw=dict(height=a.height,width=a.width,num_inference_steps=a.steps,generator=generator,output_type='latent')
            if a.model=='svd':return pipe(image=row['image'],num_frames=14,decode_chunk_size=2,**kw).frames
            return pipe(prompt=row['prompt'],guidance_scale=5.0 if a.model=='sdxl' else 7.5,**kw).images
        if a.method=='memento':
            assert timesteps==gate.timesteps,'Beta timestep schedule mismatch'
            assert len([m for m in pipe.unet.modules() if hasattr(m,'pair_layer')])==70
        checks=[];records=[]
        with torch.inference_mode():
            # First traversal discovers registration geometry and is discarded.
            discovery_mode=cfg.mode if cfg is not None else None
            if cfg is not None and a.sync_warmup<=0:cfg.mode='full_sync'
            try:
                value=generate(rows[0]);drain();torch.cuda.synchronize()
            finally:
                if cfg is not None:cfg.mode=discovery_mode
            # Warm the common tiled VAE once; no separate quality generations.
            if a.rank==0:
                if pipe.vae.config.force_upcast:pipe.upcast_vae()
                warm_image=pipe.vae.decode(value.to(next(iter(pipe.vae.post_quant_conv.parameters())).dtype)/pipe.vae.config.scaling_factor,return_dict=False)[0]
                torch.cuda.synchronize();del warm_image
            del value
            if a.world>1:dist.barrier()
            # Separate untimed transport instrumentation, all data + metadata.
            counts={};original=dist.all_gather
            def counted(outputs,tensor,*args,**kw):
                key='async' if kw.get('async_op',False) else 'sync'
                item=counts.setdefault(key,dict(calls=0,local_input_bytes=0))
                item['calls']+=1;item['local_input_bytes']+=tensor.numel()*tensor.element_size()
                return original(outputs,tensor,*args,**kw)
            if manager:manager.reset_stats()
            if a.method=='memento':gate.reset_stats();gate.profiling=True
            try:
                dist.all_gather=counted;value=generate(rows[0]);drain();torch.cuda.synchronize();del value
            finally:
                dist.all_gather=original
                if a.method=='memento':gate.profiling=False
            transport=manager.stats() if manager else {}
            if a.method=='memento':
                transport['beta_gate']=gate.stats
                transport['kv_layer_bytes']=[gate.layer_metadata[i][0]*gate.layer_metadata[i][1] for i in range(70)]
            if a.profile_only:
                # The external Nsight wrapper records only this warmed generation.
                # NVTX marks blocking waits and CPU communication launch calls.
                def labeled(label,fn):
                    def call(*args,**kw):
                        torch.cuda.nvtx.range_push(label)
                        try:return fn(*args,**kw)
                        finally:torch.cuda.nvtx.range_pop()
                    return call
                dist.all_gather=labeled('COMM_ALL_GATHER',dist.all_gather)
                dist.batch_isend_irecv=labeled('COMM_BATCH_SEND_RECV',dist.batch_isend_irecv)
                import directed_transport,directed_packed_transport,directed_singlecopy_transport
                seen_wait_classes=set()
                for mod in [directed_transport,directed_packed_transport,directed_singlecopy_transport]:
                    for clsname in ['PendingKV','Packet']:
                        cls=getattr(mod,clsname,None)
                        if cls and cls not in seen_wait_classes and hasattr(cls,'wait'):
                            seen_wait_classes.add(cls);cls.wait=labeled('KV_WAIT_'+clsname,cls.wait)
                from multi_peer_transport import PendingPeers
                PendingPeers.wait=labeled('KV_WAIT_PendingPeers',PendingPeers.wait)
                directed_packed_transport.Packet.submit=labeled('KV_SUBMIT_LegacyPeer',directed_packed_transport.Packet.submit)
                directed_singlecopy_transport.SingleCopyPacket.add_send=labeled('KV_PACK_LegacyPeer',directed_singlecopy_transport.SingleCopyPacket.add_send)
                from spatial_group_transport import GroupPacket
                GroupPacket.wait=labeled('KV_WAIT_GroupPacket',GroupPacket.wait)
                GroupPacket.submit=labeled('KV_SUBMIT_GroupPacket',GroupPacket.submit)
                GroupPacket.add=labeled('KV_PACK_GroupPacket',GroupPacket.add)
                from packet_support import SegmentGather
                SegmentGather.wait=labeled('OTHER_SPATIAL_WAIT_COPY',SegmentGather.wait)
                for dtype,inner in manager.managers.items():
                    inner.communicate=labeled('OTHER_SPATIAL_SUBMIT_'+str(dtype),inner.communicate)
                pipe.unet.forward=labeled('UNET_STEP',pipe.unet.forward)
                DistriGroupNorm.forward=labeled('GROUPNORM_FWD',DistriGroupNorm.forward)
                DistriConv2dPP.forward=labeled('CONV2D_FWD',DistriConv2dPP.forward)
                dist.barrier();torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push('PROFILE_ENCODING_DENOISE_DRAIN')
                begin=time.perf_counter();value=generate(rows[0]);drain();torch.cuda.synchronize()
                measured=time.perf_counter()-begin
                torch.cuda.nvtx.range_pop();torch.cuda.cudart().cudaProfilerStop()
                finite=bool(torch.isfinite(value).all().item())
                assert finite
                if a.rank==0:
                    cpu=value.cpu();torch.save(cpu,run/'profile_latent.pt')
                    assert a.reference is not None
                    reference=torch.load(a.reference/(rows[0]['sample_id']+'.pt'),weights_only=True)
                    assert torch.equal(cpu,reference),'Profile latent differs from speed reference'
                status.update(status='PASS_PROFILE',profile_seconds=measured,profile_scope='One warmed row0 encoding+denoise+drain; Nsight instrumentation, not speed result',
                              collectives=counts,transport=transport,finite=finite,profile_reference_bitwise_equal=(a.rank==0))
                save();release();dist.destroy_process_group(audit_group);dist.destroy_process_group();return
            # VAE was upcast and warmed before instrumentation, outside timings.
            for repeat in range(a.repeats):
                for row in rows:
                    probe_gpu(allow_own=True);drain()
                    if a.world>1:dist.barrier()
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter();value=generate(row);drain();torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    pipeline_elapsed=elapsed
                    if a.rank==0:
                        image=pipe.vae.decode(value.to(next(iter(pipe.vae.post_quant_conv.parameters())).dtype)/pipe.vae.config.scaling_factor,return_dict=False)[0]
                        torch.cuda.synchronize();pipeline_elapsed=time.perf_counter()-start
                        assert torch.isfinite(image).all().item(),'Nonfinite timed decoded image'
                    record=dict(rank=a.rank,seconds=elapsed,pipeline_seconds=pipeline_elapsed,finite=bool(torch.isfinite(value).all().item()),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                    members=[record]
                    if a.world>1:members=[None]*a.world;dist.all_gather_object(members,record,group=audit_group)
                    assert all(q['finite'] for q in members)
                    records.append(dict(repeat=repeat,sample_id=row['sample_id'],seed=row['seed'],seconds=max(q['seconds'] for q in members),pipeline_seconds=max(q['pipeline_seconds'] for q in members),ranks=members))
                    # Save this exact timed generation after both timer end points.
                    if a.rank==0:
                        cpu=value.cpu();torch.save(cpu,run/f"{row['sample_id']}.pt")
                        check=dict(sample_id=row['sample_id'],seed=row['seed'],shape=list(cpu.shape),latent_sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest())
                        is_control=((a.method=='otil' and a.fraction==1) or (a.method=='memento' and a.beta_threshold<0) or (a.method=='deepcache' and a.cache_interval==1))
                        if a.reference is not None:
                            assert a.reference is not None
                            reference=torch.load(a.reference/f"{row['sample_id']}.pt",weights_only=True)
                            check['latent_bitwise_equal']=torch.equal(cpu,reference)
                            assert check['latent_bitwise_equal'],'Full payload differs from matched reference'
                        checks.append(check)
                        pipe.image_processor.postprocess(image,output_type='pil')[0].save(run/f"{row['sample_id']}.png")
                        del image,cpu
                    status.update(status='TIMING',records=records,checks=checks);save()
                    del value
        status.update(status='PASS_NUMERICS',quality_claim=False,quality_metrics='not evaluated by inference runner',beta_training_resolution=policy.provenance.get('training_resolution') if policy else None,eval_resolution=a.height,checks=checks,records=records,
            median_pipeline_seconds=statistics.median(q['pipeline_seconds'] for q in records),
            mean_seconds=statistics.mean(q['seconds'] for q in records),
            median_seconds=statistics.median(q['seconds'] for q in records),collectives=counts,transport=transport,
            pipeline_timer='encoding+denoising+drain+rank0 VAE decode; excludes CPU image postprocessing, saving, warmup and load',
            timer='prompt/image encoding + denoising + required communication drain; GPU synchronized; excludes VAE decoding, output I/O, loading and warmup',
            implementation='matched directional cache updates; shared spatial-group frames versus legacy peer frames; backend='+a.kv_backend+'; NET/Socket',
            split_cfg=a.split_cfg,spatial_world=(cfg.n_device_per_batch if cfg else 1),
            fp32_gn=a.world>1 and cfg.n_device_per_batch>1,final_sync=a.world>1,cuda_graph=False)
        if cfg is not None and cfg.zero_prefix:status['zero_prefix_audit']=cfg.zero_prefix_generations
        save();print('INFERENCE_PASS',a.model,a.method,a.world,status['median_seconds'],flush=True)
        # Keep every CUDA context alive until the controller sees all final records.
        # This avoids treating stale utilization after a fast rank exit as new work.
        release()
        if a.world>1:
            dist.destroy_process_group(audit_group)
            dist.destroy_process_group()
    except Exception as exc:
        status.update(status='FAILED',error=str(exc),traceback=traceback.format_exc());save();traceback.print_exc();sys.exit(1)


if __name__=='__main__':main()
