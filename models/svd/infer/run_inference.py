#!/usr/bin/env python3
"""SVD directional KV reuse, DistriFusion and independent OTIL.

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
    p.add_argument('--model',choices=['svd'],required=True)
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
    p.add_argument('--target-reuse',type=float)
    p.add_argument('--pair-artifact-dir',type=Path,help='Completed model/layout-specific beta artifact')
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--refresh-interval',type=int,default=10)
    p.add_argument('--score-mode',choices=['raw','eligible_percentile'],default='raw')
    p.add_argument('--directed-max-span',type=int,default=0)
    p.add_argument('--directed-large-mib',type=int,default=0)
    p.add_argument('--directed-single-copy',action='store_true')
    p.add_argument('--kv-backend',choices=['legacy_peer_p2p','matched_p2p','spatial_allgather'],default='matched_p2p')
    p.add_argument('--directed-packet-mib',type=int,choices=[0,32,128,512],default=0)
    p.add_argument('--steps',type=int)
    p.add_argument('--height',type=int);p.add_argument('--width',type=int)
    p.add_argument('--sample-indices',help='Ascending original training indices for later refinement; no new inputs')
    p.add_argument('--samples',type=int,default=50);p.add_argument('--offset',type=int,default=0);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,choices=[1,4,8],default=1)
    p.add_argument('--master',default='127.0.0.1');p.add_argument('--port',type=int,default=46725)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--capture-native',action='store_true')
    p.add_argument('--verify-native-unet',type=Path)
    p.add_argument('--resume-source',type=Path)
    p.add_argument('--resume-limit',type=int)
    p.add_argument('--scheduler',choices=['native','ddim'],default='native')
    a=p.parse_args()
    if not 0<a.fraction<=1 or a.samples<1 or a.repeats<1:p.error('Invalid count/fraction')
    if (a.method in ('single','deepcache'))!=(a.world==1) or not 0<=a.rank<a.world:p.error('Invalid method/rank/world')
    if a.split_cfg and a.world==2 and a.method=='memento':p.error('No spatial KV gate exists in two-GPU CFG-only mode')
    if a.refresh_interval < 1:p.error('Invalid refresh interval')
    if a.method=='memento' and a.pair_artifact_dir is None:p.error('Require learned beta checkpoint')
    if a.scheduler!='native' or a.steps not in (None,25):p.error('SVD requires its native Euler25 schedule')
    if a.model=='svd' and a.scheduler!='native':p.error('SVD extension preserves native Euler scheduler')
    a.steps=a.steps or 25
    a.height=a.height or 576
    a.width=a.width or 1024
    if a.world>1 and not a.split_cfg:p.error('Multi-GPU inference requires CFG split')
    if a.method=='memento' and a.world not in (4,8):p.error('Directed beta requires CFG plus spatial split')
    if a.height!=576 or a.width!=1024 or a.offset<0 or a.samples<1 or a.repeats not in (1,3):p.error('Require 576x1024, Euler25, valid sample slice, one or three repeats')
    if a.sample_indices is not None:
        try:a.sample_indices=[int(x) for x in a.sample_indices.split(',')]
        except ValueError:p.error('Sample indices must be integers')
        if a.offset!=0 or len(a.sample_indices)!=a.samples or a.sample_indices!=sorted(set(a.sample_indices)) or any(i<0 for i in a.sample_indices):p.error('Use unique ascending original training indices, exact sample count, offset0')
    if (a.resume_source is None)!=(a.resume_limit is None):p.error('Resume requires an explicit guard-vetted generation watermark')
    if a.resume_limit is not None and not 0<=a.resume_limit<=a.samples*a.repeats:p.error('Invalid resume watermark')
    if a.target_reuse is not None and (a.method!='memento' or not 0<a.target_reuse<1):p.error('Calibration only for active Memento')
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
    policy=PairPolicy(a.pair_artifact_dir, model=a.model, spatial=(a.world//2 if a.world>1 else 2), threshold=a.beta_threshold, interval=a.refresh_interval, score=a.score_mode,warmup_steps=a.sync_warmup) if a.method=='memento' else None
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
        from diffusers import StableVideoDiffusionPipeline,EulerDiscreteScheduler
        from diffusers.pipelines.stable_video_diffusion.pipeline_stable_video_diffusion import tensor2vid
        from PIL import Image
        from memento_runtime import cpu_affinity,probe_gpu,read_manifest
        status['affinity_audit']=cpu_affinity()
        torch.set_num_threads(8)
        probe_gpu();torch.cuda.set_device(0)
        cfg=manager=None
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
            cfg.expected_kv_layers=16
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
        fingerprint['experiment']={'method':a.method,'model':a.model,'world':a.world,'min_guidance':1,'max_guidance':3,'frames':14,'dtype':'float16','repeats':a.repeats,'split_cfg':a.split_cfg,'fraction':a.fraction,'threshold':a.beta_threshold,'refresh':a.refresh_interval,'samples':a.samples,'steps':a.steps,'height':a.height,'width':a.width,'scheduler':a.scheduler}
        if a.method=='otil':fingerprint['otil']=dict(update_fraction=a.fraction,prefix=a.sync_warmup+1,periodic=a.otil_refresh,tile_size=a.otil_tile_size,final_refresh=True)
        fingerprint['beta']=policy.provenance if policy else None
        fingerprint['eval_manifest']=hashlib.sha256(a.inputs.read_bytes()).hexdigest()
        fingerprint['input_slice']={'offset':a.offset,'samples':a.samples,'indices':a.sample_indices}
        fingerprint['model_configs']={f:hashlib.sha256((model/f).read_bytes()).hexdigest() for f in
            ('model_index.json','unet/config.json','scheduler/scheduler_config.json')}
        if a.world>1:
            members=[None]*a.world;dist.all_gather_object(members,fingerprint)
            assert all(q==fingerprint for q in members),'Cross-rank source/model/input mismatch'
        (run/'source_hashes.json').write_text(json.dumps(fingerprint,indent=2))
        options=dict(torch_dtype=torch.float16,local_files_only=True,use_safetensors=True,variant='fp16')
        if a.model in ('sd15','sd21'):options.update(safety_checker=None,requires_safety_checker=False)
        elif a.model=='sdxl':options['add_watermarker']=False
        else:options['variant']='fp16'
        Pipeline=StableVideoDiffusionPipeline
        pipe=Pipeline.from_pretrained(str(model),**options).to('cuda')
        pipe.set_progress_bar_config(disable=True)
        # Diffusers 0.24 SVD temporal FF chunking calls ff instead of ff_in.
        assert all(getattr(m, '_chunk_size', None) is None for m in pipe.unet.modules())
        fingerprint['svd_unet_forward_chunking'] = False
        fingerprint['svd_decode_chunk_size'] = 1
        from diffusers.models import attention as attention_module
        fingerprint['diffusers_attention_sha256'] = hashlib.sha256(Path(attention_module.__file__).read_bytes()).hexdigest()
        if a.world > 1:
            peers = [None] * a.world
            dist.all_gather_object(peers, fingerprint)
            assert all(peer == fingerprint for peer in peers), 'Post-load fingerprint mismatch'
        (run/'source_hashes.json').write_text(json.dumps(fingerprint,indent=2))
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
        pipe.scheduler=EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        if policy:assert pipe.scheduler.config.prediction_type==policy.metadata['scheduler_config']['prediction_type']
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
        all_rows=read_manifest(a.inputs,video=True)
        indices=a.sample_indices if a.sample_indices is not None else list(range(a.offset,a.offset+a.samples))
        if any(i>=len(all_rows) for i in indices):raise ValueError('Insufficient evaluation inputs')
        rows=[all_rows[i] for i in indices]
        image_cache={}
        for row in rows:
            data=[Path(row['image']).read_bytes() if a.rank==0 else None]
            if a.world>1:dist.broadcast_object_list(data,src=0)
            row['image_sha256']=hashlib.sha256(data[0]).hexdigest()
            image_cache[row['sample_id']]=Image.open(io.BytesIO(data[0])).convert('RGB')
        (run/'inputs.json').write_text(json.dumps(rows,indent=2))
        pipe.scheduler.set_timesteps(a.steps,device='cuda')
        timesteps=pipe.scheduler.timesteps.tolist()
        if policy and timesteps!=policy.timesteps:raise ValueError('Actual Euler25 schedule differs from trained beta')
        assert len(timesteps)==25
        if cfg:cfg.total_calls=len(timesteps)
        status.update(status='MODEL_READY',torch=torch.__version__,diffusers=diffusers.__version__,
            timesteps=timesteps,gpu=torch.cuda.get_device_name(),source=fingerprint,vae_tiled=vae_tiled)
        save()
        def drain():
            if manager:manager.clear();pipe.unet.synchronize()
        def release():
            deadline=time.monotonic()+90
            while not (run.parent/'release_workers.json').exists():
                if time.monotonic()>deadline:raise RuntimeError('Controller did not release completed worker')
                time.sleep(.1)
        def generate(row):
            if helper:
                helper.cached_output.clear();helper.start_timestep=None;helper.cur_timestep=0
            if manager:drain();pipe.unet.set_counter(0)
            generator=torch.Generator(device='cuda').manual_seed(row['seed'])
            kw=dict(height=a.height,width=a.width,num_inference_steps=a.steps,generator=generator,output_type='latent')
            if a.model=='svd':return pipe(image=image_cache[row['sample_id']],num_frames=14,decode_chunk_size=1,min_guidance_scale=1.,max_guidance_scale=3.,fps=7,motion_bucket_id=127,noise_aug_strength=.02,**kw).frames
            return pipe(prompt=row['prompt'],guidance_scale=5.0,**kw).images
        if a.method=='memento':
            assert timesteps==gate.timesteps,'Beta timestep schedule mismatch'
            assert len([m for m in pipe.unet.modules() if hasattr(m,'pair_layer')])==16
        checks=[];records=[]
        with torch.inference_mode():
            # First traversal discovers registration geometry and is discarded.
            discovery_mode=cfg.mode if cfg is not None else None
            if cfg is not None and a.sync_warmup<=0:cfg.mode='full_sync'
            try:
                value=generate(rows[0]);drain();torch.cuda.synchronize()
            finally:
                if cfg is not None:cfg.mode=discovery_mode
            # Freeze the threshold from observed per-layer payload bytes before measured transport.
            if a.method=='memento' and a.target_reuse is not None:
                layer_bytes=[gate.layer_metadata[i][0]*gate.layer_metadata[i][1] for i in range(16)]
                gathered=[None]*a.world;dist.all_gather_object(gathered,layer_bytes)
                assert all(q==layer_bytes for q in gathered),'Per-rank measured KV geometry differs'
                policy.calibrate(layer_bytes,a.target_reuse)
                if hasattr(gate,'plans'):gate.plans.clear()
                fingerprint['inference_policy']=dict(policy.audit)
                members=[None]*a.world;dist.all_gather_object(members,policy.audit)
                assert all(q==policy.audit for q in members),'Calibrated policies differ'
                (run/'source_hashes.json').write_text(json.dumps(fingerprint,indent=2))
            # Warm the common tiled VAE once; no separate quality generations.
            if a.rank==0:
                # Preserve StableDiffusionPipeline native VAE dtype for both models.
                warm_image=pipe.decode_latents(value,num_frames=14,decode_chunk_size=1)
                torch.cuda.synchronize();del warm_image
            del value
            if a.world>1:dist.barrier()
            counts = {}
            transport = {}
            assert a.method in ('single','sync','distrifusion','memento','otil') and not a.profile_only
            if a.method=='memento':
                # Separate untimed transport instrumentation, all data + metadata.
                counts={};original=dist.all_gather
                def counted(outputs,tensor,*args,**kw):
                    key='async' if kw.get('async_op',False) else 'sync'
                    item=counts.setdefault(key,dict(calls=0,local_input_bytes=0))
                    item['calls']+=1;item['local_input_bytes']+=tensor.numel()*tensor.element_size()
                    # Direct self-attention KV gathers have B x tokens x 2C shape;
                    # GN moments, conv halos, CFG assembly and flat async frames do not.
                    group=kw.get('group',args[0] if args else None)
                    if a.method=='memento' and tensor.ndim==3 and group is cfg.batch_group:
                        assert not kw.get('async_op',False),'Unexpected direct async KV gather'
                        full=counts.setdefault('synchronous_kv',dict(calls=0,local_input_bytes=0,logical_remote_bytes=0))
                        full['calls']+=1;full['local_input_bytes']+=tensor.numel()*tensor.element_size()
                        full['logical_remote_bytes']+=tensor.numel()*tensor.element_size()*(cfg.n_device_per_batch-1)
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
                    transport['kv_layer_bytes']=[gate.layer_metadata[i][0]*gate.layer_metadata[i][1] for i in range(16)]
                    synchronous=counts.get('synchronous_kv',dict(calls=0,logical_remote_bytes=0))
                    expected_sync_calls=16*(max(a.sync_warmup+1,0)+1)
                    assert synchronous['calls']==expected_sync_calls,'Warmup/final KV gather count differs'
                    own=dict(rank=a.rank,synchronous_remote_bytes=synchronous['logical_remote_bytes'],eligible_async_remote_bytes=gate.stats['eligible_send_bytes'],actual_async_remote_bytes=gate.stats['sent_bytes'])
                    audits=[None]*a.world;dist.all_gather_object(audits,own)
                    total_sync=sum(q['synchronous_remote_bytes'] for q in audits)
                    total_eligible=sum(q['eligible_async_remote_bytes'] for q in audits)
                    total_sent=sum(q['actual_async_remote_bytes'] for q in audits)
                    baseline=total_sync+total_eligible;skipped=total_eligible-total_sent
                    assert baseline>0 and 0<=skipped<=total_eligible
                    status['kv_byte_audit']=dict(per_rank=audits,synchronous_remote_bytes=total_sync,eligible_async_remote_bytes=total_eligible,actual_async_remote_bytes=total_sent,skipped_remote_bytes=skipped,matched_full_refresh_remote_bytes=baseline,actual_total_remote_bytes=total_sync+total_sent,eligible_reuse_fraction=skipped/total_eligible if total_eligible else 0.,full_generation_reuse_fraction=skipped/baseline,scope='Untimed first-row instrumentation of logical directed remote KV payload; same-prefix full-refresh baseline includes warmup and final gathers. Initial local bootstrap is shared by prefix0 Memento and is not counted as beta reuse. Not physical NCCL/network bytes.')
                transport=json.loads(json.dumps(transport,allow_nan=False))
            # Untimed native25-step prediction control, never included in speed records.
            if a.capture_native or a.verify_native_unet is not None:
                if a.capture_native:assert a.method=='single'
                if a.verify_native_unet is not None:assert a.method=='sync'
                predicted=[];errors=[];maes=[];tile_maes=[];input_receipts=[]
                native=None if a.verify_native_unet is None else torch.load(a.verify_native_unet,weights_only=True)
                def inspect_native(module,args,kwargs,out):
                    result=out[0] if isinstance(out,tuple) else out.sample
                    seen = len(predicted) if a.capture_native else len(errors)
                    if seen == 0:
                        sample = args[0] if args else kwargs['sample']
                        input_receipts.append(hashlib.sha256(sample.detach().contiguous().cpu().numpy().tobytes()).hexdigest())
                    if a.capture_native:predicted.append(result.detach().cpu())
                    else:
                        ref=native[len(errors)].to(result.device)
                        diff=(result.float()-ref.float()).abs()
                        error=diff.max().item()
                        maes.append(diff.mean().item())
                        tile_maes.append([tile.mean().item() for tile in diff.chunk(4, dim=-1)])
                        errors.append(error)
                        assert 0 <= error < float('inf'), ('Nonfinite native control error', len(errors), error)
                hook=pipe.unet.register_forward_hook(inspect_native, with_kwargs=True)
                try:probe=generate(rows[0]);drain();torch.cuda.synchronize();del probe
                finally:hook.remove()
                status['native_probe_step0_input_sha256']=input_receipts[0]
                if a.capture_native:
                    assert len(predicted)==25 and all(v.shape==(2,14,4,72,128) and v.dtype==torch.float16 for v in predicted)
                    torch.save(torch.stack(predicted),run/'native_control_predictions.pt')
                    status['native_control_predictions_sha256']=hashlib.sha256((run/'native_control_predictions.pt').read_bytes()).hexdigest()
                else:
                    assert len(errors)==25
                    status['native_unet_control']=dict(max_abs_errors=errors,mean_abs_errors=maes,width_quarter_mean_abs_errors=tile_maes,tolerance=.05,reference_sha256=hashlib.sha256(a.verify_native_unet.read_bytes()).hexdigest(),status='PASS' if max(errors)<=.05 else 'EXCEEDS_NATIVE_TOLERANCE')
                save()
            # Recover only the highest contiguous, source-bound all-rank prefix.
            # Model discovery/warmup/instrumentation above are always discarded.
            from sample_commit import inspect as inspect_commits, common_prefix, restore, key_for, local_receipt, combine, atomic_json
            completed_keys=set()
            if a.resume_source is not None:
                available=inspect_commits(a.resume_source,fingerprint,rows,a.repeats,a.world,a.rank)
                all_available=[available]
                if a.world>1:
                    all_available=[None]*a.world;dist.all_gather_object(all_available,available)
                keys=common_prefix(all_available,rows,a.repeats)[:a.resume_limit]
                records,checks=restore(a.resume_source,run,keys,fingerprint,rows,a.repeats,a.world,a.rank)
                if a.rank!=0:checks=[]
                completed_keys=set(keys)
                status.update(resumed_committed_generations=len(keys),resume_source=str(a.resume_source));save()
            # Native-dtype VAE was warmed before instrumentation, outside timings.
            for repeat in range(a.repeats):
                for row in rows:
                    if key_for(row,repeat,a.repeats) in completed_keys:continue
                    probe_gpu(allow_own=True);drain()
                    if a.world>1:dist.barrier()
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter();value=generate(row);drain();torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    pipeline_elapsed=elapsed
                    if a.rank==0:
                        image=pipe.decode_latents(value,num_frames=14,decode_chunk_size=1)
                        torch.cuda.synchronize();pipeline_elapsed=time.perf_counter()-start
                        assert torch.isfinite(image).all().item(),'Nonfinite timed decoded image'
                    record=dict(rank=a.rank,seconds=elapsed,pipeline_seconds=pipeline_elapsed,finite=bool(torch.isfinite(value).all().item()),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                    members=[record]
                    if a.world>1:members=[None]*a.world;dist.all_gather_object(members,record)
                    assert all(q['finite'] for q in members)
                    records.append(dict(repeat=repeat,sample_id=row['sample_id'],seed=row['seed'],seconds=max(q['seconds'] for q in members),pipeline_seconds=max(q['pipeline_seconds'] for q in members),ranks=members))
                    # Save this exact timed generation after both timer end points.
                    if a.rank==0:
                        cpu=value.cpu();assert cpu.shape==(1,14,4,72,128) and cpu.dtype==torch.float16;stem=row['sample_id'] if a.repeats==1 else row['sample_id']+f'_repeat{repeat}'
                        torch.save(cpu,run/f'{stem}.pt')
                        check=dict(sample_id=row['sample_id'],seed=row['seed'],shape=list(cpu.shape),latent_sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest())
                        is_control=((a.method=='otil' and a.fraction==1) or (a.method=='memento' and a.beta_threshold<0) or (a.method=='deepcache' and a.cache_interval==1))
                        if a.reference is not None:
                            assert a.reference is not None
                            reference=torch.load(a.reference/f"{row['sample_id']}.pt",weights_only=True)
                            check['latent_bitwise_equal']=torch.equal(cpu,reference)
                            assert check['latent_bitwise_equal'],'Full payload differs from matched reference'
                        checks.append(check)
                        frames=tensor2vid(image,pipe.image_processor,output_type='pil')[0]
                        assert len(frames)==14 and all(im.size==(1024,576) for im in frames)
                        frames[0].save(run/f'{stem}.png')
                        for f,im in enumerate(frames):im.save(run/f'{stem}_frame{f:02d}.png')
                        check['frame_files']=[f'{stem}_frame{f:02d}.png' for f in range(14)]
                        del frames
                        del image,cpu
                    status.update(status='TIMING',records=records,checks=checks);save()
                    if a.world>1:dist.barrier()
                    # Every rank publishes exactly the same immutable generation commit.
                    receipt=local_receipt(run,fingerprint,row,repeat,a.repeats,a.rank,records[-1],checks[-1] if a.rank==0 else None)
                    receipts=[receipt]
                    if a.world>1:
                        receipts=[None]*a.world;dist.all_gather_object(receipts,receipt)
                    common=combine(receipts,a.world)
                    atomic_json(run/'commits'/(common['key']+'.json'),common)
                    if a.world>1:dist.barrier()
                    del value
        status.update(status='PASS_NUMERICS',quality_claim=False,quality_metrics='independent CPU metrics pending',beta_training_resolution=a.height,eval_resolution=a.height,checks=checks,records=records,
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
        if a.world>1:dist.destroy_process_group()
    except Exception as exc:
        status.update(status='FAILED',error=str(exc),traceback=traceback.format_exc());save();traceback.print_exc();sys.exit(1)


if __name__=='__main__':main()
