from common import *
import torch
import torch.distributed as dist


def load_spatial(world):
    from xfuser import xFuserArgs,xFuserSanaPipeline
    from xfuser.core.distributed import get_sp_group,get_classifier_free_guidance_rank
    from yunchang.kernels import AttnType
    if not hasattr(AttnType,'TORCH'):setattr(AttnType,'TORCH',AttnType.TORCH_FLASH)
    args=xFuserArgs(model=str(MODEL),height=1024,width=1024,prompt=samples()[0]['prompt'],
        negative_prompt='',num_inference_steps=20,seed=233,warmup_steps=1,output_type='latent',
        use_cfg_parallel=True,data_parallel_degree=1,ulysses_degree=2 if world==4 else 1,
        ring_degree=1 if world==4 else 4,pipefusion_parallel_degree=1,num_pipeline_patch=1,
        tensor_parallel_degree=1,use_parallel_vae=False,use_torch_compile=False)
    ec,ic=args.create_config();ec.runtime_config.dtype=torch.bfloat16
    pipe=xFuserSanaPipeline.from_pretrained(str(MODEL),engine_config=ec,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
    pipe.vae.to(torch.bfloat16);pipe.text_encoder.to(torch.bfloat16)
    pipe.module.set_progress_bar_config(disable=True)
    transformer=pipe.module.transformer;transformer.requires_grad_(False)
    group=get_sp_group().device_group;p=dist.get_world_size(group);dest=dist.get_rank(group)
    cfg=get_classifier_free_guidance_rank();assert p==world//2
    from linear_transport import Controller
    controller=Controller(transformer,group,cfg,dest,p)
    pipe.prepare_run(ic,steps=3,sync_steps=1)
    controller.reset()
    return pipe,controller


def inference(pipe,sample,output='pil'):
    return pipe(prompt=sample['prompt'],negative_prompt='',height=1024,width=1024,
        guidance_scale=4.5,num_inference_steps=20,use_resolution_binning=False,
        output_type=output,generator=torch.Generator(device='cuda').manual_seed(sample['seed']))


def load_native():
    from diffusers import SanaPipeline
    pipe=SanaPipeline.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
    pipe.vae.to(torch.bfloat16);pipe.text_encoder.to(torch.bfloat16);pipe.set_progress_bar_config(disable=True)
    return pipe
