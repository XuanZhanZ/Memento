from common import *
from datetime import timedelta
import torch
import torch.distributed as dist

def load_native():
    from diffusers import PixArtAlphaPipeline
    pipe=PixArtAlphaPipeline.from_pretrained(str(MODEL),torch_dtype=torch.float16,local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    return pipe

def load_spatial(world):
    dist.init_process_group('nccl',timeout=timedelta(seconds=300))
    pipe=load_native();pipe.transformer.requires_grad_(False)
    from spatial_transport import Controller
    return pipe,Controller(pipe.transformer,world)

def inference(pipe,sample,output='pil'):
    return pipe(prompt=sample['prompt'],negative_prompt='',height=1024,width=1024,
        guidance_scale=5.,num_inference_steps=20,use_resolution_binning=False,
        output_type=output,generator=torch.Generator(device='cuda').manual_seed(sample['seed']))
