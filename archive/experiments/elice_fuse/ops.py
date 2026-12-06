"""Compile deterministic normalization/GELU only; keep native dropout/RNG."""
import os
from pathlib import Path
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(Path(__file__).resolve().parents[3]/'data/.elice_fuse/inductor'))
os.environ.setdefault('TRITON_CACHE_DIR',str(Path(__file__).resolve().parents[3]/'data/.elice_fuse/triton'))
import types
import torch
from torch.nn import functional as F


def norm_gelu(x,weight,bias,eps):
    return F.gelu(F.layer_norm(x,(x.shape[-1],),weight,bias,eps))


COMPILED=None


def step(self,x,cache):
    z=COMPILED(x,self.norm.weight,self.norm.bias,self.norm.eps).unsqueeze(-1)
    if cache is None:cache=z.new_zeros((len(z),128,self.history))
    window=torch.cat((cache,z),dim=-1);taps=window[:,:,::self.dilation]
    assert taps.shape[-1]==3
    value=F.linear(taps.reshape(len(z),-1),self.conv.weight.reshape(self.conv.out_channels,-1),self.conv.bias)
    return x+self.dropout(F.gelu(value)),window[:,:,-self.history:]


def install(models):
    global COMPILED
    if COMPILED is None:
        torch._inductor.config.compile_threads=1
        COMPILED=torch.compile(norm_gelu,fullgraph=True,dynamic=True,options={'max_autotune':False,'triton.cudagraphs':False})
    for model in models.values():
        for block in model.blocks:block.step=types.MethodType(step,block)
