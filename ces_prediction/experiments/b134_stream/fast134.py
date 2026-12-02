"""Same three dilated convolution taps as one linear map; parameter names unchanged."""
import types
import torch
from torch.nn import functional as F

def step(self,x,cache):
    assert self.conv.kernel_size==(3,) and self.conv.groups==1 and self.conv.stride==(1,)
    z=F.gelu(self.norm(x)).unsqueeze(-1)
    if cache is None:cache=z.new_zeros((len(z),128,self.history))
    window=torch.cat((cache,z),dim=-1)
    taps=window[:,:,::self.dilation];assert taps.shape[-1]==3
    value=F.linear(taps.reshape(len(z),-1),self.conv.weight.reshape(self.conv.out_channels,-1),self.conv.bias)
    return x+self.dropout(F.gelu(value)),window[:,:,-self.history:]

def install(model):
    for block in model.blocks:block.step=types.MethodType(step,block)
    return model
