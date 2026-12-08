"""Scalar literature adaptation, explicitly not original RTCAKENN."""
import numpy as np
import torch
from torch import nn


def hidden(widths):
    layers=[]
    for a,b in zip(widths,widths[1:]):layers.extend((nn.BatchNorm1d(a),nn.Linear(a,b),nn.ReLU()))
    return nn.Sequential(*layers)


class RTstyle(nn.Module):
    def __init__(self,bes_only):
        super().__init__();self.bes_only=bes_only
        self.bes=hidden([9,16,8,4]);self.ecei=hidden([4,32,16,8])
        self.latent=hidden([14,128,128]);self.output=nn.Linear(128,1)

    def forward(self,x,lengths):
        current=x[torch.arange(len(x),device=x.device),lengths-1]
        bes=current[:,:9];ecei=current[:,9:13]
        if self.bes_only:ecei=torch.zeros_like(ecei)
        z=torch.cat((self.bes(bes),self.ecei(ecei),current[:,13:15]),1)
        return self.output(self.latent(z)).squeeze(-1)


def create(arm,seed,config,widths):
    assert arm in ('RT_BES','RT_BE')
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    return RTstyle(arm=='RT_BES')


def mask_modality(x,arm):return x
def count(model):return sum(p.numel() for p in model.parameters())


def numpy_forward(model,current):
    def layers(x,seq):
        x=np.asarray(x,np.float64)
        for layer in seq:
            def a(t):return t.detach().cpu().numpy().astype(np.float64)
            if isinstance(layer,nn.BatchNorm1d):
                assert not layer.training
                x=(x-a(layer.running_mean))/np.sqrt(a(layer.running_var)+layer.eps)*a(layer.weight)+a(layer.bias)
            elif isinstance(layer,nn.Linear):x=x@a(layer.weight).T+a(layer.bias)
            elif isinstance(layer,nn.ReLU):x=np.maximum(x,0)
            else:raise TypeError(type(layer))
        return x
    ecei=np.zeros_like(current[:,9:13]) if model.bes_only else current[:,9:13]
    z=np.concatenate((layers(current[:,:9],model.bes),layers(ecei,model.ecei),current[:,13:15]),1)
    return layers(layers(z,model.latent),[model.output])[:,0]
