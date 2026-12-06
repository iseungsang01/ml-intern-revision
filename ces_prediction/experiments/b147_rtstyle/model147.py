"""Literature-inspired scalar adaptation, not original RTCAKENN code."""
import numpy as np
import torch
from torch import nn


def hidden(widths):
    layers=[]
    for a,b in zip(widths,widths[1:]):
        layers.extend((nn.BatchNorm1d(a),nn.Linear(a,b),nn.ReLU()))
    return nn.Sequential(*layers)


class RTstyle(nn.Module):
    def __init__(self):
        super().__init__()
        self.bes=hidden([9,16,8,4]);self.ecei=hidden([4,32,16,8])
        self.latent=hidden([13,128,128]);self.output=nn.Linear(128,1)

    def forward(self,x):
        assert x.ndim==2 and x.shape[1]==14
        z=torch.cat((self.bes(x[:,:9]),self.ecei(x[:,9:13]),x[:,13:14]),1)
        return self.output(self.latent(z))[:,0]


def numpy_layers(x,seq):
    x=np.asarray(x,dtype=np.float64)
    for layer in seq:
        if isinstance(layer,nn.BatchNorm1d):
            assert not layer.training
            a=layer.running_mean.detach().cpu().numpy().astype('float64')
            v=layer.running_var.detach().cpu().numpy().astype('float64')
            w=layer.weight.detach().cpu().numpy().astype('float64')
            b=layer.bias.detach().cpu().numpy().astype('float64')
            x=(x-a)/np.sqrt(v+layer.eps)*w+b
        elif isinstance(layer,nn.Linear):
            x=x@layer.weight.detach().cpu().numpy().astype('float64').T+layer.bias.detach().cpu().numpy().astype('float64')
        elif isinstance(layer,nn.ReLU):x=np.maximum(x,0.)
        else:raise TypeError(type(layer))
    return x


def numpy_forward(m,x):
    assert not m.training
    z=np.concatenate((numpy_layers(x[:,:9],m.bes),numpy_layers(x[:,9:13],m.ecei),x[:,13:14]),1)
    return numpy_layers(numpy_layers(z,m.latent),[m.output])[:,0]
