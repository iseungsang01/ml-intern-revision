"""Neural solution curve, exact anchor boundary, autodifferentiated ODE residual."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NeuralPINN(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.net=nn.Sequential(nn.Linear(46,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.net[4].weight);nn.init.zeros_(self.net[4].bias)
        # keV/s forcing; 1/s effective decay. Not identified thermal coefficients.
        self.raw_decay=nn.Parameter(torch.tensor(0.))
        self.force=nn.Parameter(torch.tensor([.5,0.,0.]))
        self.raw_heating=nn.Parameter(torch.tensor(-2.))

    def forward(self,context,tau,anchor):
        z=tau/(1+tau)
        g=self.net(torch.cat((context,z),dim=1))
        if self.kind in ('positive','combined'):
            # Exact f(0)=positive anchor, positive output everywhere.
            base=anchor+torch.log(-torch.expm1(-anchor))
            return F.softplus(base+z*g)
        return anchor+z*g

    def residual(self,context,tau,anchor,forcing):
        tau=tau.detach().requires_grad_(True)
        value=self(context,tau,anchor)
        derivative=torch.autograd.grad(value.sum(),tau,create_graph=True)[0]
        decay=F.softplus(self.raw_decay)+.001
        source=self.force[0]+self.force[1]*forcing[:,0:1]+self.force[2]*forcing[:,1:2]
        if self.kind in ('heating','combined'):
            source=source+F.softplus(self.raw_heating)*forcing[:,2:3]
        return value,derivative,derivative+decay*value-source


def numpy_curve(weights,context,tau,anchor,positive=False):
    """Independent explicit NumPy forward AND analytic time derivative at real times."""
    def sp(x):return np.logaddexp(0,x)
    z=tau/(1+tau);dz=1/(1+tau)**2
    x=np.concatenate((context,z),axis=1).astype('float64')
    w0,w1,w2=[weights[f'net.{i}.weight'].astype('float64') for i in (0,2,4)]
    b0,b1,b2=[weights[f'net.{i}.bias'].astype('float64') for i in (0,2,4)]
    h0=np.tanh(x@w0.T+b0)
    dh0=(1-h0*h0)*w0[:,-1][None,:]
    h1=np.tanh(h0@w1.T+b1)
    dh1=(1-h1*h1)*(dh0@w1.T)
    g=h1@w2.T+b2;dg=dh1@w2.T
    latent=z*g;dlatent=dz*(g+z*dg)
    if positive:
        v=anchor+np.log(-np.expm1(-anchor))+latent
        return sp(v),np.exp(-np.logaddexp(0,-v))*dlatent
    return anchor+latent,dlatent

