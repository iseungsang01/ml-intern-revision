"""Opt-in CPU state recursion with differentiable bulk device transfers.

Frozen B125 scientific equations, weights and clamps remain unchanged. This
candidate does not replace any active B125 class or training process. Runtime
equivalence and benefit must be measured before separate execution approval.
"""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'b125_untried'))
from models125 import Model,NOISE_FLOOR,VAR_MIN,VAR_MAX,HIDDEN


class HybridModel(Model):
    def _observer_sequence(self,x,state=None):
        device=x.device
        drive=torch.tanh(self.drive(x)).to('cpu')
        observation=torch.tanh(self.observation(x)).to('cpu')
        noise=(F.softplus(self.obs_noise(x))+NOISE_FLOOR).to('cpu')
        q=(F.softplus(self.process)+NOISE_FLOOR).to('cpu')
        if self.kind=='observer_continuous':
            dt=torch.expm1(x[...,15])
            if not bool(torch.all(torch.isfinite(dt)&(dt>=0))):raise ValueError('Invalid duration')
            loga=-dt[...,None]*F.softplus(self.transition)
            transition=torch.exp(loga).to('cpu')
            added_variance=(F.softplus(self.process)+NOISE_FLOOR)*(-torch.expm1(2.*loga))
            added_variance=added_variance.to('cpu')
        else:transition=torch.tanh(self.transition).to('cpu')
        if state is None:
            mean=drive.new_zeros((x.shape[0],HIDDEN));variance=drive.new_ones((x.shape[0],HIDDEN))
        else:mean,variance=(v.to('cpu') for v in state)
        outputs=[]
        for t in range(x.shape[1]):
            a=transition[:,t] if self.kind=='observer_continuous' else transition
            prior=a*mean+(1.-a.abs())*drive[:,t]
            pv=a.square()*variance+(added_variance[:,t] if self.kind=='observer_continuous' else q)
            gain=pv/(pv+noise[:,t])
            mean=prior+gain*(observation[:,t]-prior)
            variance=((1.-gain)*pv).clamp(VAR_MIN,VAR_MAX)
            outputs.append(mean)
        return torch.stack(outputs,dim=1).to(device),(mean.to(device),variance.to(device))
